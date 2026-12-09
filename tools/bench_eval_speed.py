#!/usr/bin/env python3
"""
Single-Core CPU Inference & Zero-Module Weight-Packing Micro-Benchmark.

Runs on Python 3.11 + NumPy 2.4 pinned to 1 CPU core across 5,000 Chess960
positions, comparing:
  1. Current `_evaluate_standard(board)` microseconds/call.
  2. Preallocated `np.int32` lazy-accumulator SCReLU NNUE using
     `FT_BOTH[4][768, 2*H]` and 8 piece-count output buckets for H = 32, 48, 64.
  3. Micro-variants: `np.clip(acc, 0, QA)` vs `acc.clip(0, QA)` and
     `np.dot(c * c, w)` vs `(c * c) @ w`.
  4. Zero-module weight packing sizes & round-trip decode speed:
     - Format A (1.00 B/weight): 93-level printable ASCII (`chr(32..126)` minus `"` and `\\`).
     - Format B (1.25 B/weight): full `int8` `[-127, 127]` packed 4 weights -> 5 base-91 chars.
  5. Projected `sagax/bot.py` size (against `102,400` B limit in `starter-kit/core/config.py`)
     keeping `_evaluate_variant` and optionally trimming `_evaluate_standard`, plus
     best `(H, format)` recommendation under <= 92 KB.
"""

from __future__ import annotations

import os

# Enforce single CPU core / single BLAS thread BEFORE importing NumPy.
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_var] = "1"

try:
    os.sched_setaffinity(0, {0})
except (AttributeError, OSError):
    pass

import argparse
from pathlib import Path
import random
import sys
import time

import chess
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sagax"))
sys.path.insert(0, str(ROOT / "starter-kit"))
import bot as sagax_bot  # noqa: E402
from core import config as arena_config  # noqa: E402

MAX_PLY = 128
QA = 64
QB = 64
EVAL_SCALE = 400
SHIFT_TOTAL = 18  # 64 * 64 * 64 == 2**18
NUM_ACTIVE_704 = 704
NUM_BUCKETS = 8

# Base runtime overhead in bot.py for NNUE decoder + FT_BOTH builder + lazy evaluator.
EST_NNUE_RUNTIME_CODE_BYTES = 2800
TARGET_BOT_BYTES = 92 * 1024  # 94,208 bytes

# ---------------------------------------------------------------------------
# Zero-Module Printable ASCII Weight Codecs (Format A & Format B)
# ---------------------------------------------------------------------------
# Format A: 93 printable ASCII chars: chr(32..126) minus '"' (34) and '\' (92).
ALPHA_93 = "".join(chr(c) for c in range(32, 127) if c not in (34, 92))
assert len(ALPHA_93) == 93

# Format B: 91 printable ASCII chars (91^5 = 6,240,321,451 > 2^32): omit ' ' (32) and "'" (39) too.
ALPHA_91 = "".join(chr(c) for c in range(32, 127) if c not in (32, 34, 39, 92))
assert len(ALPHA_91) == 91
assert 91**5 > 2**32


def encode_format_a(ft_w: np.ndarray, ft_b: np.ndarray, out_w: np.ndarray, out_b: np.ndarray) -> tuple[str, str]:
    """Encode `FT_W` in [-46, 46] at 1.00 B/w + head ints as base-91 2-char/int16 + 5-char/int32."""
    ft_clamped = np.clip(ft_w.reshape(-1), -46, 46)
    s_ft = "".join(ALPHA_93[int(v) + 46] for v in ft_clamped)
    # Encode FT_B, OUT_W, OUT_B via raw little-endian bytes packed 4->5 base-91 (same decoder).
    head_i16 = np.concatenate([ft_b.reshape(-1), out_w.reshape(-1)]).astype("<i2")
    head_i32 = out_b.reshape(-1).astype("<i4")
    head_bytes = head_i16.tobytes() + head_i32.tobytes()
    s_head = _encode_bytes_b91(head_bytes)
    return s_ft, s_head


def decode_format_a(s_ft: str, s_head: str, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Plain NumPy `frombuffer` decoder (zero extra module imports)."""
    lut93 = np.empty(128, dtype=np.int32)
    lut93[np.frombuffer(ALPHA_93.encode("ascii"), dtype=np.uint8)] = np.arange(-46, 47, dtype=np.int32)
    ft_w = lut93[np.frombuffer(s_ft.encode("ascii"), dtype=np.uint8)].reshape(NUM_ACTIVE_704, h)

    raw_bytes = _decode_bytes_b91(s_head, (h + NUM_BUCKETS * 2 * h) * 2 + NUM_BUCKETS * 4)
    n_i16 = h + NUM_BUCKETS * 2 * h
    arr_i16 = np.frombuffer(raw_bytes[: n_i16 * 2], dtype="<i2").astype(np.int32)
    ft_b = arr_i16[:h]
    out_w = arr_i16[h:].reshape(NUM_BUCKETS, 2 * h)
    out_b = np.frombuffer(raw_bytes[n_i16 * 2 :], dtype="<i4").astype(np.int32)
    return ft_w, ft_b, out_w, out_b


def _encode_bytes_b91(raw: bytes) -> str:
    pad = (-len(raw)) % 4
    padded = raw + (b"\x00" * pad)
    u32 = np.frombuffer(padded, dtype="<u4")
    chars: list[str] = []
    a91 = ALPHA_91
    for v in u32.tolist():
        for _ in range(5):
            v, rem = divmod(v, 91)
            chars.append(a91[rem])
    return "".join(chars)


def _decode_bytes_b91(s: str, n_bytes: int) -> bytes:
    lut91 = np.empty(128, dtype=np.int64)
    lut91[np.frombuffer(ALPHA_91.encode("ascii"), dtype=np.uint8)] = np.arange(91, dtype=np.int64)
    d = lut91[np.frombuffer(s.encode("ascii"), dtype=np.uint8)].reshape(-1, 5)
    u32 = (d[:, 0] + d[:, 1] * 91 + d[:, 2] * 8281 + d[:, 3] * 753571 + d[:, 4] * 68574961).astype("<u4")
    return u32.tobytes()[:n_bytes]


def encode_format_b(ft_w: np.ndarray, ft_b: np.ndarray, out_w: np.ndarray, out_b: np.ndarray) -> tuple[str, str]:
    """Encode full `int8` [-127, 127] FT_W at 1.25 B/weight (4->5 base-91) + head."""
    ft_i8 = np.clip(ft_w.reshape(-1), -127, 127).astype(np.int8)
    s_ft = _encode_bytes_b91(ft_i8.tobytes())
    head_i16 = np.concatenate([ft_b.reshape(-1), out_w.reshape(-1)]).astype("<i2")
    head_i32 = out_b.reshape(-1).astype("<i4")
    s_head = _encode_bytes_b91(head_i16.tobytes() + head_i32.tobytes())
    return s_ft, s_head


def decode_format_b(s_ft: str, s_head: str, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ft_raw = _decode_bytes_b91(s_ft, NUM_ACTIVE_704 * h)
    ft_w = np.frombuffer(ft_raw, dtype=np.int8).astype(np.int32).reshape(NUM_ACTIVE_704, h)

    raw_bytes = _decode_bytes_b91(s_head, (h + NUM_BUCKETS * 2 * h) * 2 + NUM_BUCKETS * 4)
    n_i16 = h + NUM_BUCKETS * 2 * h
    arr_i16 = np.frombuffer(raw_bytes[: n_i16 * 2], dtype="<i2").astype(np.int32)
    ft_b = arr_i16[:h]
    out_w = arr_i16[h:].reshape(NUM_BUCKETS, 2 * h)
    out_b = np.frombuffer(raw_bytes[n_i16 * 2 :], dtype="<i4").astype(np.int32)
    return ft_w, ft_b, out_w, out_b


# ---------------------------------------------------------------------------
# 704-Feature Mapping & FT_BOTH[4][768, 2*H] Lazy Accumulator NNUE
# ---------------------------------------------------------------------------
def feat_704_index(pt12: int, sq: int) -> int:
    """Map canonical perspective `(pt12 in 0..11, sq in 0..63)` to `0..703` or `-1`."""
    if pt12 == 0:
        return (sq - 8) if 8 <= sq <= 55 else -1
    if pt12 <= 4:
        return 48 + (pt12 - 1) * 64 + sq
    if pt12 == 5:
        return (304 + (sq >> 3) * 4 + (sq & 3)) if (sq & 7) < 4 else -1
    if pt12 == 6:
        return (336 + (sq - 8)) if 8 <= sq <= 55 else -1
    return 384 + (pt12 - 7) * 64 + sq


def build_ft_both(ft_w: np.ndarray) -> np.ndarray:
    """Build `FT_BOTH[4][768, 2*H]` from `ft_w[704, H]` for all 4 `(w_flip, b_flip)` modes."""
    h = ft_w.shape[1]
    ft_both = np.zeros((4, 768, 2 * h), dtype=np.int32)
    for mode in range(4):
        w_flip = 7 if (mode & 1) else 0
        b_flip = 63 if (mode & 2) else 56
        for pt12 in range(12):
            b_pt = (pt12 + 6) % 12
            for sq in range(64):
                raw_idx = pt12 * 64 + sq
                wf = feat_704_index(pt12, sq ^ w_flip)
                bf = feat_704_index(b_pt, sq ^ b_flip)
                if wf >= 0:
                    ft_both[mode, raw_idx, :h] = ft_w[wf]
                if bf >= 0:
                    ft_both[mode, raw_idx, h:] = ft_w[bf]
    return np.ascontiguousarray(ft_both)


class DualFTBothNNUE:
    """Preallocated `np.int32` lazy-accumulator NNUE backed by `FT_BOTH[4][768, 2*H]`."""

    def __init__(self, hidden_size: int, seed: int = 2026) -> None:
        self.h = hidden_size
        rng = np.random.default_rng(seed + hidden_size)

        self.ft_w = np.clip(np.round(rng.normal(0.0, 14.0, size=(NUM_ACTIVE_704, hidden_size))), -127, 127).astype(np.int32)
        self.ft_b = np.clip(np.round(rng.normal(6.0, 10.0, size=(hidden_size,))), -127, 127).astype(np.int32)
        self.out_w = np.clip(np.round(rng.normal(0.0, 40.0, size=(NUM_BUCKETS, 2 * hidden_size))), -512, 512).astype(np.int32)
        self.out_b = np.clip(np.round(rng.normal(0.0, 1500.0, size=(NUM_BUCKETS,))), -99999, 99999).astype(np.int32)

        self.ft_both = build_ft_both(self.ft_w)
        self.ft_b2 = np.ascontiguousarray(np.concatenate([self.ft_b, self.ft_b]).astype(np.int32))

        out_w_stm = np.empty((2, NUM_BUCKETS, 2 * hidden_size), dtype=np.int32)
        out_w_stm[1] = self.out_w
        out_w_stm[0, :, :hidden_size] = self.out_w[:, hidden_size:]
        out_w_stm[0, :, hidden_size:] = self.out_w[:, :hidden_size]
        self.out_w_stm = np.ascontiguousarray(out_w_stm)

        self.acc_stack = np.empty((MAX_PLY, 2 * hidden_size), dtype=np.int32)
        self.tmp = np.empty(2 * hidden_size, dtype=np.int32)
        self.dirty_ops: list[tuple[int, int, int, int, bool]] = [(0, 0, -1, 0, False)] * MAX_PLY
        self.acc_valid: list[bool] = [False] * MAX_PLY
        self.ply = 0

    def _write_board_to_acc(self, board: chess.Board, acc: np.ndarray) -> None:
        wk_sq = board.king(chess.WHITE)
        bk_sq = board.king(chess.BLACK)
        mode = (1 if (wk_sq is not None and (wk_sq & 7) >= 4) else 0) | (
            2 if (bk_sq is not None and (bk_sq & 7) >= 4) else 0
        )
        np.copyto(acc, self.ft_b2)
        ft_m = self.ft_both[mode]

        w_occ = board.occupied_co[chess.WHITE]
        b_occ = board.occupied_co[chess.BLACK]
        bbs = (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings)
        for pt0, pt_bb in enumerate(bbs):
            w_base = pt0 * 64
            bb = pt_bb & w_occ
            while bb:
                lsb = bb & -bb
                sq = lsb.bit_length() - 1
                bb ^= lsb
                acc += ft_m[w_base + sq]
            b_base = (6 + pt0) * 64
            bb = pt_bb & b_occ
            while bb:
                lsb = bb & -bb
                sq = lsb.bit_length() - 1
                bb ^= lsb
                acc += ft_m[b_base + sq]

    def reset(self, board: chess.Board) -> None:
        self.ply = 0
        self.acc_valid[0] = True
        self._write_board_to_acc(board, self.acc_stack[0])

    def push_move(self, board_before: chess.Board, move: chess.Move) -> None:
        p = self.ply + 1
        self.ply = p
        self.acc_valid[p] = False
        from_sq = move.from_square
        to_sq = move.to_square
        pt = board_before.piece_type_at(from_sq)
        turn = board_before.turn
        wk_sq = board_before.king(chess.WHITE)
        bk_sq = board_before.king(chess.BLACK)
        mode = (1 if (wk_sq is not None and (wk_sq & 7) >= 4) else 0) | (
            2 if (bk_sq is not None and (bk_sq & 7) >= 4) else 0
        )

        if board_before.is_castling(move) or (
            pt == chess.KING and ((from_sq & 7) >= 4) != ((to_sq & 7) >= 4)
        ):
            self.dirty_ops[p] = (mode, 0, -1, 0, True)
            return

        pt0 = pt - 1
        new_pt0 = (move.promotion - 1) if move.promotion else pt0
        own_off = 0 if turn == chess.WHITE else 6
        sub0 = (own_off + pt0) * 64 + from_sq
        add0 = (own_off + new_pt0) * 64 + to_sq

        sub1 = -1
        if board_before.is_capture(move):
            if board_before.is_en_passant(move):
                cap_sq = (to_sq - 8) if turn == chess.WHITE else (to_sq + 8)
                cap_pt0 = 0
            else:
                cap_sq = to_sq
                cap_pt0 = board_before.piece_type_at(cap_sq) - 1
            opp_off = 6 if turn == chess.WHITE else 0
            sub1 = (opp_off + cap_pt0) * 64 + cap_sq

        self.dirty_ops[p] = (mode, sub0, sub1, add0, False)

    def pop_move(self) -> None:
        self.ply -= 1

    def _materialize(self, board: chess.Board) -> None:
        p = self.ply
        if self.acc_valid[p]:
            return
        acc_valid = self.acc_valid
        base = p - 1
        while base > 0 and not acc_valid[base]:
            base -= 1

        dirty_ops = self.dirty_ops
        for k in range(base + 1, p + 1):
            if dirty_ops[k][4]:
                self._write_board_to_acc(board, self.acc_stack[p])
                acc_valid[p] = True
                return

        acc_stack = self.acc_stack
        ft_both = self.ft_both
        for k in range(base + 1, p + 1):
            mode, sub0, sub1, add0, _ = dirty_ops[k]
            acc = acc_stack[k]
            np.copyto(acc, acc_stack[k - 1])
            ft_m = ft_both[mode]
            acc -= ft_m[sub0]
            if sub1 >= 0:
                acc -= ft_m[sub1]
            acc += ft_m[add0]
            acc_valid[k] = True

    def evaluate_lazy(self, board: chess.Board) -> int:
        self._materialize(board)
        c = self.acc_stack[self.ply].clip(0, QA)
        bkt = min(7, max(0, (board.occupied.bit_count() - 2) >> 2))
        w = self.out_w_stm[1 if board.turn == chess.WHITE else 0, bkt]
        return ((int(np.dot(c * c, w)) + int(self.out_b[bkt])) * EVAL_SCALE) >> SHIFT_TOTAL

    def evaluate_fresh(self, board: chess.Board) -> int:
        self.reset(board)
        c = self.acc_stack[0].clip(0, QA)
        bkt = min(7, max(0, (board.occupied.bit_count() - 2) >> 2))
        w = self.out_w_stm[1 if board.turn == chess.WHITE else 0, bkt]
        return ((int(np.dot(c * c, w)) + int(self.out_b[bkt])) * EVAL_SCALE) >> SHIFT_TOTAL


# ---------------------------------------------------------------------------
# Benchmarks & Codec Size Measurements
# ---------------------------------------------------------------------------
def build_chess960_suite(num_positions: int = 5000, seed: int = 2026) -> list[chess.Board]:
    rng = random.Random(seed)
    boards: list[chess.Board] = []
    for i in range(num_positions):
        b = chess.Board.from_chess960_pos((i * 19 + 7) % 960)
        plies = rng.randint(6, 48)
        for _ in range(plies):
            if b.is_game_over():
                break
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        if b.king(chess.WHITE) is not None and b.king(chess.BLACK) is not None:
            boards.append(b)
    return boards


def verify_codecs_and_parity() -> None:
    nnue = DualFTBothNNUE(hidden_size=48)
    # 1. Verify Format A exact round-trip (for [-46, 46] weights)
    ft_a = np.clip(nnue.ft_w, -46, 46)
    s_ft_a, s_hd_a = encode_format_a(ft_a, nnue.ft_b, nnue.out_w, nnue.out_b)
    d_ft_a, d_fb_a, d_ow_a, d_ob_a = decode_format_a(s_ft_a, s_hd_a, 48)
    assert np.array_equal(d_ft_a, ft_a) and np.array_equal(d_fb_a, nnue.ft_b)
    assert np.array_equal(d_ow_a, nnue.out_w) and np.array_equal(d_ob_a, nnue.out_b)

    # 2. Verify Format B exact round-trip (for full [-127, 127] weights)
    s_ft_b, s_hd_b = encode_format_b(nnue.ft_w, nnue.ft_b, nnue.out_w, nnue.out_b)
    d_ft_b, d_fb_b, d_ow_b, d_ob_b = decode_format_b(s_ft_b, s_hd_b, 48)
    assert np.array_equal(d_ft_b, nnue.ft_w) and np.array_equal(d_fb_b, nnue.ft_b)
    assert np.array_equal(d_ow_b, nnue.out_w) and np.array_equal(d_ob_b, nnue.out_b)

    # 3. Verify lazy accumulator parity vs fresh evaluation
    rng = random.Random(2026)
    for pid in (0, 231, 518, 888):
        board = chess.Board.from_chess960_pos(pid)
        nnue.reset(board)
        for _ in range(40):
            if board.is_game_over():
                break
            mv = rng.choice(list(board.legal_moves))
            nnue.push_move(board, mv)
            board.push(mv)
            if rng.random() < 0.7:
                ref = DualFTBothNNUE(hidden_size=48)
                assert nnue.evaluate_lazy(board) == ref.evaluate_fresh(board)
        while nnue.ply > 0:
            board.pop()
            nnue.pop_move()
            ref = DualFTBothNNUE(hidden_size=48)
            assert nnue.evaluate_lazy(board) == ref.evaluate_fresh(board)


def bench_hce_5000(boards: list[chess.Board]) -> tuple[float, float]:
    eval_fn = sagax_bot._evaluate_standard
    pk_key = sagax_bot._pk_key
    n = len(boards)

    for b in boards[:256]:
        eval_fn(b)

    t0 = time.perf_counter()
    sink = 0
    passes = 3
    for _ in range(passes):
        for b in boards:
            sink += eval_fn(b)
    warm_us = (time.perf_counter() - t0) * 1e6 / (n * passes)

    for k in range(len(pk_key)):
        pk_key[k] = None
    t0 = time.perf_counter()
    for b in boards:
        sink += eval_fn(b)
    cold_us = (time.perf_counter() - t0) * 1e6 / n
    if sink == 123456789:
        print(sink)
    return warm_us, cold_us


def bench_nnue_5000(boards: list[chess.Board], hidden_size: int) -> tuple[float, float, float]:
    nnue = DualFTBothNNUE(hidden_size=hidden_size)
    n = len(boards)

    for b in boards[:128]:
        nnue.evaluate_fresh(b)

    t0 = time.perf_counter()
    sink = 0
    for b in boards:
        sink += nnue.evaluate_fresh(b)
    fresh_us = (time.perf_counter() - t0) * 1e6 / n

    nnue.reset(boards[0])
    acc0 = nnue.acc_stack[0]
    acc1 = nnue.acc_stack[1]
    ft_m = nnue.ft_both[0]
    w = nnue.out_w_stm[1, 3]
    ob = int(nnue.out_b[3])
    t0 = time.perf_counter()
    for i in range(n * 4):
        np.copyto(acc1, acc0)
        acc1 -= ft_m[(i * 7) % 768]
        acc1 += ft_m[(i * 13 + 1) % 768]
        c = acc1.clip(0, QA)
        sink += ((int(np.dot(c * c, w)) + ob) * EVAL_SCALE) >> SHIFT_TOTAL
    kernel_us = (time.perf_counter() - t0) * 1e6 / (n * 4)

    subtrees: list[tuple[chess.Board, list[chess.Move]]] = [
        (b.copy(stack=False), list(b.legal_moves)[:5]) for b in boards[:1000]
    ]
    t0 = time.perf_counter()
    calls = 0
    for b, moves in subtrees:
        nnue.reset(b)
        sink += nnue.evaluate_lazy(b)
        calls += 1
        for mv in moves:
            nnue.push_move(b, mv)
            b.push(mv)
            sink += nnue.evaluate_lazy(b)
            calls += 1
            b.pop()
            nnue.pop_move()
    subtree_us = (time.perf_counter() - t0) * 1e6 / calls
    if sink == 123456789:
        print(sink)
    return kernel_us, fresh_us, subtree_us


def bench_numpy_micro_ops(hidden_size: int, iters: int = 50_000) -> dict[str, float]:
    nnue = DualFTBothNNUE(hidden_size=hidden_size)
    acc = nnue.acc_stack[0]
    acc[:] = np.linspace(-20, 80, 2 * hidden_size, dtype=np.int32)
    tmp = nnue.tmp
    w = nnue.out_w_stm[1, 3]

    for _ in range(1000):
        np.clip(acc, 0, QA, out=tmp)
        _ = acc.clip(0, QA)
        _ = int(np.dot(tmp, w))
        _ = int(tmp @ w)

    results: dict[str, float] = {}
    sink = 0

    t0 = time.perf_counter()
    for _ in range(iters):
        np.clip(acc, 0, QA, out=tmp)
        tmp *= tmp
        sink += int(np.dot(tmp, w))
    results["np.clip(out)+dot"] = (time.perf_counter() - t0) * 1e6 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        np.clip(acc, 0, QA, out=tmp)
        tmp *= tmp
        sink += int(tmp @ w)
    results["np.clip(out)+@"] = (time.perf_counter() - t0) * 1e6 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        c = acc.clip(0, QA)
        sink += int(np.dot(c * c, w))
    results["acc.clip()+dot"] = (time.perf_counter() - t0) * 1e6 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        c = acc.clip(0, QA)
        sink += int((c * c) @ w)
    results["acc.clip()+@"] = (time.perf_counter() - t0) * 1e6 / iters

    if sink == 123456789:
        print(sink)
    return results


def measure_packed_sizes(hidden_size: int) -> tuple[int, int, float, float]:
    """Return (fmt_a_bytes, fmt_b_bytes, decode_a_ms, decode_b_ms)."""
    nnue = DualFTBothNNUE(hidden_size=hidden_size)
    s_ft_a, s_hd_a = encode_format_a(nnue.ft_w, nnue.ft_b, nnue.out_w, nnue.out_b)
    s_ft_b, s_hd_b = encode_format_b(nnue.ft_w, nnue.ft_b, nnue.out_w, nnue.out_b)

    fmt_a_bytes = len(s_ft_a.encode("ascii")) + len(s_hd_a.encode("ascii")) + 24
    fmt_b_bytes = len(s_ft_b.encode("ascii")) + len(s_hd_b.encode("ascii")) + 24

    t0 = time.perf_counter()
    decode_format_a(s_ft_a, s_hd_a, hidden_size)
    dec_a_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    decode_format_b(s_ft_b, s_hd_b, hidden_size)
    dec_b_ms = (time.perf_counter() - t0) * 1000.0
    return fmt_a_bytes, fmt_b_bytes, dec_a_ms, dec_b_ms


def measure_base_bot_bytes() -> tuple[int, int]:
    """Return (full_bot_bytes, trimmed_bot_bytes_keeping_evaluate_variant)."""
    text = (ROOT / "sagax" / "bot.py").read_text(encoding="utf-8")
    total = len(text.encode("utf-8"))
    lines = text.splitlines(keepends=True)

    def idx_of(prefix: str) -> int:
        for i, line in enumerate(lines):
            if line.startswith(prefix):
                return i
        raise ValueError(f"Marker not found in sagax/bot.py: {prefix}")

    def byte_span(start_idx: int, end_idx: int) -> int:
        return sum(len(l.encode("utf-8")) for l in lines[start_idx:end_idx])

    hce_bytes = (
        byte_span(idx_of("MG_VAL ="), idx_of("# Precomputed Bitboard Masks"))
        + byte_span(idx_of("FILE_MASKS ="), idx_of("LMR_TABLE ="))
        + byte_span(idx_of("PASSED_MG ="), idx_of("# Persistent Transposition"))
        + byte_span(idx_of("_pk_key"), idx_of("def _tt_store"))
        + byte_span(idx_of("def _evaluate_standard"), idx_of("def _evaluate_variant"))
    )
    return total, total - hce_bytes


def main() -> None:
    ap = argparse.ArgumentParser(description="Single-core CPU eval & packed-weight benchmark.")
    ap.add_argument("--positions", type=int, default=5000)
    args = ap.parse_args()

    print(
        f"Python {sys.version.split()[0]} | NumPy {np.__version__} | "
        f"python-chess {chess.__version__} | Single-core pinned"
    )
    verify_codecs_and_parity()
    print("Format A/B round-trip + FT_BOTH[4][768, 2*H] lazy parity: PASSED")

    boards = build_chess960_suite(args.positions)
    warm_hce_us, cold_hce_us = bench_hce_5000(boards)
    print(f"\n--- Baseline `_evaluate_standard(board)` (N={len(boards):,}) ---")
    print(f"  Warm PK-hash : {warm_hce_us:6.2f} us/call  (~{1e6 / warm_hce_us:,.0f} eval/s)")
    print(f"  Cold PK-hash : {cold_hce_us:6.2f} us/call  (~{1e6 / cold_hce_us:,.0f} eval/s)")

    cur_bot_bytes, trimmed_base_bytes = measure_base_bot_bytes()
    hard_limit = arena_config.MAX_SUBMISSION_BYTES
    print(
        f"\nArena limit (`starter-kit/core/config.py`): {hard_limit:,} B ({hard_limit // 1024} KB) | "
        f"Current bot.py: {cur_bot_bytes:,} B | Trimmed base (keeps _evaluate_variant): {trimmed_base_bytes:,} B"
    )

    print("\n--- NumPy Head Micro-Op Benchmark (us/call) ---")
    for h in (32, 48, 64):
        ops = bench_numpy_micro_ops(h)
        print(f"  H={h}: " + " | ".join(f"{k}: {v:.2f} us" for k, v in ops.items()))

    # Warm up NNUE path before timed comparison loop
    _ = bench_nnue_5000(boards[:200], 32)

    print("\n--- Comparison Table (H = 32, 48, 64 | 5,000 Chess960 positions) ---")
    print(
        f"{'H':>3} | {'Kernel Δ':>9} | {'Subtree Lazy':>12} | {'Fresh':>8} | "
        f"{'Fmt A (1B/w)':>12} | {'Fmt B (1.25B/w)':>15} | "
        f"{'Proj A (trim)':>13} | {'Proj B (trim)':>13} | {'Proj A (keep)':>13}"
    )
    print("-" * 120)

    candidates: list[tuple[int, str, float, int]] = []
    for h in (32, 48, 64):
        k_us, f_us, s_us = bench_nnue_5000(boards, h)
        fa_b, fb_b, dec_a, dec_b = measure_packed_sizes(h)
        proj_a_trim = trimmed_base_bytes + EST_NNUE_RUNTIME_CODE_BYTES + fa_b
        proj_b_trim = trimmed_base_bytes + EST_NNUE_RUNTIME_CODE_BYTES + fb_b
        proj_a_keep = cur_bot_bytes + EST_NNUE_RUNTIME_CODE_BYTES + fa_b

        print(
            f"{h:3d} | {k_us:7.2f}us | {s_us:10.2f}us | {f_us:6.2f}us | "
            f"{fa_b / 1024:9.1f} KB | {fb_b / 1024:12.1f} KB | "
            f"{proj_a_trim / 1024:10.1f} KB | {proj_b_trim / 1024:10.1f} KB | {proj_a_keep / 1024:10.1f} KB"
        )
        if proj_a_trim <= TARGET_BOT_BYTES:
            candidates.append((h, "Format A (93-level ASCII, 1.00 B/w)", s_us, proj_a_trim))
        if proj_b_trim <= TARGET_BOT_BYTES:
            candidates.append((h, "Format B (4->5 base-91 int8, 1.25 B/w)", s_us, proj_b_trim))

    # Prefer Format B (full int8 [-127, 127] dynamic range) at highest H under <= 92 KB.
    candidates.sort(key=lambda x: (x[0], 1 if "Format B" in x[1] else 0), reverse=True)
    if candidates:
        best_h, best_fmt, best_us, best_bytes = candidates[0]
        print(
            f"\nRecommended <= 92 KB: H={best_h} with {best_fmt} "
            f"({best_us:.2f} us/eval, {warm_hce_us / best_us:.2f}x vs warm HCE, "
            f"projected bot.py = {best_bytes:,} B / {best_bytes / 1024:.1f} KB)"
        )
    else:
        print("\nNo candidate fit under 92 KB!")


if __name__ == "__main__":
    main()
