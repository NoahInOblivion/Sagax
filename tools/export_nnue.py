#!/usr/bin/env python3
"""
Deterministic Format-B NNUE Exporter & Parity Verifier for Sagax (H=48).

Exports quantized `CompactNNUE` weights into `artifacts/nnue_weights.py`:
  - `FT_W` (`int8` [-127, 127]) and `OUT_W` (`int8` [-127, 127]) packed via
    zero-module Format B (4 int8 bytes -> 5 printable base-91 ASCII chars).
  - `FT_B` (48 `int16`s, scaled by QA) and `OUT_B` (8 `int32`s, scaled by
    QA * QA * QB) stored as plain Python integer tuples.
  - Optional 8-bucket mirrored `PSQT` (`int8`, scaled by `PSQT_SCALE`) when
    trained with `--psqt`.
  - Plain, readable NumPy decoder (imports ONLY `numpy`, zero encoder/compression
    imports such as `base64`/`zlib`/`lzma`/`pickle`) and `FT_BOTH[4][768, 2*H]`.

Verifies `max_abs_diff == 0` between PyTorch quantized eval and standalone
NumPy Format-B runtime eval across 1,000 random Chess960 positions.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import random
import sys
from typing import Any

import chess
import numpy as np

NUM_ACTIVE_704 = 704
PAD_704 = 704
NUM_OWN_336 = 336
PAD_OWN_336 = 336
NUM_BUCKETS = 8
DEFAULT_QA = 64
DEFAULT_QB = 64
DEFAULT_EVAL_SCALE = 400
DEFAULT_FT_MAX_INT = 127
DEFAULT_PSQT_SCALE = 16

# 91 printable ASCII chars from chr(32..126) excluding ' ', '"', "'", '\'
ALPHA_91 = "".join(chr(c) for c in range(32, 127) if c not in (32, 34, 39, 92))
assert len(ALPHA_91) == 91
assert 91**5 > 2**32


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


def build_raw_to_704_tables() -> tuple[np.ndarray, np.ndarray]:
    """Build `(map_w[2, 769], map_b[2, 769])` mapping raw tokens to `0..703` (`704=PAD`)."""
    map_w = np.full((2, 769), PAD_704, dtype=np.int64)
    map_b = np.full((2, 769), PAD_704, dtype=np.int64)

    for flip_flag in (0, 1):
        w_flip = 7 if flip_flag else 0
        b_flip = 63 if flip_flag else 56
        for pt12 in range(12):
            b_pt = (pt12 + 6) % 12
            for sq in range(64):
                raw_idx = pt12 * 64 + sq
                wf = feat_704_index(pt12, sq ^ w_flip)
                bf = feat_704_index(b_pt, sq ^ b_flip)
                if wf >= 0:
                    map_w[flip_flag, raw_idx] = wf
                if bf >= 0:
                    map_b[flip_flag, raw_idx] = bf
    return map_w, map_b


def build_ft_both(ft_w: np.ndarray) -> np.ndarray:
    """Expand `ft_w[704, H]` into `FT_BOTH[4][768, 2*H]` (`np.int32`) for all 4 king-side modes."""
    h = int(ft_w.shape[1])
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


def encode_int8_b91(arr: np.ndarray) -> str:
    """Pack an `int8` array (4 weights -> 5 base-91 ASCII chars)."""
    raw = np.ascontiguousarray(arr.astype(np.int8)).tobytes()
    pad = (-len(raw)) % 4
    u32 = np.frombuffer(raw + (b"\x00" * pad), dtype="<u4")
    chars: list[str] = []
    a91 = ALPHA_91
    for v in u32.tolist():
        for _ in range(5):
            v, rem = divmod(v, 91)
            chars.append(a91[rem])
    return "".join(chars)


def decode_int8_b91(s: str, count: int) -> np.ndarray:
    """Plain NumPy decoder matching the emitted `artifacts/nnue_weights.py` decoder."""
    lut = np.empty(128, dtype=np.int64)
    lut[np.frombuffer(ALPHA_91.encode("ascii"), dtype=np.uint8)] = np.arange(91, dtype=np.int64)
    d = lut[np.frombuffer(s.encode("ascii"), dtype=np.uint8)].reshape(-1, 5)
    u32 = (d[:, 0] + d[:, 1] * 91 + d[:, 2] * 8281 + d[:, 3] * 753571 + d[:, 4] * 68574961).astype("<u4")
    return np.frombuffer(u32.tobytes()[:count], dtype=np.int8).astype(np.int32)


def quantize_weights(
    ft_w_f: np.ndarray,
    ft_b_f: np.ndarray,
    out_w_f: np.ndarray,
    out_b_f: np.ndarray,
    qa: int = DEFAULT_QA,
    qb: int = DEFAULT_QB,
    ft_max_int: int = DEFAULT_FT_MAX_INT,
    out_max_int: int = DEFAULT_FT_MAX_INT,
    psqt_f: np.ndarray | None = None,
    psqt_scale: int = DEFAULT_PSQT_SCALE,
) -> dict[str, np.ndarray]:
    """Quantize float weights to integer arrays matching `CompactNNUE`."""
    ft_w_q = np.clip(np.round(ft_w_f[:NUM_ACTIVE_704] * qa), -ft_max_int, ft_max_int).astype(np.int8)
    ft_b_q = np.clip(np.round(ft_b_f * qa), -32767, 32767).astype(np.int16)
    out_w_q = np.clip(np.round(out_w_f * qb), -out_max_int, out_max_int).astype(np.int8)
    out_b_q = np.round(out_b_f * (qa * qa * qb)).astype(np.int32)
    out: dict[str, np.ndarray] = {
        "ft_w": ft_w_q,
        "ft_b": ft_b_q,
        "out_w": out_w_q,
        "out_b": out_b_q,
    }
    if psqt_f is not None:
        psqt_q = np.clip(np.round(psqt_f[:NUM_OWN_336] / float(psqt_scale)), -127, 127).astype(np.int8)
        out["psqt"] = psqt_q
    return out


class NumpyNNUERuntime:
    """Standalone NumPy Format-B runtime evaluator using `FT_BOTH[4][768, 2*H]`."""

    def __init__(
        self,
        ft_w: np.ndarray,
        ft_b: np.ndarray,
        out_w: np.ndarray,
        out_b: np.ndarray,
        qa: int = DEFAULT_QA,
        qb: int = DEFAULT_QB,
        eval_scale: int = DEFAULT_EVAL_SCALE,
        psqt: np.ndarray | None = None,
        psqt_scale: int = DEFAULT_PSQT_SCALE,
    ) -> None:
        self.h = int(ft_w.shape[1])
        self.buckets = int(out_w.shape[0])
        self.qa = int(qa)
        self.qb = int(qb)
        self.eval_scale = int(eval_scale)
        self.denom = self.qa * self.qa * self.qb

        self.ft_both = build_ft_both(ft_w.astype(np.int32, copy=False))
        self.ft_b2 = np.ascontiguousarray(np.concatenate([ft_b, ft_b]).astype(np.int32))
        self.out_b = [int(v) for v in out_b.reshape(-1)]

        out_w_i32 = out_w.astype(np.int32, copy=False)
        out_w_stm = np.empty((2, self.buckets, 2 * self.h), dtype=np.int32)
        out_w_stm[1] = out_w_i32
        out_w_stm[0, :, : self.h] = out_w_i32[:, self.h :]
        out_w_stm[0, :, self.h :] = out_w_i32[:, : self.h]
        self.out_w_stm = np.ascontiguousarray(out_w_stm)
        self.acc = np.empty(2 * self.h, dtype=np.int32)

        self.psqt_scale = int(psqt_scale)
        if psqt is not None:
            ps_i32 = psqt.astype(np.int32, copy=False)
            self.psqt_pad = np.vstack([ps_i32, np.zeros((1, self.buckets), dtype=np.int32)])
            self.map_w, self.map_b = build_raw_to_704_tables()
        else:
            self.psqt_pad = None
            self.map_w = None
            self.map_b = None

    @classmethod
    def from_weights_module(cls, weights_py: Path) -> "NumpyNNUERuntime":
        """Load directly from exported `artifacts/nnue_weights.py`."""
        spec = importlib.util.spec_from_file_location("_exported_nnue_weights", weights_py)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load module from {weights_py}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ft_w, ft_b, out_w, out_b, psqt = mod.decode_weights()
        return cls(
            ft_w=ft_w,
            ft_b=ft_b,
            out_w=out_w,
            out_b=out_b,
            qa=mod.QA,
            qb=mod.QB,
            eval_scale=mod.EVAL_SCALE,
            psqt=psqt,
            psqt_scale=getattr(mod, "PSQT_SCALE", DEFAULT_PSQT_SCALE),
        )

    def evaluate_board_stm(self, board: chess.Board) -> int:
        """Evaluate `board` from side-to-move's perspective in centipawns."""
        wk_sq = board.king(chess.WHITE)
        bk_sq = board.king(chess.BLACK)
        mode = (1 if (wk_sq is not None and (wk_sq & 7) >= 4) else 0) | (
            2 if (bk_sq is not None and (bk_sq & 7) >= 4) else 0
        )
        acc = self.acc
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

        bkt = min(self.buckets - 1, max(0, (board.occupied.bit_count() - 2) >> 2))
        c = acc.clip(0, self.qa)
        # Cast dot to Python int BEFORE multiplying by EVAL_SCALE to guarantee zero int32 overflow.
        score = (int((c * c) @ self.out_w_stm[1 if board.turn == chess.WHITE else 0, bkt]) + self.out_b[bkt]) * self.eval_scale // self.denom

        if self.psqt_pad is not None:
            toks, stm, _, _, _ = _board_to_raw_tokens(board)
            assert self.map_w is not None and self.map_b is not None
            w_idx = np.minimum(self.map_w[mode & 1, toks], PAD_OWN_336)
            b_idx = np.minimum(self.map_b[(mode >> 1) & 1, toks], PAD_OWN_336)
            stm_i, nstm_i = (w_idx, b_idx) if stm == 1 else (b_idx, w_idx)
            ps_diff = int(self.psqt_pad[stm_i, bkt].sum() - self.psqt_pad[nstm_i, bkt].sum())
            score += ps_diff * self.psqt_scale
        return score

    def evaluate_board_white(self, board: chess.Board) -> int:
        s = self.evaluate_board_stm(board)
        return s if board.turn == chess.WHITE else -s


def _board_to_raw_tokens(board: chess.Board) -> tuple[np.ndarray, int, int, int, int]:
    tok = np.full(32, 768, dtype=np.int64)
    pos = 0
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
            tok[pos] = w_base + sq
            pos += 1
        b_base = (6 + pt0) * 64
        bb = pt_bb & b_occ
        while bb:
            lsb = bb & -bb
            sq = lsb.bit_length() - 1
            bb ^= lsb
            tok[pos] = b_base + sq
            pos += 1
    return tok, (1 if board.turn == chess.WHITE else 0), board.king(chess.WHITE), board.king(chess.BLACK), pos


def generate_weights_module_source(
    q: dict[str, np.ndarray],
    qa: int = DEFAULT_QA,
    qb: int = DEFAULT_QB,
    eval_scale: int = DEFAULT_EVAL_SCALE,
    psqt_scale: int = DEFAULT_PSQT_SCALE,
) -> str:
    """Emit `artifacts/nnue_weights.py` with Format B strings + plain bias tuples + NumPy decoder."""
    ft_w = q["ft_w"]
    ft_b = q["ft_b"]
    out_w = q["out_w"]
    out_b = q["out_b"]
    psqt = q.get("psqt")

    h = int(ft_w.shape[1])
    buckets = int(out_w.shape[0])
    ft_w_b91 = encode_int8_b91(ft_w)
    out_w_b91 = encode_int8_b91(out_w)
    ft_b_tup = "(" + ",".join(str(int(v)) for v in ft_b.reshape(-1)) + ")"
    out_b_tup = "(" + ",".join(str(int(v)) for v in out_b.reshape(-1)) + ")"
    psqt_line = f'PSQT_B91 = "{encode_int8_b91(psqt)}"' if psqt is not None else "PSQT_B91 = None"

    return f'''"""Auto-generated Format-B NNUE weights & zero-module NumPy decoder for Sagax."""

import numpy as np

NNUE_H = {h}
NNUE_BUCKETS = {buckets}
QA = {qa}
QB = {qb}
EVAL_SCALE = {eval_scale}
PSQT_SCALE = {psqt_scale}

ALPHA_91 = {ALPHA_91!r}
FT_B = {ft_b_tup}
OUT_B = {out_b_tup}
FT_W_B91 = "{ft_w_b91}"
OUT_W_B91 = "{out_w_b91}"
{psqt_line}


def _decode_b91_int8(s: str, count: int) -> np.ndarray:
    lut = np.empty(128, dtype=np.int64)
    lut[np.frombuffer(ALPHA_91.encode("ascii"), dtype=np.uint8)] = np.arange(91, dtype=np.int64)
    d = lut[np.frombuffer(s.encode("ascii"), dtype=np.uint8)].reshape(-1, 5)
    u32 = (d[:, 0] + d[:, 1] * 91 + d[:, 2] * 8281 + d[:, 3] * 753571 + d[:, 4] * 68574961).astype("<u4")
    return np.frombuffer(u32.tobytes()[:count], dtype=np.int8).astype(np.int32)


def decode_weights() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Decode Format-B packed weights and plain bias tuples into `np.int32` arrays."""
    ft_w = _decode_b91_int8(FT_W_B91, 704 * NNUE_H).reshape(704, NNUE_H)
    ft_b = np.array(FT_B, dtype=np.int32)
    out_w = _decode_b91_int8(OUT_W_B91, NNUE_BUCKETS * 2 * NNUE_H).reshape(NNUE_BUCKETS, 2 * NNUE_H)
    out_b = np.array(OUT_B, dtype=np.int32)
    psqt = _decode_b91_int8(PSQT_B91, 336 * NNUE_BUCKETS).reshape(336, NNUE_BUCKETS) if PSQT_B91 else None
    return ft_w, ft_b, out_w, out_b, psqt


def feat_704_index(pt12: int, sq: int) -> int:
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
    """Expand `ft_w[704, H]` into `FT_BOTH[4][768, 2*H]` (`np.int32`)."""
    h = int(ft_w.shape[1])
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
'''


def verify_quantized_parity(
    weights_py: Path,
    q: dict[str, np.ndarray],
    qa: int = DEFAULT_QA,
    qb: int = DEFAULT_QB,
    eval_scale: int = DEFAULT_EVAL_SCALE,
    psqt_scale: int = DEFAULT_PSQT_SCALE,
    num_positions: int = 1000,
    seed: int = 2026,
    torch_model: Any | None = None,
) -> int:
    """Verify `max_abs_diff == 0` between PyTorch quantized eval and standalone Format-B NumPy runtime."""
    runtime = NumpyNNUERuntime.from_weights_module(weights_py)
    map_w, map_b = build_raw_to_704_tables()
    denom = qa * qa * qb

    rng = random.Random(seed)
    boards: list[chess.Board] = []
    for i in range(num_positions):
        b = chess.Board.from_chess960_pos((i * 23 + 11) % 960)
        for _ in range(rng.randint(0, 50)):
            if b.is_game_over():
                break
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        if b.king(chess.WHITE) is not None and b.king(chess.BLACK) is not None:
            boards.append(b)

    np_preds = np.array([runtime.evaluate_board_white(b) for b in boards], dtype=np.int64)

    if torch_model is not None:
        import torch

        dev = next(torch_model.parameters()).device
        n = len(boards)
        toks = np.empty((n, 32), dtype=np.int64)
        stms = np.empty(n, dtype=np.uint8)
        wks = np.empty(n, dtype=np.uint8)
        bks = np.empty(n, dtype=np.uint8)
        pcs = np.empty(n, dtype=np.uint8)
        for i, b in enumerate(boards):
            t, s, wk, bk, pc = _board_to_raw_tokens(b)
            toks[i] = t
            stms[i] = s
            wks[i] = wk
            bks[i] = bk
            pcs[i] = pc
        pt_preds = torch_model.forward_quantized_int(
            torch.from_numpy(toks).to(dev),
            torch.from_numpy(stms).to(dev),
            torch.from_numpy(wks).to(dev),
            torch.from_numpy(bks).to(dev),
            torch.from_numpy(pcs).to(dev),
        ).cpu().numpy()
        max_diff = int(np.max(np.abs(pt_preds - np_preds)))
    else:
        ft_w_pad = np.vstack([q["ft_w"].astype(np.int64), np.zeros((1, q["ft_w"].shape[1]), dtype=np.int64)])
        ft_b_64 = q["ft_b"].astype(np.int64)
        out_w_64 = q["out_w"].astype(np.int64)
        out_b_64 = q["out_b"].astype(np.int64)
        psqt_64 = q.get("psqt")
        psqt_pad = (
            np.vstack([psqt_64.astype(np.int64), np.zeros((1, psqt_64.shape[1]), dtype=np.int64)])
            if psqt_64 is not None
            else None
        )
        ref_preds = np.empty(len(boards), dtype=np.int64)
        for i, b in enumerate(boards):
            t, s, wk, bk, pc = _board_to_raw_tokens(b)
            w_idx = map_w[1 if (wk & 7) >= 4 else 0, t]
            b_idx = map_b[1 if (bk & 7) >= 4 else 0, t]
            stm_idx, nstm_idx = (w_idx, b_idx) if s == 1 else (b_idx, w_idx)
            acc_s = np.clip(ft_w_pad[stm_idx].sum(axis=0) + ft_b_64, 0, qa)
            acc_n = np.clip(ft_w_pad[nstm_idx].sum(axis=0) + ft_b_64, 0, qa)
            act = np.concatenate([acc_s * acc_s, acc_n * acc_n])
            bkt = min(out_w_64.shape[0] - 1, max(0, (pc - 2) >> 2))
            stm_cp = ((int(act @ out_w_64[bkt]) + int(out_b_64[bkt])) * eval_scale) // denom
            if psqt_pad is not None:
                ps_s = np.minimum(stm_idx, PAD_OWN_336)
                ps_n = np.minimum(nstm_idx, PAD_OWN_336)
                stm_cp += int(psqt_pad[ps_s, bkt].sum() - psqt_pad[ps_n, bkt].sum()) * psqt_scale
            ref_preds[i] = stm_cp if s == 1 else -stm_cp
        max_diff = int(np.max(np.abs(ref_preds - np_preds)))

    if max_diff != 0:
        raise AssertionError(f"Parity check failed: max_abs_diff={max_diff} != 0")
    print(f"[export] Parity check PASSED on {len(boards)} Chess960 positions: max_abs_diff == {max_diff}")
    return max_diff


def export_from_arrays(
    ft_w_f: np.ndarray,
    ft_b_f: np.ndarray,
    out_w_f: np.ndarray,
    out_b_f: np.ndarray,
    out_path: Path,
    qa: int = DEFAULT_QA,
    qb: int = DEFAULT_QB,
    eval_scale: int = DEFAULT_EVAL_SCALE,
    ft_max_int: int = DEFAULT_FT_MAX_INT,
    out_max_int: int = DEFAULT_FT_MAX_INT,
    psqt_f: np.ndarray | None = None,
    psqt_scale: int = DEFAULT_PSQT_SCALE,
    parity_positions: int = 1000,
    torch_model: Any | None = None,
) -> Path:
    q = quantize_weights(
        ft_w_f=ft_w_f,
        ft_b_f=ft_b_f,
        out_w_f=out_w_f,
        out_b_f=out_b_f,
        qa=qa,
        qb=qb,
        ft_max_int=ft_max_int,
        out_max_int=out_max_int,
        psqt_f=psqt_f,
        psqt_scale=psqt_scale,
    )
    src = generate_weights_module_source(
        q, qa=qa, qb=qb, eval_scale=eval_scale, psqt_scale=psqt_scale
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(src, encoding="utf-8")
    n_bytes = len(src.encode("utf-8"))
    print(f"[export] Wrote Format-B weights module ({n_bytes:,} bytes) to {out_path}")
    verify_quantized_parity(
        weights_py=out_path,
        q=q,
        qa=qa,
        qb=qb,
        eval_scale=eval_scale,
        psqt_scale=psqt_scale,
        num_positions=parity_positions,
        torch_model=torch_model,
    )
    return out_path


def export_checkpoint(
    ckpt_path: Path,
    out_path: Path,
    parity_positions: int = 1000,
) -> Path:
    import torch

    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from train_eval_kaggle import CompactNNUE

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    model = CompactNNUE(
        hidden_size=int(cfg.get("hidden_size", 48)),
        buckets=int(cfg.get("buckets", NUM_BUCKETS)),
        qa=int(cfg.get("qa", DEFAULT_QA)),
        qb=int(cfg.get("qb", DEFAULT_QB)),
        eval_scale=int(cfg.get("eval_scale", DEFAULT_EVAL_SCALE)),
        ft_max_int=int(cfg.get("ft_max_int", DEFAULT_FT_MAX_INT)),
        out_max_int=int(cfg.get("out_max_int", DEFAULT_FT_MAX_INT)),
        use_psqt=bool(cfg.get("use_psqt", False)),
        psqt_scale=int(cfg.get("psqt_scale", DEFAULT_PSQT_SCALE)),
        quant_aware=True,
    )
    model.load_state_dict(ckpt["model"])
    model.eval()
    return export_from_arrays(
        ft_w_f=model.ft.weight.detach().cpu().numpy(),
        ft_b_f=model.ft_bias.detach().cpu().numpy(),
        out_w_f=model.out_w.weight.detach().cpu().numpy(),
        out_b_f=model.out_b.detach().cpu().numpy(),
        out_path=out_path,
        qa=model.qa,
        qb=model.qb,
        eval_scale=model.eval_scale,
        ft_max_int=model.ft_max_int,
        out_max_int=model.out_max_int,
        psqt_f=model.psqt.weight.detach().cpu().numpy() if model.psqt is not None else None,
        psqt_scale=model.psqt_scale,
        parity_positions=parity_positions,
        torch_model=model,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Export CompactNNUE checkpoint to Format-B weights module.")
    ap.add_argument("--ckpt", type=str, default="artifacts/sagax_nnue_h48_best.pt")
    ap.add_argument("--out", type=str, default="artifacts/nnue_weights.py")
    ap.add_argument("--parity-positions", type=int, default=1000)
    args = ap.parse_args()
    export_checkpoint(Path(args.ckpt), Path(args.out), parity_positions=args.parity_positions)


if __name__ == "__main__":
    main()
