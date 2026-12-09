#!/usr/bin/env python3
"""
Kaggle T4 GPU Training Harness v3 for Sagax `CompactNNUE` (H=48 + PSQT, Format B).

Improvements over v2 (same 0-extra-byte `704 -> 48x2 -> 1` + `PSQT[336, 4]` runtime topology):
  - Scaled for 16M quiet DFRC Chess960 positions (`/kaggle/working/dfrc_16m.tsv`,
    streaming cache in `/tmp/dfrc_16m_cache`, ~1.22 GB disk / GPU VRAM, < 3 GB CPU RAM peak).
  - Weighted endgame MSE (`--endgame-weight 1.5` for `piece_count <= 10`, normalized by batch mean weight).
  - Label calibration defaults (`--wdl-weight 0.05`, `--target-cp-scale 0.62`, `--cp-clamp 1500.0`).
  - Late-stage STE Quantization-Aware Fine-Tuning (`--qat-epochs 10`, rounding & clamping to `[-127, 127]`).
  - Stochastic Weight Averaging (`--swa-last 8`), automatically exporting whichever of SWA vs best
    single epoch achieves lower quantized validation MSE.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TOOLS_DIR = str(Path(__file__).resolve().parent)
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from export_nnue import (  # noqa: E402
    DEFAULT_EVAL_SCALE,
    DEFAULT_FT_MAX_INT,
    DEFAULT_QA,
    DEFAULT_QB,
    NUM_ACTIVE_704,
    NUM_BUCKETS,
    NUM_OWN_336,
    PAD_704,
    PAD_OWN_336,
    PSQT_BUCKETS,
    build_raw_to_704_tables,
    export_from_arrays,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SCALE = math.log(10.0) / 400.0
PAD_RAW_IDX = 768
MAX_PIECES = 32
DEFAULT_SEED = 2026
DEFAULT_VAL_FRAC = 0.05
DEFAULT_TSV = "/kaggle/working/dfrc_16m.tsv"
DEFAULT_CACHE_DIR = "/tmp/dfrc_16m_cache"
DEFAULT_CP_CLAMP = 1500.0
DEFAULT_TARGET_CP_SCALE = 0.62
DEFAULT_WDL_WEIGHT = 0.05
DEFAULT_ENDGAME_WEIGHT = 1.5
DEFAULT_QAT_EPOCHS = 10
DEFAULT_SWA_LAST = 8

PIECE_CHAR_TO_IDX: dict[str, int] = {
    "P": 0,
    "N": 1,
    "B": 2,
    "R": 3,
    "Q": 4,
    "K": 5,
    "p": 6,
    "n": 7,
    "b": 8,
    "r": 9,
    "q": 10,
    "k": 11,
}


# ---------------------------------------------------------------------------
# Fast Pure-Python FEN Parsing & One-Time Binary Preprocessing
# ---------------------------------------------------------------------------
def _parse_tsv_chunk(
    lines: list[str],
    store_bitboards: bool = False,
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Parse a chunk of `fen \\t white_cp \\t white_wdl` lines without chess.Board."""
    n = len(lines)
    tokens = np.full((n, MAX_PIECES), PAD_RAW_IDX, dtype=np.int16)
    piece_bb = np.zeros((n, 12), dtype=np.uint64) if store_bitboards else None
    stm_arr = np.zeros(n, dtype=np.uint8)
    wk_arr = np.zeros(n, dtype=np.uint8)
    bk_arr = np.zeros(n, dtype=np.uint8)
    pc_arr = np.zeros(n, dtype=np.uint8)
    cp_arr = np.zeros(n, dtype=np.float32)
    wdl_arr = np.zeros(n, dtype=np.float32)

    char_map = PIECE_CHAR_TO_IDX
    valid = 0

    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        try:
            w_cp = float(parts[1])
            w_wdl = float(parts[2])
        except ValueError:
            continue
        if not (math.isfinite(w_cp) and math.isfinite(w_wdl)):
            continue

        fen_parts = parts[0].split()
        if len(fen_parts) < 2:
            continue
        placement, stm_str = fen_parts[0], fen_parts[1]
        if stm_str == "w":
            stm = 1
        elif stm_str == "b":
            stm = 0
        else:
            continue

        ranks = placement.split("/")
        if len(ranks) != 8:
            continue

        bbs = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] if store_bitboards else None
        row_tok = tokens[valid]
        pos = 0
        wk_sq = -1
        bk_sq = -1
        ok = True

        for fen_r, rank_str in enumerate(ranks):
            r = 7 - fen_r
            f = 0
            for ch in rank_str:
                o = ord(ch)
                if 49 <= o <= 56:  # '1'..'8'
                    f += o - 48
                else:
                    pt12 = char_map.get(ch, -1)
                    if pt12 < 0 or f >= 8 or pos >= MAX_PIECES:
                        ok = False
                        break
                    sq = (r << 3) | f
                    if bbs is not None:
                        bbs[pt12] |= 1 << sq
                    row_tok[pos] = pt12 * 64 + sq
                    pos += 1
                    if pt12 == 5:
                        wk_sq = sq
                    elif pt12 == 11:
                        bk_sq = sq
                    f += 1
            if not ok or f != 8:
                ok = False
                break

        if not ok or wk_sq < 0 or bk_sq < 0:
            continue

        if pos < MAX_PIECES:
            row_tok[pos:] = PAD_RAW_IDX
        if piece_bb is not None and bbs is not None:
            piece_bb[valid] = bbs
        stm_arr[valid] = stm
        wk_arr[valid] = wk_sq
        bk_arr[valid] = bk_sq
        pc_arr[valid] = pos
        cp_arr[valid] = w_cp
        wdl_arr[valid] = w_wdl
        valid += 1

    return (
        tokens[:valid],
        piece_bb[:valid] if piece_bb is not None else None,
        stm_arr[:valid],
        wk_arr[:valid],
        bk_arr[:valid],
        pc_arr[:valid],
        cp_arr[:valid],
        wdl_arr[:valid],
    )


def _parse_tsv_chunk_bb(lines: list[str]):
    return _parse_tsv_chunk(lines, store_bitboards=True)


def _iter_line_chunks(tsv_path: Path, chunk_lines: int = 200_000) -> Iterator[list[str]]:
    buf: list[str] = []
    with tsv_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            buf.append(line)
            if len(buf) >= chunk_lines:
                yield buf
                buf = []
    if buf:
        yield buf


def preprocess_tsv(
    tsv_path: Path,
    cache_path: Path,
    seed: int = DEFAULT_SEED,
    val_frac: float = DEFAULT_VAL_FRAC,
    workers: int = 4,
    cache_format: str = "mmap",
    store_bitboards: bool = False,
) -> Path:
    """Parse TSV once (streaming chunks to bound RAM) and save globally shuffled 95/5 binary dataset."""
    if not tsv_path.is_file():
        raise FileNotFoundError(f"Source TSV not found: {tsv_path}")

    t0 = time.perf_counter()
    print(f"[preprocess] Streaming {tsv_path} (workers={workers}, seed={seed}, bitboards={store_bitboards})...")

    worker_fn = _parse_tsv_chunk_bb if store_bitboards else _parse_tsv_chunk
    parts = []
    chunk_iter = _iter_line_chunks(tsv_path, chunk_lines=200_000)
    if workers > 1:
        try:
            ctx = mp.get_context("fork")
        except ValueError:
            ctx = mp.get_context()
        with ctx.Pool(workers) as pool:
            for p in pool.imap(worker_fn, chunk_iter, chunksize=1):
                if len(p[0]) > 0:
                    parts.append(p)
    else:
        for chunk in chunk_iter:
            p = worker_fn(chunk)
            if len(p[0]) > 0:
                parts.append(p)

    if not parts:
        raise RuntimeError(f"No valid Chess960 positions parsed from {tsv_path}")

    field_indices = [
        ("piece_tokens", 0),
        ("stm", 2),
        ("wk_sq", 3),
        ("bk_sq", 4),
        ("piece_count", 5),
        ("white_cp", 6),
        ("white_wdl", 7),
    ]
    if store_bitboards:
        field_indices.append(("piece_bb", 1))

    arrays: dict[str, np.ndarray] = {}
    for name, idx in field_indices:
        arrays[name] = np.concatenate([p[idx] for p in parts], axis=0)
    del parts

    # Global permutation across all games before 95/5 split.
    n = len(arrays["white_cp"])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(1, int(round(n * val_frac)))
    n_train = n - n_val
    if n_train <= 0:
        raise ValueError(f"Dataset too small ({n}) for val_frac={val_frac}")

    meta = {
        "source_tsv": str(tsv_path),
        "num_positions": int(n),
        "n_train": int(n_train),
        "n_val": int(n_val),
        "seed": int(seed),
        "val_frac": float(val_frac),
        "has_bitboards": bool(store_bitboards),
        "globally_shuffled": True,
    }

    if cache_format == "mmap":
        cache_path.mkdir(parents=True, exist_ok=True)
        for name in list(arrays.keys()):
            permuted = arrays.pop(name)[perm]
            np.save(cache_path / f"{name}.npy", permuted)
            del permuted
        (cache_path / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    elif cache_format == "npz":
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        permuted_dict: dict[str, np.ndarray] = {}
        for name in list(arrays.keys()):
            permuted_dict[name] = arrays.pop(name)[perm]
        permuted_dict["meta_json"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
        np.savez(cache_path, **permuted_dict)
    elif cache_format == "pt":
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        pt_dict: dict[str, object] = {"meta": meta}
        for name in list(arrays.keys()):
            arr = arrays.pop(name)[perm]
            if arr.dtype == np.uint64:
                arr = arr.view(np.int64)
            pt_dict[name] = torch.from_numpy(arr)
        torch.save(pt_dict, cache_path)
    else:
        raise ValueError(f"Unsupported cache_format: {cache_format}")

    elapsed = time.perf_counter() - t0
    print(
        f"[preprocess] Saved {n:,} globally shuffled positions (train={n_train:,}, val={n_val:,}) "
        f"to {cache_path} ({cache_format}) in {elapsed:.2f}s"
    )
    return cache_path


# ---------------------------------------------------------------------------
# Fast Dataset & Batch Loader
# ---------------------------------------------------------------------------
@dataclass
class PositionBatch:
    """Batch of Chess960 positions passed to `CompactNNUE`."""

    piece_tokens: torch.Tensor
    stm: torch.Tensor
    wk_sq: torch.Tensor
    bk_sq: torch.Tensor
    piece_count: torch.Tensor


class BinarySplitStore:
    """Loads train/val splits from binary cache into GPU VRAM or CPU memmap."""

    CORE_FIELDS = (
        "piece_tokens",
        "stm",
        "wk_sq",
        "bk_sq",
        "piece_count",
        "white_cp",
        "white_wdl",
    )

    def __init__(
        self,
        cache_path: Path,
        device: torch.device,
        preload_gpu: bool = True,
    ) -> None:
        t0 = time.perf_counter()
        self.device = device
        self.preload_gpu = preload_gpu and device.type == "cuda"

        raw_arrays: dict[str, np.ndarray | torch.Tensor] = {}
        if cache_path.is_dir():
            meta = json.loads((cache_path / "meta.json").read_text(encoding="utf-8"))
            for name in self.CORE_FIELDS:
                raw_arrays[name] = np.load(cache_path / f"{name}.npy", mmap_mode="r")
        elif cache_path.suffix == ".npz":
            npz = np.load(cache_path, allow_pickle=False)
            meta = json.loads(bytes(npz["meta_json"].tolist()).decode("utf-8"))
            for name in self.CORE_FIELDS:
                raw_arrays[name] = npz[name]
        elif cache_path.suffix == ".pt":
            obj = torch.load(cache_path, map_location="cpu", weights_only=False)
            meta = obj["meta"]
            for name in self.CORE_FIELDS:
                raw_arrays[name] = obj[name]
        else:
            raise FileNotFoundError(f"Unrecognized binary cache path: {cache_path}")

        self.meta = meta
        self.n_total = int(meta["num_positions"])
        self.n_train = int(meta["n_train"])
        self.n_val = int(meta["n_val"])

        self.train_tensors: dict[str, torch.Tensor] = {}
        self.val_tensors: dict[str, torch.Tensor] = {}

        target_dev = device if self.preload_gpu else torch.device("cpu")
        for name, arr in raw_arrays.items():
            if isinstance(arr, np.ndarray):
                tr_t = torch.from_numpy(np.array(arr[: self.n_train], copy=True))
                va_t = torch.from_numpy(np.array(arr[self.n_train :], copy=True))
            else:
                tr_t = arr[: self.n_train].contiguous()
                va_t = arr[self.n_train :].contiguous()
            self.train_tensors[name] = tr_t.to(target_dev, non_blocking=False)
            self.val_tensors[name] = va_t.to(target_dev, non_blocking=False)

        elapsed = time.perf_counter() - t0
        loc = f"GPU ({device})" if self.preload_gpu else "CPU RAM"
        print(
            f"[data] Loaded train={self.n_train:,} val={self.n_val:,} into {loc} "
            f"in {elapsed:.2f}s"
        )

    def _slice_split(
        self,
        tensors: dict[str, torch.Tensor],
        idx: torch.Tensor,
    ) -> tuple[PositionBatch, torch.Tensor, torch.Tensor]:
        dev = self.device
        if not self.preload_gpu:
            idx_cpu = idx.cpu()
            batch = PositionBatch(
                piece_tokens=tensors["piece_tokens"][idx_cpu].to(dev, non_blocking=True),
                stm=tensors["stm"][idx_cpu].to(dev, non_blocking=True),
                wk_sq=tensors["wk_sq"][idx_cpu].to(dev, non_blocking=True),
                bk_sq=tensors["bk_sq"][idx_cpu].to(dev, non_blocking=True),
                piece_count=tensors["piece_count"][idx_cpu].to(dev, non_blocking=True),
            )
            return (
                batch,
                tensors["white_cp"][idx_cpu].to(dev, non_blocking=True),
                tensors["white_wdl"][idx_cpu].to(dev, non_blocking=True),
            )

        batch = PositionBatch(
            piece_tokens=tensors["piece_tokens"][idx],
            stm=tensors["stm"][idx],
            wk_sq=tensors["wk_sq"][idx],
            bk_sq=tensors["bk_sq"][idx],
            piece_count=tensors["piece_count"][idx],
        )
        return batch, tensors["white_cp"][idx], tensors["white_wdl"][idx]

    def iter_train_batches(
        self, batch_size: int, shuffle: bool = True
    ) -> Iterator[tuple[PositionBatch, torch.Tensor, torch.Tensor]]:
        gen_dev = self.device if self.preload_gpu else torch.device("cpu")
        if shuffle:
            order = torch.randperm(self.n_train, device=gen_dev)
        else:
            order = torch.arange(self.n_train, device=gen_dev)
        for s0 in range(0, self.n_train, batch_size):
            yield self._slice_split(self.train_tensors, order[s0 : s0 + batch_size])

    def iter_val_batches(
        self, batch_size: int = 32768
    ) -> Iterator[tuple[PositionBatch, torch.Tensor, torch.Tensor]]:
        gen_dev = self.device if self.preload_gpu else torch.device("cpu")
        order = torch.arange(self.n_val, device=gen_dev)
        for s0 in range(0, self.n_val, batch_size):
            yield self._slice_split(self.val_tensors, order[s0 : s0 + batch_size])


# ---------------------------------------------------------------------------
# Anchored Chess Logistic Loss (Clamped + Rescaled Targets, AMP-safe)
# ---------------------------------------------------------------------------
def compute_target_cp(
    white_cp: torch.Tensor,
    cp_clamp: float = DEFAULT_CP_CLAMP,
    target_cp_scale: float = DEFAULT_TARGET_CP_SCALE,
) -> torch.Tensor:
    return torch.clamp(white_cp.float(), -cp_clamp, cp_clamp) * target_cp_scale


def anchored_chess_logistic_loss(
    model_cp: torch.Tensor,
    white_cp: torch.Tensor,
    white_wdl: torch.Tensor,
    piece_count: torch.Tensor | None = None,
    wdl_weight: float = DEFAULT_WDL_WEIGHT,
    cp_clamp: float = DEFAULT_CP_CLAMP,
    target_cp_scale: float = DEFAULT_TARGET_CP_SCALE,
    endgame_weight: float = DEFAULT_ENDGAME_WEIGHT,
) -> torch.Tensor:
    """Anchored MSE loss in win-probability space (`SCALE = ln(10)/400`), with optional endgame upweighting."""
    cp_scaled = compute_target_cp(white_cp, cp_clamp=cp_clamp, target_cp_scale=target_cp_scale)
    target = (1.0 - wdl_weight) * torch.sigmoid(cp_scaled * SCALE) + wdl_weight * white_wdl.float()
    pred = torch.sigmoid(model_cp.float() * SCALE)
    sq_err = (pred - target) ** 2
    if piece_count is not None and endgame_weight != 1.0:
        w = torch.where(piece_count <= 10, float(endgame_weight), 1.0)
        return (sq_err * w).sum() / w.sum().clamp_min(1e-6)
    return sq_err.mean()


# ---------------------------------------------------------------------------
# Production CompactNNUE (704 -> 48)x2 -> 1 + Mirrored PSQT (336 -> 4)
# ---------------------------------------------------------------------------
def _ste_quantize(x: torch.Tensor, q: int, max_int: int | None = None) -> torch.Tensor:
    scaled = x * float(q)
    if max_int is not None:
        scaled = torch.clamp(scaled, -float(max_int), float(max_int))
    q_w = torch.round(scaled) / float(q)
    return x + (q_w - x).detach()


class CompactNNUE(nn.Module):
    """Quantized dual-perspective SCReLU NNUE `(704 -> H)x2 -> 1` + mirrored PSQT skip.

    - `FT_W` (`704 x H`) clamped to `[-127/QA, 127/QA]` -> Format B `int8`.
    - `OUT_W` (`8 x 2H`) clamped to `[-127/QB, 127/QB]` -> Format B `int8`.
    - `PSQT` (`336 x 4` phase buckets) stored in `int16` (`1 cp` resolution)
      packed via Format B (`+3,360` B) and merged at runtime into `FT_BOTH[4][768, 2*H + 4]`.
    - `FT_B` (`int16` scaled by `QA`) & `OUT_B` (`int32` scaled by `QA*QA*QB`)
      kept as exact plain integer tuples.
    """

    def __init__(
        self,
        hidden_size: int = 48,
        buckets: int = NUM_BUCKETS,
        qa: int = DEFAULT_QA,
        qb: int = DEFAULT_QB,
        eval_scale: int = DEFAULT_EVAL_SCALE,
        ft_max_int: int = DEFAULT_FT_MAX_INT,
        out_max_int: int = DEFAULT_FT_MAX_INT,
        use_psqt: bool = True,
        psqt_buckets: int = PSQT_BUCKETS,
        quant_aware: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.buckets = int(buckets)
        self.qa = int(qa)
        self.qb = int(qb)
        self.eval_scale = int(eval_scale)
        self.ft_max_int = int(ft_max_int)
        self.out_max_int = int(out_max_int)
        self.use_psqt = bool(use_psqt)
        self.psqt_buckets = int(psqt_buckets) if self.use_psqt else 0
        self.quant_aware = bool(quant_aware)

        self.ft_limit = float(self.ft_max_int) / float(self.qa)
        self.ft_bias_limit = 512.0 / float(self.qa)
        self.out_w_limit = float(self.out_max_int) / float(self.qb)

        map_w, map_b = build_raw_to_704_tables()
        self.register_buffer("map_w704", torch.from_numpy(map_w))
        self.register_buffer("map_b704", torch.from_numpy(map_b))

        self.ft = nn.EmbeddingBag(NUM_ACTIVE_704 + 1, self.hidden_size, mode="sum", padding_idx=PAD_704)
        self.ft_bias = nn.Parameter(torch.full((self.hidden_size,), 0.12))
        self.out_w = nn.Embedding(self.buckets, 2 * self.hidden_size)
        self.out_b = nn.Parameter(torch.full((self.buckets,), 15.0 / float(self.eval_scale)))

        nn.init.normal_(self.ft.weight, std=0.14 / math.sqrt(self.hidden_size))
        nn.init.normal_(self.out_w.weight, std=0.15 / math.sqrt(2 * self.hidden_size))

        if self.use_psqt:
            self.psqt = nn.EmbeddingBag(NUM_OWN_336 + 1, self.psqt_buckets, mode="sum", padding_idx=PAD_OWN_336)
            with torch.no_grad():
                self.psqt.weight[:48].fill_(80.0)
                self.psqt.weight[48:112].fill_(300.0)
                self.psqt.weight[112:176].fill_(320.0)
                self.psqt.weight[176:240].fill_(470.0)
                self.psqt.weight[240:304].fill_(900.0)
                self.psqt.weight[304:336].zero_()
                self.psqt.weight[PAD_OWN_336].zero_()
        else:
            self.psqt = None

        with torch.no_grad():
            self.ft.weight[PAD_704].zero_()
            self.post_step()

    def _to_704_indices(
        self,
        piece_tokens: torch.Tensor,
        stm: torch.Tensor,
        wk_sq: torch.Tensor,
        bk_sq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tok = piece_tokens.long()
        w_flip = ((wk_sq.long() & 7) >= 4).long().unsqueeze(1)
        b_flip = ((bk_sq.long() & 7) >= 4).long().unsqueeze(1)
        w_idx = self.map_w704[w_flip, tok]
        b_idx = self.map_b704[b_flip, tok]
        stm_is_w = (stm > 0).unsqueeze(1)
        stm_idx = torch.where(stm_is_w, w_idx, b_idx)
        nstm_idx = torch.where(stm_is_w, b_idx, w_idx)
        return stm_idx, nstm_idx

    def _piece_count_buckets(self, piece_count: torch.Tensor) -> torch.Tensor:
        return torch.clamp((piece_count.long() - 2) >> 2, 0, self.buckets - 1)

    def _psqt_buckets(self, piece_count: torch.Tensor) -> torch.Tensor:
        div = (MAX_PIECES + self.psqt_buckets - 1) // self.psqt_buckets
        return torch.clamp((piece_count.long() - 2) // div, 0, self.psqt_buckets - 1)

    def forward(self, batch: PositionBatch) -> torch.Tensor:
        stm_idx, nstm_idx = self._to_704_indices(
            batch.piece_tokens, batch.stm, batch.wk_sq, batch.bk_sq
        )
        buckets = self._piece_count_buckets(batch.piece_count)

        if self.quant_aware:
            ft_w = _ste_quantize(self.ft.weight, self.qa, self.ft_max_int)
            ft_b = _ste_quantize(self.ft_bias, self.qa, 32767)
            acc_s = F.embedding_bag(stm_idx, ft_w, mode="sum", padding_idx=PAD_704) + ft_b
            acc_n = F.embedding_bag(nstm_idx, ft_w, mode="sum", padding_idx=PAD_704) + ft_b
        else:
            acc_s = self.ft(stm_idx) + self.ft_bias
            acc_n = self.ft(nstm_idx) + self.ft_bias

        cs = torch.clamp(acc_s, 0.0, 1.0)
        cn = torch.clamp(acc_n, 0.0, 1.0)
        act = torch.cat([cs * cs, cn * cn], dim=1).float()
        if self.quant_aware:
            w2_b = _ste_quantize(self.out_w.weight.float(), self.qb, self.out_max_int)[buckets]
            b2_b = self.out_b.float()[buckets]
        else:
            w2_b = self.out_w(buckets).float()
            b2_b = self.out_b.float()[buckets]

        stm_cp = ((act * w2_b).sum(dim=1) + b2_b) * float(self.eval_scale)

        if self.psqt is not None:
            own_s = torch.clamp(stm_idx, max=PAD_OWN_336)
            own_n = torch.clamp(nstm_idx, max=PAD_OWN_336)
            ps_w = (
                _ste_quantize(self.psqt.weight.float(), 1, 32767)
                if self.quant_aware
                else self.psqt.weight.float()
            )
            ps_s = F.embedding_bag(own_s, ps_w, mode="sum", padding_idx=PAD_OWN_336)
            ps_n = F.embedding_bag(own_n, ps_w, mode="sum", padding_idx=PAD_OWN_336)
            pb = self._psqt_buckets(batch.piece_count)
            ps_diff = (ps_s - ps_n).gather(1, pb.unsqueeze(1)).squeeze(1)
            stm_cp = stm_cp + ps_diff

        return torch.where(batch.stm > 0, stm_cp, -stm_cp)

    @torch.no_grad()
    def forward_quantized_int(
        self,
        piece_tokens: torch.Tensor,
        stm: torch.Tensor,
        wk_sq: torch.Tensor,
        bk_sq: torch.Tensor,
        piece_count: torch.Tensor,
        qa_override: int | None = None,
        ft_max_override: int | None = None,
        out_max_override: int | None = None,
    ) -> torch.Tensor:
        """Exact integer quantized forward matching `NumpyNNUERuntime` (`max_abs_diff == 0`)."""
        qa = self.qa if qa_override is None else int(qa_override)
        ft_max = self.ft_max_int if ft_max_override is None else int(ft_max_override)
        out_max = self.out_max_int if out_max_override is None else int(out_max_override)
        qb = self.qb
        dev = piece_tokens.device

        ft_w_q = torch.clamp(
            torch.round(self.ft.weight[:NUM_ACTIVE_704].float() * qa),
            -ft_max,
            ft_max,
        ).to(torch.int64)
        ft_w_pad = torch.cat(
            [ft_w_q, torch.zeros((1, self.hidden_size), dtype=torch.int64, device=dev)],
            dim=0,
        )
        ft_b_q = torch.clamp(torch.round(self.ft_bias.float() * qa), -32767, 32767).to(torch.int64)
        out_w_q = torch.clamp(
            torch.round(self.out_w.weight.float() * qb),
            -out_max,
            out_max,
        ).to(torch.int64)
        out_b_q = torch.round(self.out_b.float() * (qa * qa * qb)).to(torch.int64)

        stm_idx, nstm_idx = self._to_704_indices(piece_tokens, stm, wk_sq, bk_sq)
        acc_s = torch.clamp(ft_w_pad[stm_idx].sum(dim=1) + ft_b_q, 0, qa)
        acc_n = torch.clamp(ft_w_pad[nstm_idx].sum(dim=1) + ft_b_q, 0, qa)
        act = torch.cat([acc_s * acc_s, acc_n * acc_n], dim=1)

        bkt = self._piece_count_buckets(piece_count)
        total = (act * out_w_q[bkt]).sum(dim=1) + out_b_q[bkt]
        denom = qa * qa * qb
        stm_cp = torch.div(total * self.eval_scale, denom, rounding_mode="floor")

        if self.psqt is not None:
            ps_q = torch.clamp(torch.round(self.psqt.weight[:NUM_OWN_336].float()), -32767, 32767).to(torch.int64)
            ps_pad = torch.cat(
                [ps_q, torch.zeros((1, self.psqt_buckets), dtype=torch.int64, device=dev)],
                dim=0,
            )
            own_s = torch.clamp(stm_idx, max=PAD_OWN_336)
            own_n = torch.clamp(nstm_idx, max=PAD_OWN_336)
            pb = self._psqt_buckets(piece_count)
            ps_s = ps_pad[own_s].sum(dim=1).gather(1, pb.unsqueeze(1)).squeeze(1)
            ps_n = ps_pad[own_n].sum(dim=1).gather(1, pb.unsqueeze(1)).squeeze(1)
            stm_cp = stm_cp + (ps_s - ps_n)

        return torch.where(stm > 0, stm_cp, -stm_cp)

    @torch.no_grad()
    def post_step(self) -> None:
        self.ft.weight[:NUM_ACTIVE_704].clamp_(-self.ft_limit, self.ft_limit)
        self.ft.weight[PAD_704].zero_()
        self.ft_bias.clamp_(-self.ft_bias_limit, self.ft_bias_limit)
        self.out_w.weight.clamp_(-self.out_w_limit, self.out_w_limit)
        if self.psqt is not None:
            self.psqt.weight[:NUM_OWN_336].clamp_(-32767.0, 32767.0)
            self.psqt.weight[PAD_OWN_336].zero_()

    def export_weights(self, out_path: Path, parity_positions: int = 1000) -> None:
        export_from_arrays(
            ft_w_f=self.ft.weight.detach().cpu().numpy(),
            ft_b_f=self.ft_bias.detach().cpu().numpy(),
            out_w_f=self.out_w.weight.detach().cpu().numpy(),
            out_b_f=self.out_b.detach().cpu().numpy(),
            out_path=out_path,
            qa=self.qa,
            qb=self.qb,
            eval_scale=self.eval_scale,
            ft_max_int=self.ft_max_int,
            out_max_int=self.out_max_int,
            psqt_f=self.psqt.weight.detach().cpu().numpy() if self.psqt is not None else None,
            parity_positions=parity_positions,
            torch_model=self,
        )


def build_model(args: argparse.Namespace) -> CompactNNUE:
    return CompactNNUE(
        hidden_size=args.hidden_size,
        buckets=args.buckets,
        qa=args.qa,
        qb=args.qb,
        eval_scale=args.eval_scale,
        ft_max_int=args.ft_max_int,
        out_max_int=args.out_max_int,
        use_psqt=args.psqt,
        psqt_buckets=args.psqt_buckets,
        quant_aware=(not args.no_quant_aware) and (args.qat_epochs >= args.epochs > 0),
    )


# ---------------------------------------------------------------------------
# Validation & Training Loop
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_validation(
    model: CompactNNUE,
    store: BinarySplitStore,
    wdl_weight: float = DEFAULT_WDL_WEIGHT,
    cp_clamp: float = DEFAULT_CP_CLAMP,
    target_cp_scale: float = DEFAULT_TARGET_CP_SCALE,
    eval_format_a: bool = False,
) -> dict[str, float]:
    model.eval()
    mse_sum = 0.0
    q_mse_sum = 0.0
    eg_q_mse_sum = 0.0
    eg_total = 0
    qf_mae_sum = 0.0
    fa_mse_sum = 0.0
    fa_mae_sum = 0.0
    cp_sq_sum = 0.0
    mod_sq_sum = 0.0
    tgt_sq_sum = 0.0
    total = 0

    for batch, white_cp, white_wdl in store.iter_val_batches(batch_size=32768):
        pred_cp = model(batch)
        q_cp = model.forward_quantized_int(
            batch.piece_tokens, batch.stm, batch.wk_sq, batch.bk_sq, batch.piece_count
        ).float()

        cp_scaled = compute_target_cp(white_cp, cp_clamp=cp_clamp, target_cp_scale=target_cp_scale)
        target_wp = (1.0 - wdl_weight) * torch.sigmoid(cp_scaled * SCALE) + wdl_weight * white_wdl.float()
        pred_wp = torch.sigmoid(pred_cp * SCALE)
        q_wp = torch.sigmoid(q_cp * SCALE)

        q_sq = (q_wp - target_wp) ** 2
        eg_mask = batch.piece_count <= 10
        mse_sum += float(((pred_wp - target_wp) ** 2).sum())
        q_mse_sum += float(q_sq.sum())
        if bool(eg_mask.any()):
            eg_q_mse_sum += float(q_sq[eg_mask].sum())
            eg_total += int(eg_mask.sum())
        qf_mae_sum += float((q_cp - pred_cp).abs().sum())
        cp_sq_sum += float(((pred_cp - cp_scaled) ** 2).sum())
        mod_sq_sum += float((pred_cp * pred_cp).sum())
        tgt_sq_sum += float((cp_scaled * cp_scaled).sum())

        if eval_format_a:
            fa_cp = model.forward_quantized_int(
                batch.piece_tokens,
                batch.stm,
                batch.wk_sq,
                batch.bk_sq,
                batch.piece_count,
                qa_override=32,
                ft_max_override=46,
                out_max_override=127,
            ).float()
            fa_wp = torch.sigmoid(fa_cp * SCALE)
            fa_mse_sum += float(((fa_wp - target_wp) ** 2).sum())
            fa_mae_sum += float((fa_cp - pred_cp).abs().sum())

        total += len(white_cp)

    rms_model = math.sqrt(mod_sq_sum / max(1, total))
    rms_target = math.sqrt(tgt_sq_sum / max(1, total))
    out = {
        "val_mse": mse_sum / max(1, total),
        "quant_val_mse": q_mse_sum / max(1, total),
        "eg_quant_val_mse": eg_q_mse_sum / max(1, eg_total),
        "quant_float_mae_cp": qf_mae_sum / max(1, total),
        "val_cp_rmse": math.sqrt(cp_sq_sum / max(1, total)),
        "scale_ratio": rms_model / max(1e-6, rms_target),
    }
    if eval_format_a:
        out["fmtA_val_mse"] = fa_mse_sum / max(1, total)
        out["fmtA_float_mae_cp"] = fa_mae_sum / max(1, total)
    return out


def _average_state_dicts(states: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    avg: dict[str, torch.Tensor] = {}
    n = float(len(states))
    for k, v0 in states[0].items():
        if v0.is_floating_point():
            acc = v0.detach().float().clone()
            for st in states[1:]:
                acc.add_(st[k].detach().float())
            avg[k] = (acc / n).to(dtype=v0.dtype)
        else:
            avg[k] = v0.detach().clone()
    return avg


def train_and_validate(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cache_path = Path(args.cache_path)
    tsv_path = Path(args.tsv)

    cache_exists = (
        (cache_path.is_dir() and (cache_path / "meta.json").is_file())
        if args.cache_format == "mmap"
        else cache_path.is_file()
    )
    if args.reprocess or not cache_exists:
        preprocess_tsv(
            tsv_path=tsv_path,
            cache_path=cache_path,
            seed=args.seed,
            val_frac=args.val_frac,
            workers=args.workers,
            cache_format=args.cache_format,
            store_bitboards=bool(args.store_bitboards and not args.no_bitboards),
        )
    if args.preprocess_only:
        return

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")
    model = build_model(args).to(device)
    qat_epochs = 0 if args.no_quant_aware else max(0, int(args.qat_epochs))
    qat_start = (args.epochs - qat_epochs + 1) if qat_epochs > 0 else (args.epochs + 1)
    swa_last = max(0, int(args.swa_last))
    swa_start = (args.epochs - swa_last + 1) if swa_last > 0 else (args.epochs + 1)
    print(
        f"[train] Device={device} (AMP={use_amp}) | CompactNNUE(704 -> {model.hidden_size}x2 -> 1, "
        f"buckets={model.buckets}, psqt={model.use_psqt}[{model.psqt_buckets}], QA={model.qa}, QB={model.qb}, "
        f"cp_clamp={args.cp_clamp}, cp_scale={args.target_cp_scale}, wdl_w={args.wdl_weight}, "
        f"eg_w={args.endgame_weight}, qat_last={qat_epochs}, swa_last={swa_last}) "
        f"| Params={sum(p.numel() for p in model.parameters()):,}"
    )

    store = BinarySplitStore(
        cache_path=cache_path,
        device=device,
        preload_gpu=not args.no_preload_gpu,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, (store.n_train + args.batch_size - 1) // args.batch_size)
    warmup_steps = int(args.warmup_epochs * steps_per_epoch)
    total_steps = max(1, args.epochs * steps_per_epoch)
    min_ratio = args.eta_min / max(1e-12, args.lr)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(0.01, float(step + 1) / float(warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return min_ratio + (1.0 - min_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    log_path = Path(args.log_out)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = [
        f"# CompactNNUE v3 H={model.hidden_size} buckets={model.buckets} psqt={model.use_psqt} "
        f"psqt_buckets={model.psqt_buckets} QA={model.qa} QB={model.qb} EVAL_SCALE={model.eval_scale} "
        f"seed={args.seed} lr={args.lr}->{args.eta_min} warmup={args.warmup_epochs}ep "
        f"batch={args.batch_size} epochs={args.epochs} wd={args.weight_decay} "
        f"cp_clamp={args.cp_clamp} target_cp_scale={args.target_cp_scale} wdl_w={args.wdl_weight} "
        f"eg_w={args.endgame_weight} qat_epochs={qat_epochs} swa_last={swa_last}",
        "epoch\ttrain_mse\tval_mse\tquant_val_mse\teg_q_val_mse\tquant_vs_float_mae_cp\tscale_ratio\tq_mode\telapsed_s",
    ]

    best_q_val_mse = float("inf")
    ckpt_path = Path(args.ckpt_out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    swa_states: list[dict[str, torch.Tensor]] = []

    init_m = evaluate_validation(
        model,
        store,
        wdl_weight=args.wdl_weight,
        cp_clamp=args.cp_clamp,
        target_cp_scale=args.target_cp_scale,
    )
    print(
        f"[val  0] val_MSE={init_m['val_mse']:.6f} | q_val_MSE={init_m['quant_val_mse']:.6f} "
        f"| eg_q_MSE={init_m['eg_quant_val_mse']:.6f} | q_MAE={init_m['quant_float_mae_cp']:.2f}cp "
        f"| cp_RMSE={init_m['val_cp_rmse']:.1f} | scale={init_m['scale_ratio']:.3f}"
    )

    model_cfg = {
        "hidden_size": model.hidden_size,
        "buckets": model.buckets,
        "qa": model.qa,
        "qb": model.qb,
        "eval_scale": model.eval_scale,
        "ft_max_int": model.ft_max_int,
        "out_max_int": model.out_max_int,
        "use_psqt": model.use_psqt,
        "psqt_buckets": model.psqt_buckets,
    }

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        prev_qat = model.quant_aware
        model.quant_aware = epoch >= qat_start
        if model.quant_aware and not prev_qat:
            print(f"[phase] Epoch {epoch}: enabling STE Quantization-Aware Fine-Tuning (final {args.epochs - epoch + 1} epochs)")
        model.train()
        train_loss_sum = 0.0
        n_batches = 0

        for batch, white_cp, white_wdl in store.iter_train_batches(args.batch_size, shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                model_cp = model(batch)
                loss = anchored_chess_logistic_loss(
                    model_cp,
                    white_cp,
                    white_wdl,
                    piece_count=batch.piece_count,
                    wdl_weight=args.wdl_weight,
                    cp_clamp=args.cp_clamp,
                    target_cp_scale=args.target_cp_scale,
                    endgame_weight=args.endgame_weight,
                )
            prev_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= prev_scale:
                scheduler.step()
            model.post_step()

            train_loss_sum += float(loss.detach())
            n_batches += 1

        ep_time = time.perf_counter() - ep_t0
        train_mse = train_loss_sum / max(1, n_batches)
        m = evaluate_validation(
            model,
            store,
            wdl_weight=args.wdl_weight,
            cp_clamp=args.cp_clamp,
            target_cp_scale=args.target_cp_scale,
        )

        if epoch >= swa_start:
            swa_states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

        improved = ""
        if m["quant_val_mse"] < best_q_val_mse:
            best_q_val_mse = m["quant_val_mse"]
            improved = " *"
            torch.save(
                {"epoch": epoch, "config": model_cfg, "model": model.state_dict(), "metrics": m},
                ckpt_path,
            )

        q_mode = "qat" if model.quant_aware else "float"
        log_lines.append(
            f"{epoch}\t{train_mse:.8f}\t{m['val_mse']:.8f}\t{m['quant_val_mse']:.8f}\t"
            f"{m['eg_quant_val_mse']:.8f}\t{m['quant_float_mae_cp']:.4f}\t{m['scale_ratio']:.4f}\t{q_mode}\t{ep_time:.2f}"
        )
        log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

        print(
            f"[epoch {epoch:2d}/{args.epochs}] ({ep_time:.2f}s, {q_mode}) "
            f"train={train_mse:.6f} | val={m['val_mse']:.6f} | q_val={m['quant_val_mse']:.6f} | "
            f"eg_q={m['eg_quant_val_mse']:.6f} | q_MAE={m['quant_float_mae_cp']:.2f}cp | "
            f"scale={m['scale_ratio']:.3f}{improved}"
        )

    best = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    final_m = evaluate_validation(
        model,
        store,
        wdl_weight=args.wdl_weight,
        cp_clamp=args.cp_clamp,
        target_cp_scale=args.target_cp_scale,
        eval_format_a=True,
    )
    selected_label = f"best_ep_{best['epoch']}"
    print(
        f"[best ep {best['epoch']}] Format B ([-127,127], QA={model.qa}): "
        f"q_val_MSE={final_m['quant_val_mse']:.6f} (eg_q={final_m['eg_quant_val_mse']:.6f}, "
        f"q_MAE={final_m['quant_float_mae_cp']:.2f}cp) | Format A ([-46,46], QA=32): "
        f"q_val_MSE={final_m['fmtA_val_mse']:.6f} (q_MAE={final_m['fmtA_float_mae_cp']:.2f}cp)"
    )

    if len(swa_states) >= 2:
        swa_sd = _average_state_dicts(swa_states)
        model.load_state_dict({k: v.to(device) for k, v in swa_sd.items()})
        model.post_step()
        swa_m = evaluate_validation(
            model,
            store,
            wdl_weight=args.wdl_weight,
            cp_clamp=args.cp_clamp,
            target_cp_scale=args.target_cp_scale,
            eval_format_a=True,
        )
        print(
            f"[SWA last {len(swa_states)}] q_val_MSE={swa_m['quant_val_mse']:.6f} "
            f"(eg_q={swa_m['eg_quant_val_mse']:.6f}, q_MAE={swa_m['quant_float_mae_cp']:.2f}cp, "
            f"scale={swa_m['scale_ratio']:.3f})"
        )
        if swa_m["quant_val_mse"] < final_m["quant_val_mse"]:
            final_m = swa_m
            selected_label = f"swa_last_{len(swa_states)}"
            torch.save(
                {"epoch": selected_label, "config": model_cfg, "model": model.state_dict(), "metrics": swa_m},
                ckpt_path,
            )
            print(f"[select] SWA improved q_val_MSE -> exporting {selected_label}")
        else:
            model.load_state_dict(best["model"])
            print(f"[select] Best single epoch ({selected_label}) beat SWA -> exporting {selected_label}")

    log_lines.append(
        f"# selected={selected_label} fmtB_q_val_mse={final_m['quant_val_mse']:.8f} "
        f"eg_q_val_mse={final_m['eg_quant_val_mse']:.8f} fmtB_q_mae={final_m['quant_float_mae_cp']:.4f} "
        f"fmtA_q_val_mse={final_m['fmtA_val_mse']:.8f} fmtA_q_mae={final_m['fmtA_float_mae_cp']:.4f}"
    )
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    model.export_weights(Path(args.out), parity_positions=args.parity_positions)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Kaggle T4 GPU CompactNNUE v3 Trainer (H=48 + PSQT, Endgame/QAT/SWA, Format B) & Exporter."
    )
    ap.add_argument("--tsv", type=str, default=DEFAULT_TSV)
    ap.add_argument("--cache-path", type=str, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--cache-format", choices=("mmap", "npz", "pt"), default="mmap")
    ap.add_argument("--reprocess", action="store_true")
    ap.add_argument("--preprocess-only", action="store_true")
    ap.add_argument("--store-bitboards", action="store_true", help="Also store raw 12x uint64 bitboards in cache (not needed for training)")
    ap.add_argument("--no-bitboards", action="store_true", help="Deprecated no-op (bitboards already omitted by default)")
    ap.add_argument("--val-frac", type=float, default=DEFAULT_VAL_FRAC)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 4)))
    ap.add_argument("--no-preload-gpu", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--amp", action="store_true", help="Enable fp16 AMP autocast on CUDA")

    ap.add_argument("--hidden-size", type=int, default=48)
    ap.add_argument("--buckets", type=int, default=NUM_BUCKETS)
    ap.add_argument("--qa", type=int, default=DEFAULT_QA)
    ap.add_argument("--qb", type=int, default=DEFAULT_QB)
    ap.add_argument("--eval-scale", type=int, default=DEFAULT_EVAL_SCALE)
    ap.add_argument("--ft-max-int", type=int, default=DEFAULT_FT_MAX_INT)
    ap.add_argument("--out-max-int", type=int, default=DEFAULT_FT_MAX_INT)
    ap.add_argument("--psqt", dest="psqt", action="store_true", default=True, help="Enable mirrored PSQT skip (default)")
    ap.add_argument("--no-psqt", dest="psqt", action="store_false", help="Disable mirrored PSQT skip")
    ap.add_argument("--psqt-buckets", type=int, default=PSQT_BUCKETS)
    ap.add_argument("--no-quant-aware", action="store_true")

    ap.add_argument("--epochs", type=int, default=85)
    ap.add_argument("--warmup-epochs", type=float, default=2.0)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eta-min", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--wdl-weight", type=float, default=DEFAULT_WDL_WEIGHT)
    ap.add_argument("--cp-clamp", type=float, default=DEFAULT_CP_CLAMP)
    ap.add_argument("--target-cp-scale", type=float, default=DEFAULT_TARGET_CP_SCALE)
    ap.add_argument("--endgame-weight", type=float, default=DEFAULT_ENDGAME_WEIGHT)
    ap.add_argument("--qat-epochs", type=int, default=DEFAULT_QAT_EPOCHS)
    ap.add_argument("--swa-last", type=int, default=DEFAULT_SWA_LAST)

    ap.add_argument("--log-out", type=str, default="artifacts/train_log_v3.txt")
    ap.add_argument("--ckpt-out", type=str, default="artifacts/sagax_nnue_v3_best.pt")
    ap.add_argument("--out", type=str, default="artifacts/nnue_weights_v3.py")
    ap.add_argument("--parity-positions", type=int, default=1000)

    args, _ = ap.parse_known_args(argv)
    return args


def main() -> None:
    args = parse_args()
    train_and_validate(args)


if __name__ == "__main__":
    main()
