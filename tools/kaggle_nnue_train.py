#!/usr/bin/env python3
"""
Kaggle GPU PyTorch NNUE Trainer for Sagax (Dual-Perspective King-Canonical SCReLU).

Designed to run cleanly in a Kaggle Notebook (T4 / P100 GPU):
  1. Loads our Stockfish-labeled Chess960 dataset (`nnue_chess960.npz`, 155k pos).
  2. Optionally mixes in standard rapid/blitz FEN+eval CSV datasets (e.g., Kaggle
     Stockfish evaluation CSVs) converted in parallel on CPU.
  3. Trains with GPU EmbeddingBag + BCEWithLogitsLoss (exact win-prob target).
  4. Exports quantized `int8`/`int16` weights (`QA = 128`, exact `>> 14` shift)
     to `/kaggle/working/nnue_weights.json` ready for `sagax/bot.py`.
"""

import argparse
import csv
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_IDX = 768
PSQT_PAD = 384
K_SIG = 400.0
QA = 128  # Power-of-two QA=128 -> a_q^2 / 16384 uses exact >> 14 shift


def fen_to_sparse(fen: str) -> tuple[np.ndarray, np.ndarray, int]:
    """Convert FEN string into (stm_idx[32], nstm_idx[32], phase)."""
    board = chess.Board(fen)
    stm_idx = np.full(32, PAD_IDX, dtype=np.uint16)
    nstm_idx = np.full(32, PAD_IDX, dtype=np.uint16)

    turn = board.turn
    opp = not turn
    wk_sq = board.king(chess.WHITE)
    bk_sq = board.king(chess.BLACK)
    if wk_sq is None or bk_sq is None:
        return stm_idx, nstm_idx, 0

    w_xor = 7 if (wk_sq & 7) >= 4 else 0
    b_xor = 56 ^ (7 if (bk_sq & 7) >= 4 else 0)
    stm_xor = w_xor if turn == chess.WHITE else b_xor
    nstm_xor = b_xor if turn == chess.WHITE else w_xor

    occ_stm = board.occupied_co[turn]
    occ_nstm = board.occupied_co[opp]
    bbs = (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings)
    phase = 0
    pos = 0

    for pt, ph_w in ((1, 0), (2, 1), (3, 1), (4, 2), (5, 4), (6, 0)):
        pt_bb = bbs[pt - 1]
        base_own = (pt - 1) * 64
        base_opp = (6 + pt - 1) * 64

        bb = pt_bb & occ_stm
        while bb:
            lsb = bb & -bb
            sq = lsb.bit_length() - 1
            bb ^= lsb
            stm_idx[pos] = base_own + (sq ^ stm_xor)
            nstm_idx[pos] = base_opp + (sq ^ nstm_xor)
            pos += 1
            phase += ph_w

        bb = pt_bb & occ_nstm
        while bb:
            lsb = bb & -bb
            sq = lsb.bit_length() - 1
            bb ^= lsb
            stm_idx[pos] = base_opp + (sq ^ stm_xor)
            nstm_idx[pos] = base_own + (sq ^ nstm_xor)
            pos += 1
            phase += ph_w

    return stm_idx, nstm_idx, min(24, phase)


def _parse_eval_str(raw: str, turn_white: bool) -> int | None:
    """Parse centipawn or mate strings like '+34', '#+3', '#-2' -> STM centipawns."""
    s = raw.strip()
    if not s:
        return None
    try:
        if s.startswith("#") or s.startswith("M") or s.startswith("+M") or s.startswith("-M"):
            neg = "-" in s
            cp_w = -1500 if neg else 1500
        else:
            cp_w = int(round(float(s)))
    except ValueError:
        return None
    cp_w = max(-1500, min(1500, cp_w))
    return cp_w if turn_white else -cp_w


def _csv_worker(rows: list[tuple[str, str]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    stm_l, nstm_l, ph_l, cp_l = [], [], [], []
    for fen, ev_str in rows:
        parts = fen.split()
        if len(parts) < 2:
            continue
        turn_w = parts[1] == "w"
        cp_stm = _parse_eval_str(ev_str, turn_w)
        if cp_stm is None:
            continue
        si, ni, ph = fen_to_sparse(fen)
        stm_l.append(si)
        nstm_l.append(ni)
        ph_l.append(ph)
        cp_l.append(cp_stm)
    if not stm_l:
        return (
            np.zeros((0, 32), dtype=np.uint16),
            np.zeros((0, 32), dtype=np.uint16),
            np.zeros((0,), dtype=np.uint8),
            np.zeros((0,), dtype=np.int16),
        )
    return (
        np.vstack(stm_l),
        np.vstack(nstm_l),
        np.array(ph_l, dtype=np.uint8),
        np.array(cp_l, dtype=np.int16),
    )


def load_extra_csv(csv_path: Path, max_rows: int, workers: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load standard FEN+Evaluation CSV (auto-detects header names) in parallel."""
    pairs: list[tuple[str, str]] = []
    with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            raise ValueError(f"Empty CSV: {csv_path}")
        cols = [c.strip().lower() for c in header]
        fen_col = next((i for i, c in enumerate(cols) if "fen" in c), 0)
        ev_col = next((i for i, c in enumerate(cols) if c in ("evaluation", "eval", "cp", "score")), 1)
        for row in reader:
            if len(row) <= max(fen_col, ev_col):
                continue
            pairs.append((row[fen_col], row[ev_col]))
            if len(pairs) >= max_rows:
                break

    chunk = max(1, (len(pairs) + workers - 1) // workers)
    chunks = [pairs[i:i + chunk] for i in range(0, len(pairs), chunk)]
    with mp.Pool(workers) as pool:
        res = pool.map(_csv_worker, chunks)

    stm = np.concatenate([r[0] for r in res], axis=0)
    nstm = np.concatenate([r[1] for r in res], axis=0)
    ph = np.concatenate([r[2] for r in res], axis=0)
    cp = np.concatenate([r[3] for r in res], axis=0)
    # Pure engine probability target when game outcome isn't present
    out = (1.0 / (1.0 + np.power(10.0, -cp.astype(np.float32) / K_SIG))).astype(np.float32)
    return stm, nstm, ph, cp, out


class SagaxNNUE(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.hidden = hidden
        self.w1 = nn.EmbeddingBag(769, hidden, mode="sum", padding_idx=PAD_IDX)
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.psqt = nn.EmbeddingBag(385, 4, mode="sum", padding_idx=PSQT_PAD)
        self.w2 = nn.Embedding(4, 2 * hidden)
        self.b2 = nn.Parameter(torch.full((4,), 0.06))

        nn.init.normal_(self.w1.weight, std=0.12 / math.sqrt(hidden))
        nn.init.normal_(self.w2.weight, std=0.25 / math.sqrt(2 * hidden))
        with torch.no_grad():
            self.w1.weight[PAD_IDX].zero_()
            init_mat = [0.22, 0.90, 0.96, 1.40, 2.75, 0.0]
            for pt in range(6):
                self.psqt.weight[pt * 64:(pt + 1) * 64].fill_(init_mat[pt])
            self.psqt.weight[PSQT_PAD].zero_()

    def forward(self, stm_idx, nstm_idx, own_stm, own_nstm, buckets):
        hs = self.w1(stm_idx) + self.b1
        hn = self.w1(nstm_idx) + self.b1
        cs = torch.clamp(hs, 0.0, 1.0)
        cn = torch.clamp(hn, 0.0, 1.0)
        act = torch.cat([cs * cs, cn * cn], dim=1)
        ps_all = self.psqt(own_stm) - self.psqt(own_nstm)
        ps = ps_all.gather(1, buckets.unsqueeze(1)).squeeze(1)
        w2_b = self.w2(buckets)
        out = ps + (act * w2_b).sum(dim=1) + self.b2[buckets]
        return out


def build_own_arrays(stm: np.ndarray, nstm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract indices < 384 cleanly into (N, 16) arrays padded with PSQT_PAD=384."""
    own_s = np.sort(np.where(stm < 384, stm, PSQT_PAD), axis=1)[:, :16].astype(np.int32)
    own_n = np.sort(np.where(nstm < 384, nstm, PSQT_PAD), axis=1)[:, :16].astype(np.int32)
    return own_s, own_n


def train_kaggle(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    parts_stm, parts_nstm, parts_ph, parts_cp, parts_y = [], [], [], [], []

    if args.c960_npz:
        d = np.load(args.c960_npz)
        s, n, ph, cp, out = d["stm_idx"], d["nstm_idx"], d["phases"], d["cps"], d["outcomes"].astype(np.float32)
        sf_p = 1.0 / (1.0 + np.power(10.0, -cp.astype(np.float32) / K_SIG))
        y = 0.85 * sf_p + 0.15 * out
        for _ in range(args.c960_repeat):
            parts_stm.append(s)
            parts_nstm.append(n)
            parts_ph.append(ph)
            parts_cp.append(cp)
            parts_y.append(y)
        print(f"Loaded Chess960 NPZ: {len(cp)} pos (x{args.c960_repeat} weight)")

    if args.extra_csv:
        es, en, eph, ecp, ey = load_extra_csv(Path(args.extra_csv), args.max_extra, args.workers)
        parts_stm.append(es)
        parts_nstm.append(en)
        parts_ph.append(eph)
        parts_cp.append(ecp)
        parts_y.append(ey)
        print(f"Loaded extra CSV: {len(ecp)} pos")

    stm_all = np.concatenate(parts_stm, axis=0).astype(np.int64)
    nstm_all = np.concatenate(parts_nstm, axis=0).astype(np.int64)
    ph_all = np.concatenate(parts_ph, axis=0).astype(np.int64)
    cps = np.concatenate(parts_cp, axis=0).astype(np.float32)
    y_all = np.concatenate(parts_y, axis=0).astype(np.float32)

    buckets_all = np.minimum(3, ph_all // 6)
    own_s_all, own_n_all = build_own_arrays(stm_all, nstm_all)

    N = len(y_all)
    rng = np.random.default_rng(42)
    perm = rng.permutation(N)
    split = int(0.92 * N)
    tr_i, va_i = perm[:split], perm[split:]

    # Move whole tensors to GPU once if VRAM permits (2M pos ~ 0.6 GB, fits T4 16GB easily)
    t_stm = torch.from_numpy(stm_all).to(device)
    t_nstm = torch.from_numpy(nstm_all).to(device)
    t_os = torch.from_numpy(own_s_all.astype(np.int64)).to(device)
    t_on = torch.from_numpy(own_n_all.astype(np.int64)).to(device)
    t_bk = torch.from_numpy(buckets_all).to(device)
    t_y = torch.from_numpy(y_all).to(device)
    t_cp = torch.from_numpy(cps).to(device)

    tr_t = torch.from_numpy(tr_i).to(device)
    va_t = torch.from_numpy(va_i).to(device)

    model = SagaxNNUE(args.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total_steps = args.epochs * ((len(tr_i) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr * 0.05)

    ln10 = math.log(10.0)
    w1_limit = 127.0 / float(QA)
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        order = tr_t[torch.randperm(len(tr_t), device=device)]
        for s0 in range(0, len(order), args.batch):
            idx = order[s0:s0 + args.batch]
            opt.zero_grad(set_to_none=True)
            out = model(t_stm[idx], t_nstm[idx], t_os[idx], t_on[idx], t_bk[idx])
            loss = F.binary_cross_entropy_with_logits(out * ln10, t_y[idx])
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                model.w1.weight[:768].clamp_(-w1_limit, w1_limit)
                model.w1.weight[PAD_IDX].zero_()
                model.psqt.weight[PSQT_PAD].zero_()

        model.eval()
        with torch.no_grad():
            mse_s = 0.0
            rmse_s = 0.0
            for s0 in range(0, len(va_t), 16384):
                idx = va_t[s0:s0 + 16384]
                out = model(t_stm[idx], t_nstm[idx], t_os[idx], t_on[idx], t_bk[idx])
                prob = torch.sigmoid(out * ln10)
                mse_s += float(((prob - t_y[idx]) ** 2).sum())
                rmse_s += float(((out * K_SIG - t_cp[idx]) ** 2).sum())
            val_mse = mse_s / len(va_t)
            val_rmse = math.sqrt(rmse_s / len(va_t))
        print(f"Epoch {ep:2d}/{args.epochs} ({time.perf_counter()-t0:.1f}s) | Val MSE={val_mse:.6f} | cp RMSE={val_rmse:.1f}")

    # Quantize & check integer parity
    with torch.no_grad():
        W1 = model.w1.weight[:768].cpu().numpy()
        b1 = model.b1.cpu().numpy()
        W2 = model.w2.weight.cpu().numpy()
        b2 = model.b2.cpu().numpy()
        PSQT = model.psqt.weight[:384].cpu().numpy()

    # Scale: output * 1600 -> 1/4 cp units -> >> 2 at end
    W1_q = np.clip(np.round(W1 * QA), -127, 127).astype(np.int8)
    b1_q = np.round(b1 * QA).astype(np.int16)
    W2_q = np.clip(np.round(W2 * 1600.0), -32000, 32000).astype(np.int16)
    b2_q = np.clip(np.round(b2 * 1600.0), -32000, 32000).astype(np.int16)
    PSQT_q = np.clip(np.round(PSQT * 1600.0), -32000, 32000).astype(np.int16)

    # Parity check vs float model on 2000 validation samples (using >> 14 since QA=128)
    q_preds, f_preds = [], []
    with torch.no_grad():
        va_sub = va_i[:2000]
        idx_t = torch.from_numpy(va_sub).to(device)
        f_out = (model(t_stm[idx_t], t_nstm[idx_t], t_os[idx_t], t_on[idx_t], t_bk[idx_t]) * K_SIG).cpu().numpy()
    for j, k in enumerate(va_sub):
        bk = int(buckets_all[k])
        acc_s = b1_q.astype(np.int32).copy()
        acc_n = b1_q.astype(np.int32).copy()
        for iv in stm_all[k]:
            if iv < 768:
                acc_s += W1_q[iv]
        for iv in nstm_all[k]:
            if iv < 768:
                acc_n += W1_q[iv]
        as_q = np.clip(acc_s, 0, QA)
        an_q = np.clip(acc_n, 0, QA)
        act_q = np.concatenate([as_q * as_q, an_q * an_q])
        s_dot = int(np.dot(act_q, W2_q[bk].astype(np.int64))) >> 14
        ps_sum = sum(int(PSQT_q[v, bk]) for v in own_s_all[k] if v < 384) - sum(int(PSQT_q[v, bk]) for v in own_n_all[k] if v < 384)
        q_preds.append((s_dot + ps_sum + int(b2_q[bk])) >> 2)
        f_preds.append(float(f_out[j]))

    mae = float(np.mean(np.abs(np.array(q_preds) - np.array(f_preds))))
    print(f"Quantization parity (QA={QA}, shift=14): MAE={mae:.2f} cp")

    out_path = Path(args.out)
    out_path.write_text(json.dumps({
        "hidden": args.hidden,
        "qa": QA,
        "W1_q": W1_q.tolist(),
        "b1_q": b1_q.tolist(),
        "W2_q": W2_q.tolist(),
        "b2_q": b2_q.tolist(),
        "PSQT_q": PSQT_q.tolist(),
    }), encoding="utf-8")
    print(f"Exported quantized NNUE weights to {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c960-npz", type=str, default="")
    ap.add_argument("--c960-repeat", type=int, default=3, help="Oversample Chess960 slice relative to CSV")
    ap.add_argument("--extra-csv", type=str, default="")
    ap.add_argument("--max-extra", type=int, default=1_500_000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=0.012)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--out", type=str, default="/kaggle/working/nnue_weights.json")
    args = ap.parse_args()
    train_kaggle(args)


if __name__ == "__main__":
    main()
