#!/usr/bin/env python3
"""
Parallel Stockfish-guided Compressed NNUE trainer for Sagax (Chess960).

Architecture (Dual-Perspective King-File-Canonicalized SCReLU NNUE + Phase PSQT):
  - 768 features per perspective: (rel_color * 6 + (pt - 1)) * 64 + rel_sq
    where rel_sq flips rank for Black (sq ^ 56) and mirrors file if own king
    is on files e..h (sq ^ 7), so own King always sits on files a..d.
  - Shared Feature Transformer W1: (768, H) + b1: (H,)
  - Dual SCReLU activation: clip(acc_stm, 0, 1)^2 || clip(acc_nstm, 0, 1)^2
  - 4 phase-bucketed output heads W2: (4, 2*H) + b2: (4,)
  - 4 phase-bucketed piece-square residuals PSQT: (384, 4) applied as
    sum(PSQT[own_pt_sq, b]) - sum(PSQT[opp_pt_sq, b])
"""

import argparse
import json
import multiprocessing as mp
import random
import time
from pathlib import Path

import chess
import chess.engine
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SF_PATH = str(ROOT / ".bin" / "stockfish" / "stockfish-linux-x86-64-universal")
DATA_PATH = Path("/tmp/nnue_chess960.npz")
OUT_JSON = Path("/tmp/nnue_weights.json")

PAD_IDX = 768
K_SIG = 400.0


def extract_sparse_stm(board: chess.Board) -> tuple[np.ndarray, np.ndarray, int]:
    """Return (stm_idx[32], nstm_idx[32], phase) with PAD_IDX=768 padding."""
    stm_idx = np.full(32, PAD_IDX, dtype=np.uint16)
    nstm_idx = np.full(32, PAD_IDX, dtype=np.uint16)

    turn = board.turn
    opp = not turn
    wk_sq = board.king(chess.WHITE)
    bk_sq = board.king(chess.BLACK)
    w_xor = 7 if (wk_sq & 7) >= 4 else 0
    b_xor = 56 ^ (7 if (bk_sq & 7) >= 4 else 0)

    stm_xor = w_xor if turn == chess.WHITE else b_xor
    nstm_xor = b_xor if turn == chess.WHITE else w_xor

    occ_stm = board.occupied_co[turn]
    occ_nstm = board.occupied_co[opp]
    phase = 0
    pos = 0

    bbs = (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings)
    for pt, ph_w in ((1, 0), (2, 1), (3, 1), (4, 2), (5, 4), (6, 0)):
        pt_bb = bbs[pt - 1]
        bb = pt_bb & occ_stm
        base_own = (pt - 1) * 64
        base_opp = (6 + pt - 1) * 64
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


def _worker_gen(args_tuple: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    worker_id, num_games, nodes_limit, seed = args_tuple
    rng = random.Random(seed + worker_id * 1009)
    engine = chess.engine.SimpleEngine.popen_uci(SF_PATH)
    engine.configure({"Threads": 1, "Hash": 16})

    stm_list: list[np.ndarray] = []
    nstm_list: list[np.ndarray] = []
    ph_list: list[int] = []
    cp_list: list[int] = []
    out_list: list[float] = []

    try:
        for g in range(num_games):
            pid = (worker_id * 97 + g * 13 + rng.randint(0, 959)) % 960
            board = chess.Board.from_chess960_pos(pid)
            game_recs: list[tuple[np.ndarray, np.ndarray, int, int, bool]] = []

            while not board.is_game_over() and board.ply() < 150:
                ply = board.ply()
                if ply < 6 and rng.random() < 0.70:
                    move = rng.choice(list(board.legal_moves))
                    board.push(move)
                    continue

                if ply >= 6 and rng.random() < 0.03:
                    move = rng.choice(list(board.legal_moves))
                    board.push(move)
                    continue

                info = engine.analyse(board, chess.engine.Limit(nodes=nodes_limit))
                pv = info.get("pv")
                if not pv:
                    break
                move = pv[0]

                if ply >= 6 and not board.is_check() and not board.is_capture(move) and not move.promotion:
                    sc = info["score"].pov(board.turn)
                    if not sc.is_mate():
                        cp = sc.score()
                        if cp is not None and abs(cp) <= 1500:
                            s_idx, ns_idx, ph = extract_sparse_stm(board)
                            game_recs.append((s_idx, ns_idx, ph, int(cp), board.turn))

                board.push(move)

            out = board.outcome()
            w_res = 0.5 if (out is None or out.winner is None) else (1.0 if out.winner == chess.WHITE else 0.0)
            for s_idx, ns_idx, ph, cp_stm, turn in game_recs:
                res_stm = w_res if turn == chess.WHITE else (1.0 - w_res)
                stm_list.append(s_idx)
                nstm_list.append(ns_idx)
                ph_list.append(ph)
                cp_list.append(cp_stm)
                out_list.append(res_stm)
    finally:
        engine.quit()

    return (
        np.vstack(stm_list),
        np.vstack(nstm_list),
        np.array(ph_list, dtype=np.uint8),
        np.array(cp_list, dtype=np.int16),
        np.array(out_list, dtype=np.float16),
    )


def generate_dataset(total_games: int, nodes_limit: int, workers: int, seed: int, out_path: Path) -> None:
    t0 = time.perf_counter()
    per_w = max(1, (total_games + workers - 1) // workers)
    tasks = [(i, per_w, nodes_limit, seed) for i in range(workers)]
    print(f"Generating ~{per_w * workers} Chess960 games across {workers} workers (nodes={nodes_limit})...")

    with mp.Pool(workers) as pool:
        parts = pool.map(_worker_gen, tasks)

    stm_all = np.concatenate([p[0] for p in parts], axis=0)
    nstm_all = np.concatenate([p[1] for p in parts], axis=0)
    ph_all = np.concatenate([p[2] for p in parts], axis=0)
    cp_all = np.concatenate([p[3] for p in parts], axis=0)
    out_all = np.concatenate([p[4] for p in parts], axis=0)

    np.savez_compressed(
        out_path,
        stm_idx=stm_all,
        nstm_idx=nstm_all,
        phases=ph_all,
        cps=cp_all,
        outcomes=out_all,
    )
    dt = time.perf_counter() - t0
    print(f"Saved {len(cp_all)} quiet positions to {out_path} in {dt:.1f}s ({len(cp_all)/dt:.1f} pos/s)")


def train_nnue(
    data_path: Path,
    hidden: int,
    epochs: int,
    batch_size: int,
    lr: float,
    wd: float,
    out_json: Path,
) -> None:
    d = np.load(data_path)
    stm_all = d["stm_idx"].astype(np.int32)
    nstm_all = d["nstm_idx"].astype(np.int32)
    ph_all = d["phases"].astype(np.int32)
    cps = d["cps"].astype(np.float32)
    outcomes = d["outcomes"].astype(np.float32)

    # 4 phase buckets: [0..5]=0, [6..11]=1, [12..17]=2, [18..24]=3
    buckets_all = np.minimum(3, ph_all // 6)

    # Target: blend Stockfish win probability (0.85) with game outcome (0.15)
    sf_prob = 1.0 / (1.0 + np.power(10.0, -cps / K_SIG))
    y_all = 0.85 * sf_prob + 0.15 * outcomes

    # Compute sparse PSQT masks (own pieces only: indices < 384 -> (B, 16) each)
    # Wait: even simpler, PSQT has 768 rows? No, symmetric 384 rows:
    # A piece at idx < 384 in stm_idx is own; in nstm_idx < 384 is opponent own!
    # We precompute fixed (N, 16) own-piece indices for stm and nstm padded with 384!
    N = len(y_all)
    own_stm = np.full((N, 16), 384, dtype=np.int32)
    own_nstm = np.full((N, 16), 384, dtype=np.int32)
    # Vectorized mask extraction
    for i in range(N):
        s_row = stm_all[i]
        m_s = s_row[s_row < 384]
        k1 = min(16, len(m_s))
        own_stm[i, :k1] = m_s[:k1]
        ns_row = nstm_all[i]
        m_ns = ns_row[ns_row < 384]
        k2 = min(16, len(m_ns))
        own_nstm[i, :k2] = m_ns[:k2]

    rng = np.random.default_rng(42)
    perm = rng.permutation(N)
    split = int(0.9 * N)
    tr_i, va_i = perm[:split], perm[split:]

    print(f"Dataset: N={N} (Train={len(tr_i)}, Val={len(va_i)}) | H={hidden}, buckets=4")

    # Parameters (float32):
    # W1: (769, H) with row 768 pinned to 0
    # b1: (H,)
    # PSQT: (385, 4) with row 384 pinned to 0, initialized near piece values / 400
    # W2: (4, 2*H)
    # b2: (4,)
    W1 = (rng.standard_normal((769, hidden)).astype(np.float32) * (0.15 / np.sqrt(hidden)))
    W1[PAD_IDX] = 0.0
    b1 = np.zeros(hidden, dtype=np.float32)

    PSQT = np.zeros((385, 4), dtype=np.float32)
    init_mat = [0.22, 0.90, 0.96, 1.40, 2.75, 0.0]
    for pt in range(6):
        PSQT[pt * 64:(pt + 1) * 64, :] = init_mat[pt]
    PSQT[384] = 0.0

    W2 = (rng.standard_normal((4, 2 * hidden)).astype(np.float32) * (0.25 / np.sqrt(2 * hidden)))
    b2 = np.full(4, 0.06, dtype=np.float32)

    params = [W1, b1, PSQT, W2, b2]
    m_s = [np.zeros_like(p) for p in params]
    v_s = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    ln10_K = np.float32(np.log(10.0) / K_SIG)
    scale_cp = np.float32(K_SIG)  # network output in units of ~400cp -> logit = out * ln10

    ln10 = np.float32(np.log(10.0))

    def eval_val() -> tuple[float, float]:
        mse_sum = 0.0
        cp_err_sum = 0.0
        cnt = 0
        for s0 in range(0, len(va_i), 8192):
            idx = va_i[s0:s0 + 8192]
            si = stm_all[idx]
            ni = nstm_all[idx]
            os_i = own_stm[idx]
            on_i = own_nstm[idx]
            bk = buckets_all[idx]
            yt = y_all[idx]
            cpt = cps[idx]

            hs = W1[si].sum(axis=1) + b1
            hn = W1[ni].sum(axis=1) + b1
            as_ = np.clip(hs, 0.0, 1.0)
            an_ = np.clip(hn, 0.0, 1.0)
            act = np.concatenate([as_ * as_, an_ * an_], axis=1)

            ps = PSQT[os_i, bk[:, None]].sum(axis=1) - PSQT[on_i, bk[:, None]].sum(axis=1)
            out = ps + np.einsum("bh,bh->b", act, W2[bk]) + b2[bk]
            logits = np.clip(out * ln10, -18.0, 18.0)
            prob = 1.0 / (1.0 + np.exp(-logits))
            mse_sum += float(np.sum((prob - yt) ** 2))
            cp_pred = out * scale_cp
            cp_err_sum += float(np.sum((cp_pred - cpt) ** 2))
            cnt += len(idx)
        return mse_sum / cnt, float(np.sqrt(cp_err_sum / cnt))

    init_mse, init_rmse = eval_val()
    print(f"Initial Val MSE={init_mse:.6f} | cp RMSE={init_rmse:.1f}")

    step = 0
    total_steps = epochs * ((len(tr_i) + batch_size - 1) // batch_size)
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        tr_perm = tr_i[rng.permutation(len(tr_i))]
        for s0 in range(0, len(tr_perm), batch_size):
            idx = tr_perm[s0:s0 + batch_size]
            bs = np.float32(len(idx))
            step += 1

            si = stm_all[idx]
            ni = nstm_all[idx]
            os_i = own_stm[idx]
            on_i = own_nstm[idx]
            bk = buckets_all[idx]
            yt = y_all[idx]

            # Forward
            hs = W1[si].sum(axis=1) + b1
            hn = W1[ni].sum(axis=1) + b1
            cs = np.clip(hs, 0.0, 1.0)
            cn = np.clip(hn, 0.0, 1.0)
            act = np.concatenate([cs * cs, cn * cn], axis=1)
            ps = PSQT[os_i, bk[:, None]].sum(axis=1) - PSQT[on_i, bk[:, None]].sum(axis=1)
            out = ps + np.einsum("bh,bh->b", act, W2[bk]) + b2[bk]

            logits = np.clip(out * ln10, -18.0, 18.0)
            prob = 1.0 / (1.0 + np.exp(-logits))

            # BCE gradient dL/dout = (prob - yt) * ln10 / bs
            # Wait: MSE on win probability d(prob-yt)^2/d(out) = 2*(prob-yt)*prob*(1-prob)*ln10,
            # whereas BCE dL/d(out) = (prob - yt) * ln10 (much cleaner gradient, converges faster!).
            dout = (prob - yt) * ln10 / bs

            # Backprop output
            g_b2 = np.zeros_like(b2)
            np.add.at(g_b2, bk, dout)
            g_W2 = np.zeros_like(W2)
            np.add.at(g_W2, bk, act * dout[:, None])

            g_PSQT = np.zeros_like(PSQT)
            np.add.at(g_PSQT, (os_i, bk[:, None]), dout[:, None])
            np.add.at(g_PSQT, (on_i, bk[:, None]), -dout[:, None])
            g_PSQT[384] = 0.0

            dact = W2[bk] * dout[:, None]
            dcs = dact[:, :hidden] * (2.0 * cs) * ((hs > 0.0) & (hs < 1.0))
            dcn = dact[:, hidden:] * (2.0 * cn) * ((hn > 0.0) & (hn < 1.0))

            g_b1 = dcs.sum(axis=0) + dcn.sum(axis=0)
            g_W1 = np.zeros_like(W1)
            np.add.at(g_W1, si, dcs[:, None, :])
            np.add.at(g_W1, ni, dcn[:, None, :])
            g_W1[PAD_IDX] = 0.0

            if wd > 0.0:
                g_W1[:768] += wd * W1[:768]
                g_W2 += wd * W2

            grads = [g_W1, g_b1, g_PSQT, g_W2, g_b2]
            cur_lr = np.float32(lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * step / total_steps))))
            bc1 = np.float32(1.0 - beta1 ** step)
            bc2 = np.float32(1.0 - beta2 ** step)

            for pi in range(5):
                m_s[pi] = beta1 * m_s[pi] + (1.0 - beta1) * grads[pi]
                v_s[pi] = beta2 * v_s[pi] + (1.0 - beta2) * (grads[pi] * grads[pi])
                mh = m_s[pi] / bc1
                vh = v_s[pi] / bc2
                params[pi] -= cur_lr * mh / (np.sqrt(vh) + eps)

            # Clamp W1 so int8 quantization with QA=64 doesn't clip heavily
            np.clip(W1, -1.98, 1.98, out=W1)
            W1[PAD_IDX] = 0.0
            PSQT[384] = 0.0

        val_mse, val_rmse = eval_val()
        dt = time.perf_counter() - t0
        print(f"  Epoch {ep:2d}/{epochs} ({dt:.1f}s) | Val MSE={val_mse:.6f} | cp RMSE={val_rmse:.1f}")

    # Quantize:
    # QA = 64 -> W1_q = round(W1[:768] * 64) in [-127, 127] (int8), b1_q = round(b1 * 64) (int16)
    # In inference: a = clip(acc, 0, 64) -> a^2 <= 4096 (12 bits)
    # Score_cp = out * 400.0 = ps * 400 + sum((a/64)^2 * W2) * 400 + b2 * 400
    # Pick QB = 64 -> W2_q = round(W2 * 400 * 64 / 4096 * 16) = round(W2 * 100) ? Let's be exact!
    # Let QA = 64. Let output before >> SHIFT be in units of (1/16) cp (or exact cp * 16, >> 4 at end? No, let's compute SHIFT cleanly):
    # We want (a_q * a_q) * W2_q >> 12 == round( (a_q/64)^2 * W2 * 400 )
    # Since (a_q/64)^2 = (a_q^2) / 4096, and 4096 = 2^12:
    # If W2_q = round(W2 * 400) (int16!), then sum(a_q^2 * W2_q) >> 12 == exact centipawns!!
    # Wait: even higher precision if W2_q = round(W2 * 400 * 8) and >> 15! Check range:
    # max |W2| ~ 2.0 -> 2.0 * 3200 = 6400 (fits easily in int16 [-32768, 32767]!)
    # Max single term: 4096 * 6400 = 2.6e7 (Python arbitrary int handles effortlessly, 64 terms sum < 1e9!).
    # Wait: let's match exact: ps_q = round(PSQT[:384] * 400 * 8) (units of 1/8 cp), b2_q = round(b2 * 400 * 8),
    # acc sum = (sum(a_q^2 * W2_q) >> 12) + ps_q + b2_q -> then >> 3 for exact centipawns!
    QA = 64
    W1_q = np.clip(np.round(W1[:768] * QA), -127, 127).astype(np.int8)
    b1_q = np.round(b1 * QA).astype(np.int16)
    W2_q = np.clip(np.round(W2 * 1600.0), -32000, 32000).astype(np.int16)
    b2_q = np.clip(np.round(b2 * 1600.0), -32000, 32000).astype(np.int16)
    PSQT_q = np.clip(np.round(PSQT[:384] * 1600.0), -32000, 32000).astype(np.int16)

    # Check quantization parity on validation subset
    q_preds = []
    f_preds = []
    for k in va_i[:2000]:
        si = stm_all[k]
        ni = nstm_all[k]
        bk = int(buckets_all[k])
        acc_s = b1_q.astype(np.int32).copy()
        acc_n = b1_q.astype(np.int32).copy()
        for idx_v in si:
            if idx_v < 768:
                acc_s += W1_q[idx_v]
        for idx_v in ni:
            if idx_v < 768:
                acc_n += W1_q[idx_v]
        as_q = np.clip(acc_s, 0, QA)
        an_q = np.clip(acc_n, 0, QA)
        act_q = np.concatenate([as_q * as_q, an_q * an_q])
        s_dot = int(np.dot(act_q, W2_q[bk].astype(np.int64))) >> 12
        ps_sum = sum(int(PSQT_q[v, bk]) for v in own_stm[k] if v < 384) - sum(int(PSQT_q[v, bk]) for v in own_nstm[k] if v < 384)
        q_cp = (s_dot + ps_sum + int(b2_q[bk])) >> 2
        q_preds.append(q_cp)

        # Float reference
        hs = W1[si].sum(axis=0) + b1
        hn = W1[ni].sum(axis=0) + b1
        act_f = np.concatenate([np.clip(hs, 0, 1)**2, np.clip(hn, 0, 1)**2])
        ps_f = PSQT[own_stm[k], bk].sum() - PSQT[own_nstm[k], bk].sum()
        f_cp = (ps_f + float(np.dot(act_f, W2[bk])) + float(b2[bk])) * 400.0
        f_preds.append(f_cp)

    q_arr = np.array(q_preds, dtype=np.float32)
    f_arr = np.array(f_preds, dtype=np.float32)
    print(f"Quantization parity on 2000 val positions: MAE={np.mean(np.abs(q_arr - f_arr)):.2f} cp, max={np.max(np.abs(q_arr - f_arr)):.2f} cp")

    out_data = {
        "hidden": hidden,
        "qa": QA,
        "W1_q": W1_q.tolist(),
        "b1_q": b1_q.tolist(),
        "W2_q": W2_q.tolist(),
        "b2_q": b2_q.tolist(),
        "PSQT_q": PSQT_q.tolist(),
    }
    out_json.write_text(json.dumps(out_data), encoding="utf-8")
    print(f"Saved quantized NNUE weights to {out_json}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-games", type=int, default=0, help="Generate Chess960 dataset if > 0")
    ap.add_argument("--nodes", type=int, default=3500, help="Stockfish nodes per position")
    ap.add_argument("--workers", type=int, default=6, help="Parallel Stockfish workers")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--data", type=str, default=str(DATA_PATH))
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--hidden", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=0.015)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--out", type=str, default=str(OUT_JSON))
    args = ap.parse_args()

    data_path = Path(args.data)
    if args.gen_games > 0:
        generate_dataset(args.gen_games, args.nodes, args.workers, args.seed, data_path)
    if args.train:
        train_nnue(data_path, args.hidden, args.epochs, args.batch, args.lr, args.wd, Path(args.out))


if __name__ == "__main__":
    main()
