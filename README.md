# Sagax — Chessbot League 2026

**Team `sagax`** entry for the **Chessbot League 2026** (Quant Club, IIT Bombay) — an original, single-file Python 3.11 Chess960 engine built strictly on `python-chess` move generation and game-rule APIs.

---

## Project Structure

```text
Sagax/
├── sagax/
│   ├── bot.py             # Official single-file submission (<= 100 KB)
│   └── README.md          # Competition submission README
├── web/                   # Multi-user Crowd-Test Arena (SQLite leaderboard + SVG board)
│   ├── app.py             # Multi-session server, ranked scoring & passcode auth
│   ├── db.py              # WAL SQLite leaderboard store
│   ├── engine_pool.py     # Bounded BotProcess worker pool
│   └── static/            # Tournament-dark frontend (HTML/CSS/JS + SVG pieces)
├── tools/
│   ├── play_ui.py         # Single-player local UI (supports level1/level2/Stockfish)
│   ├── gauntlet.py        # Paired Chess960 A/B & Stockfish benchmark runner
│   ├── coach_eval.py      # Offline Stockfish blunder & phase-loss diagnostics
│   └── texel_tune.py      # Offline Stockfish-guided Texel evaluation tuner
├── starter-kit/           # Official arena referee, validate.py, make_submission.py, house bots
├── docs/DEPLOY.md         # Cloudflare Tunnel & Render publishing guide
└── requirements.txt       # Arena runtime dependencies (chess==1.11.2, numpy==2.4.4)
```

---

## Quick Start

### 1. Environment Setup (Python 3.11)
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(Optional, for Stockfish sparring/tuning only)*: install `stockfish` via your package manager or place the binary in `.bin/stockfish/` and set `STOCKFISH_PATH`.

### 2. Crowd-Test Arena (Multi-User + Leaderboard)
```bash
python web/app.py --host 127.0.0.1 --port 8000 --workers 2
# Open http://127.0.0.1:8000 (see docs/DEPLOY.md to publish via Cloudflare Tunnel)
```

### 3. Single-Player Local UI (`tools/play_ui.py`)
```bash
python tools/play_ui.py
# Open http://127.0.0.1:8765
```

Or in the terminal via the starter kit:
```bash
cd starter-kit
python play_local.py --me ../sagax --vs human
```

### 4. Run Benchmarks (`gauntlet.py`)
```bash
python tools/gauntlet.py --bot-a sagax --bot-b level2 --pairs 5 --time 0.25
python tools/gauntlet.py --bot-a sagax --bot-b stockfish1500 --pairs 5 --time 0.25
```

### 5. Validate & Build Submission (`sagax.zip`)
```bash
cd starter-kit
python make_submission.py ../sagax
mv submission.zip ../sagax.zip
```

---

## Engine Highlights (`sagax/bot.py`)

- **Search**: Iterative Deepening, Aspiration Windows, PVS / NegaScout, TT-first lazy move execution, 262,144-slot persistent Transposition Table (mate-distance normalized), 65,536-slot static evaluation cache, Lazy SEE + MVV-LVA, 2 Killers, Countermove, Gravity-damped History (+ Malus), Check & Pawn-to-7th Extensions, IIR, `improving`-aware RFP, Null Move Pruning (non-pawn zugzwang guard), Razoring, Futility, LMP, LMR, and Quiescence Search with `to_mask`-filtered 1st-ply safe quiet checks.
- **Chess960 Evaluation**: Symmetrized MG/EG Material+PST tables calibrated via offline Texel tuning on 23,702 Stockfish-labeled Chess960 positions, bitboard pawn structure, Tarrasch rook-behind-passer, unblocked 7th-rank passers, opposite-colored bishop draw scaling, enemy-pawn-safe mobility, pawn & minor-on-major threats, knight outposts, dynamic king safety (shield, open/adjacent files, pawn storm, Queen/Rook king tropism, quadratic king-zone attacker danger), and endgame mop-up.
- **Rule-Agnostic Safety**: Uses `python-chess` (`legal_moves`, `push`, `pop`, `outcome`, `is_repetition`, `is_fifty_moves`) for all rules, with automatic generic fallback for non-standard `chess.Board` variants.
