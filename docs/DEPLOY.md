# Publishing & Collecting Play Data — Sagax Crowd-Test Arena

> **Fair-Play Warning (Dolos Compliance)**
> Keep `NoahInOblivion/Sagax` on GitHub **Private** until after the competition ends on 14 Dec 2026. Never deploy publicly to platforms like Hugging Face Spaces where anyone can browse the repository files and copy `sagax/bot.py`.

---

## Option A — Cloudflare Tunnel (Recommended: $0, Fastest CPU, Best Privacy)

Your bot code never leaves your laptop, your SQLite database (`data/leaderboard.db`) stays on your disk, and Cloudflare provides free HTTPS + DDoS protection.

### One-Command Launch
From `/home/deus/Projects/Sagax`:
```bash
./start_arena.sh
```
This script:
1. Starts `web/app.py` on `http://127.0.0.1:8000` (`--workers 2`).
2. Launches `.bin/cloudflared tunnel --url http://127.0.0.1:8000` (or system `cloudflared`).
3. Prints a public HTTPS URL like `https://random-words.trycloudflare.com` to share in your batchmate group chat.
4. Cleanly stops both on `Ctrl+C` (all leaderboard scores and game PGNs stay saved in `data/leaderboard.db`).

*(If you want a permanent custom URL instead of a temporary `trycloudflare.com` link, create a free Cloudflare account, run `cloudflared tunnel login`, create a named tunnel, and route it to `http://127.0.0.1:8000`.)*

---

## Exporting Collected Human Games for Draft 6 Tuning

Every completed game (both **Ranked** and **Practice**) is saved in `data/leaderboard.db` with its full Chess960 PGN (while the Leaderboard strictly counts **Ranked** games only).

Export all games (or only games where humans scored `>= 0.5`):
```bash
.venv/bin/python tools/export_games.py
.venv/bin/python tools/export_games.py --losses-only --out data/sagax_losses.pgn
```
Then run Stockfish diagnostics on those games to see how humans beat or pressured Sagax:
```bash
.venv/bin/python tools/coach_eval.py data/human_games.pgn --depth 10 --min-loss 80
```

---

## Option B — Render.com 24/7 Cloud Hosting ($0 Free Tier + Permanent Neon Postgres)

Deploy continuously when your laptop is off using [render.yaml](file:///home/deus/Projects/Sagax/render.yaml) and [Dockerfile](file:///home/deus/Projects/Sagax/Dockerfile), backed by a **$0 free PostgreSQL database** so leaderboard scores and PGNs survive Render's 15-minute idle sleep and restarts:

1. **Create a Free Postgres DB on [neon.tech](https://neon.tech)** (takes ~1 minute, `$0` free tier):
   - Sign in → create a project → copy the **Connection string** (`postgresql://...` with `?sslmode=require`).
2. **Deploy on Render**:
   - Confirm `NoahInOblivion/Sagax` is **Private** on GitHub and push `main`.
   - In Render, click **New + → Blueprint** (or open your existing `sagax-arena` service's **Environment** tab):
     - Paste your Neon connection string into **`DATABASE_URL`**.
     - `SAGAX_WORKERS=1`, `SAGAX_ADMIN_TOKEN`, and `SAGAX_SESSION_SECRET` are preconfigured in [render.yaml](file:///home/deus/Projects/Sagax/render.yaml).
3. **Once live (`https://sagax-arena.onrender.com`)**:
   - Render logs will print `db=PostgreSQL (DATABASE_URL)` — all players, leaderboard ranks, and Chess960 PGNs now persist permanently even across container sleeps or redeploys.
   - *(Optional)* Add a free **UptimeRobot** monitor pinging `/health` every 5 min to prevent the 15-min cold-start delay.
   - **Download collected games anytime**:
     ```bash
     curl -H "X-Admin-Token: YOUR_ADMIN_TOKEN" "https://YOUR_APP.onrender.com/api/admin/stats"
     curl -H "X-Admin-Token: YOUR_ADMIN_TOKEN" "https://YOUR_APP.onrender.com/api/admin/pgn" -o data/render_games.pgn
     curl -H "X-Admin-Token: YOUR_ADMIN_TOKEN" "https://YOUR_APP.onrender.com/api/admin/pgn?losses=1" -o data/render_losses.pgn
     ```
