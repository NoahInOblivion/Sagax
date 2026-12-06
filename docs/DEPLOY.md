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

## Option B — Render.com 24/7 Cloud Hosting (Private GitHub Repo)

Deploy continuously when your laptop is off using [render.yaml](file:///home/deus/Projects/Sagax/render.yaml) and [Dockerfile](file:///home/deus/Projects/Sagax/Dockerfile):

1. Confirm `NoahInOblivion/Sagax` is **Private** on GitHub and push the latest `main`.
2. Sign in to **Render.com** with GitHub:
   - **Recommended (1-click Blueprint)**: Click **New + → Blueprint**, select your private `Sagax` repository (`render.yaml` is detected automatically with Docker, `plan: free`, `SAGAX_WORKERS=1`, and auto-generated `SAGAX_ADMIN_TOKEN`).
   - **Or Manual Web Service**: Click **New + → Web Service**, choose **Docker**, pick the **Free** plan, and set env vars `SAGAX_WORKERS=1` and `SAGAX_ADMIN_TOKEN=<your-secret>`.
3. Once live (Render gives you a permanent `https://sagax-arena.onrender.com` URL):
   - **Download collected games anytime** (copy `SAGAX_ADMIN_TOKEN` from Render's **Environment** tab):
     ```bash
     curl -H "X-Admin-Token: YOUR_TOKEN" "https://YOUR_APP.onrender.com/api/admin/stats"
     curl -H "X-Admin-Token: YOUR_TOKEN" "https://YOUR_APP.onrender.com/api/admin/pgn" -o data/render_games.pgn
     curl -H "X-Admin-Token: YOUR_TOKEN" "https://YOUR_APP.onrender.com/api/admin/pgn?losses=1" -o data/render_losses.pgn
     ```
   - **Caveats on Render Free Plan (`$0`)**:
     - Spins down after 15 minutes of inactivity (~30–60s cold wake on the first visit).
     - Ephemeral disk wipes SQLite (`data/leaderboard.db`) when the container restarts/redeploys, so `curl` your PGNs periodically (or upgrade to Starter `$7/mo` and mount a Persistent Disk at `/app/data` with `SAGAX_DB_PATH=/app/data/leaderboard.db`).
     - Shared `0.1` CPU searches slightly shallower at `0.25s/move` than your laptop.
