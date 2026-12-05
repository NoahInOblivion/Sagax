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

## Option B — Render.com 24/7 Cloud Fallback (Private GitHub Repo)

Use this only if you want a 24/7 URL when your laptop is shut off:
1. Confirm `NoahInOblivion/Sagax` is **Private** on GitHub and push the latest `main`.
2. In Render, click **New + → Web Service**, connect your private `Sagax` repository, and select **Docker** (`Dockerfile` at repo root).
3. Select the **Free** plan (`$0`) and deploy.
4. **Caveats on Render Free Tier**: sleeps after 15 minutes idle, and ephemeral disk wipes `data/leaderboard.db` on container restarts.
