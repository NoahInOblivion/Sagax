import React, { useCallback, useEffect, useRef, useState } from "react";
import { authPlayer, getLeaderboard, playMove, resignGame, startNewGame, undoMove } from "./api";
import { ChessBoard } from "./components/ChessBoard";
import { LeaderboardPanel } from "./components/LeaderboardPanel";
import { PieceIcon } from "./components/Pieces";
import type { AuthSession, GameState, LeaderboardData, LegalMove, PieceCode } from "./types";

const STORAGE_KEY = "sagax_arena_auth_v1";
const MIN_BOT_DELAY_MS = 480;

function applyOptimisticMove(prev: GameState, mv: LegalMove): GameState {
  const pieces: Record<string, PieceCode> = { ...prev.pieces };
  const moving = pieces[mv.from];
  if (moving) {
    if (mv.is_castling) {
      const rank = mv.from[1];
      const kingside = mv.to[0] > mv.from[0];
      const kingDest = `${kingside ? "g" : "c"}${rank}`;
      const rookDest = `${kingside ? "f" : "d"}${rank}`;
      const rookCode = `${moving[0]}R` as PieceCode;
      delete pieces[mv.from];
      delete pieces[mv.to];
      pieces[kingDest] = moving;
      pieces[rookDest] = rookCode;
    } else {
      if (moving[1] === "P" && mv.from[0] !== mv.to[0] && !pieces[mv.to]) {
        delete pieces[`${mv.to[0]}${mv.from[1]}`];
      }
      delete pieces[mv.from];
      pieces[mv.to] = mv.promo ? (`${moving[0]}${mv.promo.toUpperCase()}` as PieceCode) : moving;
    }
  }
  return {
    ...prev,
    pieces,
    turn: prev.turn === "white" ? "black" : "white",
    last_move: [mv.from, mv.to],
    check_square: null,
    legal_moves: [],
    history: [...prev.history, mv.san],
  };
}

function loadStoredAuth(): AuthSession | null {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_KEY) || "null") as AuthSession | null;
  } catch {
    return null;
  }
}

export const App: React.FC = () => {
  const [auth, setAuth] = useState<AuthSession | null>(() => loadStoredAuth());
  const [handleInput, setHandleInput] = useState("");
  const [passInput, setPassInput] = useState("");
  const [errorMsg, setErrorMsg] = useState("");

  const [modeOpt, setModeOpt] = useState<"960" | "518" | "custom">("960");
  const [customPid, setCustomPid] = useState("518");
  const [colorOpt, setColorOpt] = useState<"random" | "white" | "black">("random");
  const [timeOpt, setTimeOpt] = useState<number>(0.25);
  const [rankedOpt, setRankedOpt] = useState<boolean>(true);

  const [game, setGame] = useState<GameState | null>(null);
  const [leaderboard, setLeaderboard] = useState<LeaderboardData | null>(null);
  const [flipped, setFlipped] = useState(false);
  const [busy, setBusy] = useState(false);
  const [soundOn, setSoundOn] = useState(true);
  const [resignArmed, setResignArmed] = useState(false);
  const [copyNote, setCopyNote] = useState("");

  const moveListRef = useRef<HTMLDivElement | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const resignTimerRef = useRef<number | null>(null);

  const playTap = useCallback(
    (isCapture = false) => {
      if (!soundOn) return;
      try {
        const Ctx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
        audioCtxRef.current = audioCtxRef.current || new Ctx();
        const ctx = audioCtxRef.current;
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "triangle";
        osc.frequency.setValueAtTime(isCapture ? 210 : 155, ctx.currentTime);
        osc.frequency.exponentialRampToValueAtTime(65, ctx.currentTime + 0.055);
        gain.gain.setValueAtTime(0.13, ctx.currentTime);
        gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.06);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start();
        osc.stop(ctx.currentTime + 0.065);
      } catch {
        // Ignore audio block before user gesture
      }
    },
    [soundOn],
  );

  const refreshLeaderboard = useCallback(async (handle?: string) => {
    const res = await getLeaderboard(handle);
    if (res.ok) setLeaderboard(res.data);
  }, []);

  const disarmResign = () => {
    setResignArmed(false);
    if (resignTimerRef.current) {
      window.clearTimeout(resignTimerRef.current);
      resignTimerRef.current = null;
    }
  };

  const launchGame = useCallback(
    async (sessionOverride?: AuthSession | null) => {
      const activeAuth = sessionOverride !== undefined ? sessionOverride : auth;
      setErrorMsg("");
      disarmResign();
      if (rankedOpt && !activeAuth?.token) {
        setErrorMsg("Sign in with a handle & passcode above to play Ranked, or switch to Practice.");
        return;
      }

      let pid = -1;
      if (modeOpt === "518") pid = 518;
      else if (modeOpt === "custom") {
        const parsed = parseInt(customPid, 10);
        pid = Number.isFinite(parsed) && parsed >= 0 && parsed <= 959 ? parsed : -1;
      }

      setBusy(true);
      const res = await startNewGame({
        token: activeAuth?.token ?? null,
        ranked: rankedOpt,
        position_id: pid,
        color: colorOpt,
        time_limit: timeOpt,
      });
      setBusy(false);

      if (!res.ok) {
        setErrorMsg(res.data.error || "Failed to start game.");
        return;
      }
      setGame(res.data);
      setFlipped(res.data.player_color === "black");
      if (res.data.leaderboard) setLeaderboard(res.data.leaderboard);
    },
    [auth, colorOpt, customPid, modeOpt, rankedOpt, timeOpt],
  );

  useEffect(() => {
    refreshLeaderboard(auth?.handle);
    if (auth?.token) {
      void launchGame(auth);
    }
    const timer = window.setInterval(() => {
      void refreshLeaderboard(auth?.handle);
    }, 15_000);
    return () => window.clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (moveListRef.current) {
      moveListRef.current.scrollTop = moveListRef.current.scrollHeight;
    }
  }, [game?.history.length]);

  const handleAuthSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg("");
    const res = await authPlayer(handleInput.trim(), passInput);
    if (!res.ok) {
      setErrorMsg(res.data.error || "Sign in failed.");
      return;
    }
    const session: AuthSession = {
      handle: res.data.handle,
      display_name: res.data.display_name,
      token: res.data.token,
    };
    localStorage.setItem(STORAGE_KEY, JSON.stringify(session));
    setAuth(session);
    setLeaderboard(res.data.leaderboard);
    setPassInput("");
    if (!game || game.game_over) {
      await launchGame(session);
    }
  };

  const handleLogout = () => {
    localStorage.removeItem(STORAGE_KEY);
    setAuth(null);
    void refreshLeaderboard(undefined);
  };

  const handleMove = async (mv: LegalMove) => {
    if (!game || busy) return;
    setErrorMsg("");
    disarmResign();
    const prevSnapshot = game;
    setGame(applyOptimisticMove(game, mv));
    playTap(mv.is_capture);
    setBusy(true);

    const t0 = performance.now();
    const res = await playMove(prevSnapshot.game_id, mv.uci);
    if (!res.ok) {
      setBusy(false);
      setGame(prevSnapshot);
      setErrorMsg(res.data.error || "Move rejected.");
      return;
    }

    const botReplied = res.data.history.length > prevSnapshot.history.length + 1;
    if (botReplied) {
      const remaining = Math.max(0, MIN_BOT_DELAY_MS - (performance.now() - t0));
      if (remaining > 0) {
        await new Promise((resolve) => window.setTimeout(resolve, remaining));
      }
      playTap(false);
    }

    setBusy(false);
    setGame(res.data);
    if (res.data.leaderboard) setLeaderboard(res.data.leaderboard);
  };

  const handleResign = async () => {
    if (!game || game.game_over || busy) return;
    if (!resignArmed) {
      setResignArmed(true);
      resignTimerRef.current = window.setTimeout(disarmResign, 3200);
      return;
    }
    disarmResign();
    setBusy(true);
    const res = await resignGame(game.game_id);
    setBusy(false);
    if (res.ok) {
      setGame(res.data);
      if (res.data.leaderboard) setLeaderboard(res.data.leaderboard);
    }
  };

  const handleUndo = async () => {
    if (!game || game.ranked || game.game_over || busy) return;
    setBusy(true);
    const res = await undoMove(game.game_id);
    setBusy(false);
    if (res.ok) setGame(res.data);
  };

  const handleCopyPgn = () => {
    if (!game?.pgn) return;
    void navigator.clipboard?.writeText(game.pgn);
    setCopyNote("Copied!");
    window.setTimeout(() => setCopyNote(""), 1800);
  };

  const topIsBlack = !flipped;
  const playerColor = game?.player_color ?? "white";
  const topIsPlayer = topIsBlack === (playerColor === "black");
  const playerName = auth?.display_name || "Guest";
  const topName = topIsPlayer ? playerName : "Sagax";
  const botName = topIsPlayer ? "Sagax" : playerName;
  const topCaps = game ? (topIsBlack ? game.captured.by_black : game.captured.by_white) : [];
  const botCaps = game ? (topIsBlack ? game.captured.by_white : game.captured.by_black) : [];

  let statusTitle = "Sign in above or start a Practice game";
  let statusSub = "Default: Chess960 Random · 0.25s/move";
  if (busy) {
    statusTitle = "Sagax is thinking…";
  } else if (game) {
    if (game.game_over && game.player_points !== null) {
      const pts = game.player_points > 0 ? `+${game.player_points}` : `${game.player_points}`;
      statusTitle = `${game.status} (${pts} pt)`;
    } else {
      statusTitle = game.status;
    }
    statusSub =
      game.last_bot_time !== null
        ? `Sagax moved in ${game.last_bot_time.toFixed(3)}s (limit ${game.time_limit}s)`
        : `${game.is_chess960 ? `Chess960 #${game.position_id}` : "Standard #518"} · ${game.time_limit}s/move`;
  }

  return (
    <div className="app-root">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-mark">♞</div>
            <div>
              <div className="brand-title">Sagax Arena</div>
              <div className="brand-sub">Chessbot League 2026 · Team Sagax</div>
            </div>
          </div>

          <div className="account-zone">
            {auth?.token ? (
              <div className="user-pill">
                <span className="status-dot" />
                <span>{auth.display_name}</span>
                <button type="button" className="btn btn-ghost btn-sm" onClick={handleLogout}>
                  Switch
                </button>
              </div>
            ) : (
              <form className="auth-form" onSubmit={handleAuthSubmit}>
                <input
                  type="text"
                  maxLength={24}
                  placeholder="Handle (e.g. arjun)"
                  value={handleInput}
                  onChange={(e) => setHandleInput(e.target.value)}
                  required
                  autoComplete="username"
                />
                <input
                  type="password"
                  maxLength={64}
                  placeholder="Passcode"
                  value={passInput}
                  onChange={(e) => setPassInput(e.target.value)}
                  required
                  autoComplete="current-password"
                />
                <button type="submit" className="btn btn-primary">
                  Join / Sign In
                </button>
              </form>
            )}
          </div>
        </div>
      </header>

      <main className="page-shell">
        {errorMsg && <div className="error-banner">{errorMsg}</div>}

        <div className="notice-strip">
          <div>
            <strong>Chess960 (Fischer Random)</strong> — Back-rank pieces start shuffled each game. To castle (
            <code>O-O</code> / <code>O-O-O</code>), click your King then click your Rook or destination (
            <code>g1</code>/<code>c1</code>).
          </div>
          <div className="score-legend">
            <span className="pts-pos">+1 Win</span> · <span className="pts-draw">+0.5 Draw</span> ·{" "}
            <span className="pts-neg">-1 Loss / Resign</span>
          </div>
        </div>

        <div className="arena-grid">
          {/* Left Column: Board + Player Bars + Action Bar */}
          <div className="board-column">
            <div className="board-panel">
              <div className="player-strip">
                <div className="player-ident">
                  <span className={`color-pip ${topIsBlack ? "pip-black" : "pip-white"}`} />
                  <span>{topName}</span>
                </div>
                <div className="captured-strip">
                  {topCaps.map((c, idx) => (
                    <PieceIcon key={`${c}-${idx}`} code={c} className="cap-svg" />
                  ))}
                </div>
              </div>

              <ChessBoard game={game} flipped={flipped} busy={busy} onMove={handleMove} />

              <div className="player-strip">
                <div className="player-ident">
                  <span className={`color-pip ${topIsBlack ? "pip-white" : "pip-black"}`} />
                  <span>{botName}</span>
                </div>
                <div className="captured-strip">
                  {botCaps.map((c, idx) => (
                    <PieceIcon key={`${c}-${idx}`} code={c} className="cap-svg" />
                  ))}
                </div>
              </div>
            </div>

            <div className="status-panel">
              <div className="status-copy">
                <div className="status-title">{statusTitle}</div>
                <div className="status-sub">{statusSub}</div>
              </div>
              <div className="status-btns">
                <button type="button" className="btn btn-ghost btn-sm" onClick={() => setSoundOn((s) => !s)}>
                  {soundOn ? "Sound: On" : "Sound: Off"}
                </button>
                <button type="button" className="btn btn-ghost btn-sm" onClick={() => setFlipped((f) => !f)}>
                  Flip
                </button>
                {game && !game.game_over && !game.ranked && (
                  <button type="button" className="btn btn-ghost btn-sm" onClick={handleUndo} disabled={busy}>
                    Undo
                  </button>
                )}
                {game && !game.game_over && (
                  <button
                    type="button"
                    className={`btn btn-danger btn-sm ${resignArmed ? "armed" : ""}`}
                    onClick={handleResign}
                    disabled={busy}
                  >
                    {resignArmed ? (game.ranked ? "Confirm (-1)?" : "Confirm?") : "Resign"}
                  </button>
                )}
              </div>
            </div>
          </div>

          {/* Right Column: Setup + Moves + Leaderboard */}
          <div className="side-column">
            <div className="setup-moves-grid">
              <section className="panel">
                <div className="panel-header">
                  <h2>Match Setup</h2>
                  <span className="badge-tag">
                    {game
                      ? `${game.is_chess960 ? `960 #${game.position_id}` : "Std #518"} · ${game.ranked ? "Ranked" : "Practice"}`
                      : "Chess960"}
                  </span>
                </div>

                <div className="fields-stack">
                  <label className="field">
                    <span>Variant</span>
                    <select value={modeOpt} onChange={(e) => setModeOpt(e.target.value as "960" | "518" | "custom")}>
                      <option value="960">Chess960 (Random)</option>
                      <option value="518">Standard (#518)</option>
                      <option value="custom">Custom ID (0–959)</option>
                    </select>
                  </label>

                  {modeOpt === "custom" && (
                    <label className="field">
                      <span>Position ID</span>
                      <input
                        type="number"
                        min={0}
                        max={959}
                        value={customPid}
                        onChange={(e) => setCustomPid(e.target.value)}
                      />
                    </label>
                  )}

                  <div className="field-row">
                    <label className="field">
                      <span>Color</span>
                      <select
                        value={colorOpt}
                        onChange={(e) => setColorOpt(e.target.value as "random" | "white" | "black")}
                      >
                        <option value="random">Random</option>
                        <option value="white">White</option>
                        <option value="black">Black</option>
                      </select>
                    </label>

                    <label className="field">
                      <span>Bot Time</span>
                      <select value={String(timeOpt)} onChange={(e) => setTimeOpt(parseFloat(e.target.value))}>
                        <option value="0.25">0.25s (R1)</option>
                        <option value="0.5">0.50s (R2)</option>
                        <option value="1">1.00s (Finals)</option>
                      </select>
                    </label>
                  </div>

                  <label className="field">
                    <span>Mode</span>
                    <select
                      value={rankedOpt ? "ranked" : "practice"}
                      onChange={(e) => setRankedOpt(e.target.value === "ranked")}
                    >
                      <option value="ranked">Ranked (Leaderboard)</option>
                      <option value="practice">Practice (Undo OK)</option>
                    </select>
                  </label>
                </div>

                <button
                  type="button"
                  className="btn btn-primary btn-full"
                  disabled={busy}
                  onClick={() => void launchGame()}
                >
                  {game ? "New Game" : "Start Game"}
                </button>
              </section>

              <section className="panel moves-panel">
                <div className="panel-header">
                  <h2>Moves</h2>
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    disabled={!game?.history.length}
                    onClick={handleCopyPgn}
                  >
                    {copyNote || "Copy PGN"}
                  </button>
                </div>

                <div className="move-scroll" ref={moveListRef}>
                  {!game || game.history.length === 0 ? (
                    <div className="empty-cell">No moves yet.</div>
                  ) : (
                    Array.from({ length: Math.ceil(game.history.length / 2) }, (_, i) => (
                      <div key={i} className="move-pair">
                        <span className="move-idx">{i + 1}.</span>
                        <span>{game.history[i * 2] ?? ""}</span>
                        <span>{game.history[i * 2 + 1] ?? ""}</span>
                      </div>
                    ))
                  )}
                </div>
              </section>
            </div>

            <LeaderboardPanel data={leaderboard} />
          </div>
        </div>
      </main>
    </div>
  );
};
