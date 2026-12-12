import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import pieceSetUrl from "./assets/pieces/staunton.svg?url";
import { fetchState, requestBotMove, submitMove } from "./api";
import { ChessBoard } from "./components/ChessBoard";
import { VARIANT_RULES } from "./variantRules";
import type { GameRequest, GameState, LegalMove, PieceCode, Side, Variant } from "./types";

const VARIANTS: { value: Variant; label: string }[] = [
  { value: "chess960", label: "Chess960" },
  { value: "standard", label: "Standard" },
  { value: "threecheck", label: "Three-Check" },
  { value: "kingofthehill", label: "King of the Hill" },
  { value: "atomic", label: "Atomic" },
  { value: "crazyhouse", label: "Crazyhouse" },
  { value: "racingkings", label: "Racing Kings" },
  { value: "antichess", label: "Antichess" },
  { value: "horde", label: "Horde" },
];
const CLOCKS = [
  { value: 0.25, label: "0.25s", hint: "R1" },
  { value: 0.5, label: "0.50s", hint: "R2" },
  { value: 1, label: "1.00s", hint: "Finals" },
  { value: 1.5, label: "1.50s", hint: "Deep" },
];
const EMPTY_STATE: GameState = {
  variant: "chess960", position_id: 518, start_fen: "", fen: "", turn: "white", in_check: false,
  check_square: null, pieces: {}, legal_moves: [], legal_moves_by_square: {}, pockets: null, remaining_checks: null,
  captured_material: { by_white: [], by_black: [], white_value: 0, black_value: 0, diff: 0 }, eval_cp: 0,
  game_over: false, result: "*", termination: null, pgn: "", san_history: [], last_move: null, ply: 0,
};

type PlayMode = "white" | "black" | "bot";
const colorPrefix = (side: Side) => (side === "white" ? "w" : "b");
const capCode = (symbol: string, capturer: Side): PieceCode => `${capturer === "white" ? "b" : "w"}${symbol.toUpperCase()}` as PieceCode;
const shortResult = (result: string) => result === "1-0" ? "White wins" : result === "0-1" ? "Black wins" : result === "1/2-1/2" ? "Draw" : result;

function PieceGlyph({ code, className = "piece-glyph" }: { code: PieceCode; className?: string }) {
  return <svg className={className} viewBox="0 0 45 45" aria-hidden="true"><use href={`${pieceSetUrl}#piece-${code}`} /></svg>;
}

function Captured({ pieces, capturer }: { pieces: string[]; capturer: Side }) {
  return <span className="captured-pieces">{pieces.map((piece, index) => <PieceGlyph key={`${piece}-${index}`} code={capCode(piece, capturer)} />)}</span>;
}

function PlayerBar({ side, name, active, captured, checks }: { side: Side; name: string; active: boolean; captured: string[]; checks: number | null }) {
  return (
    <div className={`player-bar ${active ? "active-player" : ""}`}>
      <span className={`player-dot ${side}`} />
      <div className="player-name"><strong>{name}</strong><span>{side === "white" ? "White" : "Black"}{active ? " · to move" : ""}</span></div>
      <Captured pieces={captured} capturer={side} />
      {checks !== null && <div className="check-pips" aria-label={`${checks} checks remaining`}>{[0, 1, 2].map((i) => <i key={i} className={i < checks ? "pip-on" : ""} />)}</div>}
      <div className="clock-chip">{active ? "YOUR TURN" : "SAGAX HCE"}</div>
    </div>
  );
}

function PocketTray({ side, counts, selected, disabled, onSelect }: { side: Side; counts: Record<string, number>; selected: string | null; disabled: boolean; onSelect: (piece: string) => void }) {
  const order = ["Q", "R", "B", "N", "P"];
  return (
    <div className="pocket-tray">
      <span className="pocket-label">{side} pocket</span>
      <div className="pocket-pieces">
        {order.map((piece) => counts[piece] ? (
          <button key={piece} type="button" disabled={disabled} aria-label={`Drop ${piece}, ${counts[piece]} available`} className={`pocket-piece ${selected === piece ? "pocket-selected" : ""}`} onClick={() => onSelect(piece)} draggable onDragStart={() => onSelect(piece)}>
            <PieceGlyph code={`${colorPrefix(side)}${piece}` as PieceCode} /><b>{counts[piece]}</b>
          </button>
        ) : null)}
      </div>
    </div>
  );
}

function History({ game, currentPly, onSeek }: { game: GameState; currentPly: number; onSeek: (ply: number) => void }) {
  if (!game.san_history.length) return <div className="history-empty">Your moves will appear here.</div>;
  return (
    <div className="move-list">
      {Array.from({ length: Math.ceil(game.san_history.length / 2) }, (_, row) => (
        <div className="move-row" key={row}>
          <span className="move-number">{row + 1}.</span>
          {[row * 2, row * 2 + 1].map((index) => game.san_history[index] ? (
            <button type="button" key={index} className={`san-move ${currentPly === index + 1 ? "move-current" : ""}`} onClick={() => onSeek(index + 1)} aria-label={`Review ply ${index + 1}: ${game.san_history[index]}`}>
              {game.san_history[index]}
            </button>
          ) : <span key={index} />)}
        </div>
      ))}
    </div>
  );
}

export function App() {
  const [variant, setVariant] = useState<Variant>("chess960");
  const [positionId, setPositionId] = useState(518);
  const [mode, setMode] = useState<PlayMode>("white");
  const [timeLimit, setTimeLimit] = useState(0.25);
  const [theme, setTheme] = useState("sage");
  const [muted, setMuted] = useState(false);
  const [flipped, setFlipped] = useState(false);
  const [request, setRequest] = useState<GameRequest | null>(null);
  const [liveGame, setLiveGame] = useState<GameState | null>(null);
  const [reviewGame, setReviewGame] = useState<GameState | null>(null);
  const [reviewPly, setReviewPly] = useState<number | null>(null);
  const [selectedDrop, setSelectedDrop] = useState<string | null>(null);
  const [thinking, setThinking] = useState(false);
  const [lastThink, setLastThink] = useState<number | null>(null);
  const [error, setError] = useState("");
  const [toast, setToast] = useState("");
  const [showRules, setShowRules] = useState(false);
  const [confirmResign, setConfirmResign] = useState(false);
  const [resignedBy, setResignedBy] = useState<Side | null>(null);
  const inFlight = useRef(false);
  const requestKey = useRef("");
  const audio = useRef<AudioContext | null>(null);
  const game = reviewGame ?? liveGame ?? EMPTY_STATE;
  const isReviewing = reviewPly !== null;
  const endedByResignation = resignedBy !== null && !isReviewing;
  const finalResult = endedByResignation ? (resignedBy === "white" ? "0-1" : "1-0") : game.result;
  const playerSide: Side = mode === "black" ? "black" : "white";
  const botTurn = mode === "bot" || (!!liveGame && liveGame.turn !== playerSide);
  const currentPly = reviewPly ?? request?.moves.length ?? 0;
  const evalPercent = Math.max(5, Math.min(95, 50 + (game.eval_cp / 28)));
  const variantLabel = VARIANTS.find((item) => item.value === game.variant)?.label ?? "Chess960";

  const sound = useCallback((kind: "move" | "capture" | "check" | "end" | "castle") => {
    if (muted) return;
    try {
      const Ctx = window.AudioContext;
      audio.current ??= new Ctx();
      const ctx = audio.current;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      const frequencies = { move: 340, capture: 220, check: 530, end: 660, castle: 390 };
      osc.type = "sine";
      osc.frequency.setValueAtTime(frequencies[kind], ctx.currentTime);
      osc.frequency.exponentialRampToValueAtTime(frequencies[kind] * 0.72, ctx.currentTime + 0.09);
      gain.gain.setValueAtTime(0.06, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.1);
      osc.connect(gain); gain.connect(ctx.destination); osc.start(); osc.stop(ctx.currentTime + 0.11);
    } catch { /* Audio is optional when blocked by the browser. */ }
  }, [muted]);

  const startGame = useCallback(async (nextVariant = variant, pid = positionId) => {
    setError(""); setThinking(false); setLastThink(null); setReviewPly(null); setReviewGame(null); setSelectedDrop(null);
    setResignedBy(null); setConfirmResign(false);
    const next: GameRequest = { variant: nextVariant, start_fen: null, moves: [], position_id: nextVariant === "chess960" ? pid : null };
    requestKey.current = JSON.stringify(next);
    setRequest(next);
    setLiveGame(null);
    setFlipped(mode === "black");
    inFlight.current = true;
    setThinking(true);
    try {
      const state = await fetchState(next);
      if (requestKey.current !== JSON.stringify(next)) return;
      const ready = { ...next, start_fen: state.start_fen };
      requestKey.current = JSON.stringify(ready);
      setRequest(ready); setLiveGame(state);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not start game");
    } finally {
      inFlight.current = false; setThinking(false);
    }
  }, [mode, positionId, variant]);

  useEffect(() => { void startGame("chess960", 518); /* one initial position */ }, []);

  const playHumanMove = useCallback(async (move: LegalMove) => {
    if (!request || !liveGame || inFlight.current || isReviewing || resignedBy || liveGame.game_over || liveGame.turn !== playerSide) return;
    inFlight.current = true; setThinking(true); setError(""); setSelectedDrop(null);
    try {
      const nextState = await submitMove(request, move);
      const nextRequest = { ...request, moves: [...request.moves, move.uci] };
      requestKey.current = JSON.stringify(nextRequest);
      setRequest(nextRequest); setLiveGame(nextState); sound(move.is_castling ? "castle" : move.is_capture ? "capture" : "move");
      if (nextState.in_check) sound("check");
      if (nextState.game_over) sound("end");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Move failed");
    } finally { inFlight.current = false; setThinking(false); }
  }, [isReviewing, liveGame, playerSide, request, resignedBy, sound]);

  useEffect(() => {
    if (!request || !liveGame || liveGame.game_over || resignedBy || !botTurn || inFlight.current) return;
    const capturedKey = JSON.stringify(request);
    const timer = window.setTimeout(async () => {
      if (inFlight.current || requestKey.current !== capturedKey) return;
      inFlight.current = true; setThinking(true); setError("");
      try {
        const response = await requestBotMove(request, timeLimit);
        if (requestKey.current !== capturedKey) return;
        const nextRequest = { ...request, moves: [...request.moves, response.move_uci] };
        requestKey.current = JSON.stringify(nextRequest);
        setRequest(nextRequest); setLiveGame(response.state); setLastThink(response.think_ms);
        sound(response.state.last_move?.is_castling ? "castle" : response.state.last_move?.is_capture ? "capture" : "move");
        if (response.state.in_check) sound("check");
        if (response.state.game_over) sound("end");
      } catch (e) {
        setError(e instanceof Error ? e.message : "Sagax move failed");
      } finally { inFlight.current = false; setThinking(false); }
    }, mode === "bot" ? 200 : 100);
    return () => window.clearTimeout(timer);
  }, [botTurn, liveGame, mode, request, resignedBy, sound, timeLimit]);

  const seek = useCallback(async (ply: number) => {
    if (!request) return;
    const target = Math.max(0, Math.min(request.moves.length, ply));
    if (target === request.moves.length) { setReviewPly(null); setReviewGame(null); return; }
    try {
      const state = await fetchState({ ...request, moves: request.moves.slice(0, target) });
      setReviewPly(target); setReviewGame(state);
    } catch (e) { setError(e instanceof Error ? e.message : "Could not load review position"); }
  }, [request]);

  useEffect(() => {
    const keys = (event: KeyboardEvent) => {
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
      if ((event.target as HTMLElement | null)?.matches("input,select,textarea,button")) return;
      event.preventDefault();
      const at = reviewPly ?? request?.moves.length ?? 0;
      void seek(at + (event.key === "ArrowLeft" ? -1 : 1));
    };
    window.addEventListener("keydown", keys);
    return () => window.removeEventListener("keydown", keys);
  }, [request, reviewPly, seek]);

  const undoPair = async () => {
    if (!request) return;
    const nextMoves = request.moves.slice(0, Math.max(0, request.moves.length - 2));
    const next = { ...request, moves: nextMoves };
    try {
      const state = await fetchState(next); requestKey.current = JSON.stringify(next); setRequest(next); setLiveGame(state); setReviewGame(null); setReviewPly(null);
    } catch (e) { setError(e instanceof Error ? e.message : "Undo failed"); }
  };

  const copy = async (format: "fen" | "pgn") => {
    if (!liveGame) return;
    const result = resignedBy === "white" ? "0-1" : "1-0";
    const pgn = resignedBy
      ? liveGame.pgn.replace('[Result "*"]', `[Result "${result}"]`).replace(/\*$/, result)
      : liveGame.pgn;
    const value = format === "fen" ? game.fen : pgn;
    try { await navigator.clipboard.writeText(value); setToast(`${format.toUpperCase()} copied`); window.setTimeout(() => setToast(""), 1800); }
    catch { setError("Clipboard access is unavailable in this browser"); }
  };

  const rematch = () => void startGame(variant, positionId);
  const sideName = (side: Side) => mode === "bot" ? `Sagax · ${side}` : side === playerSide ? "You" : "Sagax HCE";
  const statusTitle = useMemo(() => {
    if (!liveGame) return "Preparing the board";
    if (endedByResignation) return `${resignedBy === "white" ? "White" : "Black"} resigned`;
    if (game.game_over) {
      if (game.termination?.includes("repetition")) return "Threefold repetition";
      if (game.termination?.includes("checkmate")) return "Checkmate";
      if (game.termination?.includes("stalemate")) return "Stalemate";
      return `${variantLabel} · ${game.termination ?? "Game complete"}`;
    }
    if (thinking && botTurn) return "Sagax is thinking";
    return game.in_check ? `${game.turn === "white" ? "White" : "Black"} is in check` : `${game.turn === "white" ? "White" : "Black"} to move`;
  }, [botTurn, endedByResignation, game.game_over, game.in_check, game.result, game.termination, game.turn, liveGame, resignedBy, thinking, variantLabel]);

  const currentVariant = VARIANTS.find((item) => item.value === variant) ?? VARIANTS[0]!;
  const whiteCaptured = game.captured_material.by_white;
  const blackCaptured = game.captured_material.by_black;

  return (
    <div className={`app-shell theme-${theme}`}>
      <header className="topbar">
        <a className="wordmark" href="#arena" aria-label="Sagax Chess Arena home"><span className="wordmark-name">SAGAX</span><span className="wordmark-divider" /><span className="wordmark-product">CHESS ARENA</span></a>
        <div className="topbar-right">
          <span className={`engine-pill ${thinking ? "engine-working" : ""}`}><i />{thinking ? "Sagax thinking" : "Engine ready"}</span>
          <span className="variant-pill">{currentVariant.label}</span>
          <button type="button" className="icon-button sound-toggle" onClick={() => setMuted((value) => !value)} aria-label={muted ? "Enable sound" : "Mute sound"}>{muted ? "Sound off" : "Sound on"}</button>
        </div>
      </header>

      <main id="arena" className="workspace">
        {error && <div className="error-banner" role="alert"><span>{error}</span><button type="button" onClick={() => setError("")}>Dismiss</button></div>}
        <section className="board-zone" aria-label="Chess board and players">
          <div className="evaluation-rail" aria-label={`White evaluation ${game.eval_cp} centipawns`}>
            <span className="eval-top">{game.eval_cp < 0 ? `${(Math.abs(game.eval_cp) / 100).toFixed(1)}` : "0.0"}</span>
            <div className="eval-track"><div className="eval-white" style={{ height: `${evalPercent}%` }} /></div>
            <span className="eval-bottom">{game.eval_cp > 0 ? `+${(game.eval_cp / 100).toFixed(1)}` : "0.0"}</span>
          </div>
          <div className="board-column">
            <PlayerBar side={flipped ? "white" : "black"} name={sideName(flipped ? "white" : "black")} active={game.turn === (flipped ? "white" : "black")} captured={flipped ? whiteCaptured : blackCaptured} checks={game.remaining_checks?.[flipped ? "white" : "black"] ?? null} />
            {game.pockets && <PocketTray side={flipped ? "black" : "white"} counts={game.pockets[flipped ? "black" : "white"]} selected={selectedDrop} disabled={!liveGame || isReviewing || game.turn !== playerSide || thinking} onSelect={(piece) => setSelectedDrop(selectedDrop === piece ? null : piece)} />}
            {liveGame ? <ChessBoard game={game} side={playerSide} flipped={flipped} disabled={!liveGame || isReviewing || thinking || !!resignedBy || mode === "bot"} dropPiece={selectedDrop} onDropPiece={setSelectedDrop} onMove={(move) => void playHumanMove(move)} /> : <div className="board-placeholder">Setting up a legal position…</div>}
            {game.pockets && <PocketTray side={flipped ? "white" : "black"} counts={game.pockets[flipped ? "white" : "black"]} selected={selectedDrop} disabled={!liveGame || isReviewing || game.turn !== playerSide || thinking} onSelect={(piece) => setSelectedDrop(selectedDrop === piece ? null : piece)} />}
            <PlayerBar side={flipped ? "black" : "white"} name={sideName(flipped ? "black" : "white")} active={game.turn === (flipped ? "black" : "white")} captured={flipped ? blackCaptured : whiteCaptured} checks={game.remaining_checks?.[flipped ? "black" : "white"] ?? null} />
            <div className={`turn-banner ${game.game_over || endedByResignation ? "over" : game.in_check ? "check" : ""}`}><strong>{statusTitle}</strong><span>{endedByResignation ? `${finalResult} · resignation` : game.game_over ? `${game.result} · ${game.termination ?? "finished"}` : `${game.ply} ply${isReviewing ? ` · reviewing ${currentPly}` : ""}`}</span></div>
            {((liveGame?.game_over && !isReviewing) || endedByResignation) && <div className="game-over-overlay"><div className="game-over-card"><span>GAME COMPLETE</span><h2>{shortResult(finalResult)}</h2><p>{endedByResignation ? "Resignation" : game.termination ?? "Finished"} · {liveGame?.san_history.length ?? 0} plies</p><div><button type="button" className="primary-button" onClick={rematch}>Rematch</button><button type="button" className="secondary-button" onClick={() => void seek(0)}>Review board</button></div></div></div>}
          </div>
        </section>

        <aside className="side-panel">
          <section className="panel setup-panel">
            <div className="panel-heading"><div><span className="eyebrow">PLAY A GAME</span><h1>Match setup</h1></div><span className="setup-dot" /></div>
            <div className="variant-label-row"><label className="field-label" htmlFor="variant-select">Variant</label><button type="button" className="rules-trigger" onClick={() => setShowRules(true)}>How to play</button></div>
            <select id="variant-select" value={variant} onChange={(event) => setVariant(event.target.value as Variant)}>
              {VARIANTS.map((item) => <option value={item.value} key={item.value}>{item.label}</option>)}
            </select>
            {variant === "chess960" && <div className="field-block"><label className="field-label" htmlFor="position-id">Chess960 position <span>0–959</span></label><div className="input-row"><input id="position-id" type="number" min={0} max={959} value={positionId} onChange={(event) => setPositionId(Math.max(0, Math.min(959, Number(event.target.value) || 0)))} /><button type="button" className="secondary-button" onClick={() => setPositionId(Math.floor(Math.random() * 960))}>Randomize</button></div><small className="helper-copy">#518 is the orthodox starting layout</small></div>}
            <div className="two-fields">
              <div><label className="field-label" htmlFor="play-as">Play as</label><select id="play-as" value={mode} onChange={(event) => setMode(event.target.value as PlayMode)}><option value="white">White</option><option value="black">Black</option><option value="bot">Bot vs Bot</option></select></div>
              <div><label className="field-label">Theme</label><select value={theme} onChange={(event) => setTheme(event.target.value)} aria-label="Board theme"><option value="sage">Slate · Sage</option><option value="walnut">Walnut</option><option value="midnight">Midnight</option></select></div>
            </div>
            <div className="field-block"><span className="field-label">Bot time</span><div className="clock-pills">{CLOCKS.map((clock) => <button type="button" key={clock.value} className={timeLimit === clock.value ? "clock-active" : ""} onClick={() => setTimeLimit(clock.value)}><strong>{clock.label}</strong><small>{clock.hint}</small></button>)}</div></div>
            <button type="button" className="primary-button new-game" onClick={() => void startGame()} disabled={thinking}>New game <span>↗</span></button>
            <div className="control-row"><button type="button" className="secondary-button" onClick={() => void undoPair()} disabled={!request?.moves.length || thinking || !!resignedBy}>Undo pair</button><button type="button" className="secondary-button" onClick={() => setFlipped((value) => !value)}>Flip board</button></div>
            <button type="button" className="resign-button" onClick={() => setConfirmResign(true)} disabled={!liveGame || !!resignedBy || liveGame.game_over || thinking || isReviewing || mode === "bot"}>Resign game</button>
          </section>

          <section className="panel telemetry-panel">
            <div className="panel-heading small-heading"><div><span className="eyebrow">ENGINE TELEMETRY</span><h2>{thinking && botTurn ? <><i className="thinking-spinner" /> Thinking</> : `Sagax · ${currentVariant.label}`}</h2></div><span className="eval-chip">{game.eval_cp > 0 ? "+" : ""}{game.eval_cp} cp</span></div>
            <div className="telemetry-grid"><div><small>Last move</small><strong>{lastThink === null ? "—" : `${lastThink.toFixed(1)} ms`}</strong></div><div><small>Material Δ</small><strong className={game.captured_material.diff >= 0 ? "positive" : "negative"}>{game.captured_material.diff > 0 ? "+" : ""}{game.captured_material.diff}</strong></div><div><small>Moves</small><strong>{game.san_history.length}</strong></div></div>
          </section>

          <section className="panel history-panel">
            <div className="panel-heading small-heading"><div><span className="eyebrow">GAME RECORD</span><h2>Move history</h2></div><span className="ply-count">{game.san_history.length} ply</span></div>
            <div className="history-controls"><button type="button" aria-label="Previous ply" onClick={() => void seek(currentPly - 1)} disabled={!request?.moves.length || currentPly <= 0}>←</button><span>{isReviewing ? `Review ${currentPly} / ${request?.moves.length ?? 0}` : "Live position"}</span><button type="button" aria-label="Next ply" onClick={() => void seek(currentPly + 1)} disabled={!request?.moves.length || currentPly >= (request?.moves.length ?? 0)}>→</button></div>
            <History game={game} currentPly={currentPly} onSeek={(ply) => void seek(ply)} />
            <div className="export-actions"><button type="button" className="secondary-button" onClick={() => void copy("fen")} disabled={!liveGame}>Copy FEN</button><button type="button" className="secondary-button" onClick={() => void copy("pgn")} disabled={!liveGame}>Copy PGN</button></div>
            <p className="toast" role="status">{toast}</p>
          </section>
        </aside>
      </main>
      {showRules && <div className="dialog-backdrop" role="presentation" onClick={() => setShowRules(false)}><section className="help-dialog" role="dialog" aria-modal="true" aria-labelledby="rules-title" onClick={(event) => event.stopPropagation()}><div className="help-heading"><div><span className="eyebrow">QUICK RULEBOOK</span><h2 id="rules-title">{currentVariant.label}</h2></div><button type="button" className="icon-button" aria-label="Close rules" onClick={() => setShowRules(false)}>✕</button></div><h3>Goal</h3><p>{VARIANT_RULES[variant].goal}</p><h3>How it works</h3><p>{VARIANT_RULES[variant].rules}</p><h3>How to play</h3><p>{VARIANT_RULES[variant].tip}</p><button type="button" className="primary-button help-close" onClick={() => setShowRules(false)}>Got it</button></section></div>}
      {confirmResign && <div className="dialog-backdrop" role="presentation" onClick={() => setConfirmResign(false)}><section className="help-dialog resign-dialog" role="dialog" aria-modal="true" aria-labelledby="resign-title" onClick={(event) => event.stopPropagation()}><span className="eyebrow">END THIS GAME</span><h2 id="resign-title">Resign?</h2><p>{playerSide === "white" ? "White" : "Black"} will forfeit the current game.</p><div className="dialog-actions"><button type="button" className="secondary-button" onClick={() => setConfirmResign(false)}>Keep playing</button><button type="button" className="resign-confirm" onClick={() => { setResignedBy(playerSide); setConfirmResign(false); setSelectedDrop(null); }}>Resign game</button></div></section></div>}
      <footer className="footer"><span>SAGAX · PURE HCE</span><span>Stateless game replay · Chess960 &amp; variants</span></footer>
    </div>
  );
}
