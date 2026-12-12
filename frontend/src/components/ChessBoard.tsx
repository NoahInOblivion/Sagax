import { useLayoutEffect, useMemo, useRef, useState } from "react";
import pieceSetUrl from "../assets/pieces/staunton.svg?url";
import type { GameState, LegalMove, PieceCode, Side } from "../types";

const FILES = "abcdefgh";
const PROMOTIONS = ["q", "r", "b", "n"] as const;
type PieceSlot = { id: number; square: string; code: PieceCode; dropped?: boolean };
type Ghost = { id: number; square: string; code: PieceCode };

interface Props {
  game: GameState;
  side: Side;
  flipped: boolean;
  disabled: boolean;
  dropPiece: string | null;
  onDropPiece: (piece: string | null) => void;
  onMove: (move: LegalMove) => void;
}

const squareName = (col: number, row: number) => `${FILES[col]}${8 - row}`;
const coords = (square: string, flipped: boolean) => {
  const file = FILES.indexOf(square[0] ?? "a");
  const rank = Number(square[1] ?? 1);
  return flipped ? { col: 7 - file, row: rank - 1 } : { col: file, row: 8 - rank };
};
const colorCode = (side: Side) => (side === "white" ? "w" : "b");

export function ChessBoard({ game, side, flipped, disabled, dropPiece, onDropPiece, onMove }: Props) {
  const [selected, setSelected] = useState<string | null>(null);
  const [promotion, setPromotion] = useState<LegalMove[] | null>(null);
  const [slots, setSlots] = useState<PieceSlot[]>([]);
  const [ghosts, setGhosts] = useState<Ghost[]>([]);
  const [drag, setDrag] = useState<{ square: string; code: PieceCode; x: number; y: number } | null>(null);
  const previous = useRef<{ ply: number; pieces: GameState["pieces"]; slots: PieceSlot[] } | null>(null);
  const nextId = useRef(1);
  const suppressClick = useRef(false);
  const legal = game.legal_moves;
  const canMove = !disabled && !game.game_over && game.turn === side;

  useLayoutEffect(() => {
    const prev = previous.current;
    const oldSlots = new Map((prev?.slots ?? []).map((slot) => [slot.square, slot]));
    const ids = new Map<string, number>();
    const stepForward = !!prev && game.ply === prev.ply + 1 && !!game.last_move;
    if (stepForward && game.last_move) {
      const move = game.last_move;
      const moving = oldSlots.get(move.from);
      const kingTo = move.castle_king_to ?? move.to;
      if (moving && game.pieces[kingTo] === moving.code) ids.set(kingTo, moving.id);
      if (move.is_castling && move.castle_rook_from && move.castle_rook_to) {
        const rook = oldSlots.get(move.castle_rook_from);
        if (rook && game.pieces[move.castle_rook_to] === rook.code) ids.set(move.castle_rook_to, rook.id);
      }
    }
    for (const [square, code] of Object.entries(game.pieces)) {
      if (ids.has(square)) continue;
      const old = oldSlots.get(square);
      if (old?.code === code) ids.set(square, old.id);
      else ids.set(square, nextId.current++);
    }
    const updated = Object.entries(game.pieces).map(([square, code]) => ({
      id: ids.get(square)!, square, code,
      dropped: stepForward && !!game.last_move?.drop && game.last_move.to === square && !oldSlots.has(square),
    }));
    if (stepForward && prev) {
      const currentSquares = new Set(Object.keys(game.pieces));
      const excluded = new Set([game.last_move?.from, game.last_move?.castle_rook_from].filter((square): square is string => !!square));
      const removed = Object.entries(prev.pieces)
        .filter(([square]) => !currentSquares.has(square) && !excluded.has(square))
        .map(([square, code]) => ({ id: nextId.current++, square, code }));
      if (removed.length) {
        setGhosts(removed);
        window.setTimeout(() => setGhosts([]), 190);
      }
    } else {
      setGhosts([]);
    }
    previous.current = { ply: game.ply, pieces: game.pieces, slots: updated };
    setSlots(updated);
  }, [game]);

  const selectedMoves = useMemo(() => {
    if (!canMove) return [];
    if (dropPiece) return legal.filter((move) => move.drop === dropPiece);
    return selected ? legal.filter((move) => move.from === selected) : [];
  }, [canMove, dropPiece, legal, selected]);
  const targets = useMemo(() => {
    const map = new Map<string, LegalMove[]>();
    for (const move of selectedMoves) {
      for (const square of [move.to, move.castle_rook_from].filter((s): s is string => !!s)) {
        map.set(square, [...(map.get(square) ?? []), move]);
      }
    }
    return map;
  }, [selectedMoves]);

  const trigger = (matches: LegalMove[]) => {
    if (!matches.length) return false;
    if (matches.length > 1 && matches.some((move) => move.promotion)) {
      setPromotion(matches);
      return true;
    }
    onMove(matches[0]!);
    setSelected(null);
    onDropPiece(null);
    return true;
  };

  const squareClick = (square: string) => {
    if (suppressClick.current) {
      suppressClick.current = false;
      return;
    }
    if (!canMove) return;
    const matches = (dropPiece
      ? legal.filter((move) => move.drop === dropPiece && move.to === square)
      : legal.filter((move) => move.from === selected && (move.to === square || move.castle_rook_from === square)));
    if (trigger(matches)) return;
    if (dropPiece) {
      onDropPiece(null);
      return;
    }
    const code = game.pieces[square];
    if (code?.startsWith(colorCode(side))) setSelected(selected === square ? null : square);
    else setSelected(null);
  };

  const beginDrag = (event: React.PointerEvent, slot: PieceSlot) => {
    if (!canMove || !slot.code.startsWith(colorCode(side))) return;
    event.preventDefault();
    onDropPiece(null);
    setDrag({ square: slot.square, code: slot.code, x: event.clientX, y: event.clientY });
  };

  useLayoutEffect(() => {
    if (!drag) return;
    const move = (event: PointerEvent) => setDrag((value) => (value ? { ...value, x: event.clientX, y: event.clientY } : value));
    const up = (event: PointerEvent) => {
      const target = document.elementFromPoint(event.clientX, event.clientY)?.closest<HTMLElement>("[data-square]")?.dataset.square;
      if (target && target !== drag.square) {
        const matches = legal.filter((item) => item.from === drag.square && (item.to === target || item.castle_rook_from === target));
        if (trigger(matches)) suppressClick.current = true;
      }
      setDrag(null);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up, { once: true });
    return () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
    };
  }, [drag, legal]);

  const squareNodes = Array.from({ length: 64 }, (_, index) => {
    const row = Math.floor(index / 8);
    const col = index % 8;
    const square = squareName(flipped ? 7 - col : col, flipped ? 7 - row : row);
    const file = FILES.indexOf(square[0]!);
    const rank = Number(square[1]);
    const light = (file + rank) % 2 === 0;
    const targetMoves = targets.get(square) ?? [];
    const isBlast = game.last_move?.blast_squares.includes(square) ?? false;
    const inHill = game.variant === "kingofthehill" && ["d4", "e4", "d5", "e5"].includes(square);
    return (
      <button
        type="button"
        key={square}
        data-square={square}
        aria-label={`${square}${game.pieces[square] ? ` ${game.pieces[square]}` : ""}${targetMoves.length ? ", legal target" : ""}`}
        className={`board-square ${light ? "light" : "dark"} ${game.last_move && (game.last_move.from === square || game.last_move.to === square || game.last_move.castle_rook_from === square || game.last_move.castle_rook_to === square) ? "last" : ""} ${game.check_square === square ? "checked" : ""} ${selected === square ? "selected" : ""} ${isBlast ? "blast" : ""} ${inHill ? "hill-square" : ""}`}
        onClick={() => squareClick(square)}
      >
        {col === 0 && <span className="coord rank-coordinate">{rank}</span>}
        {row === 7 && <span className="coord file-coordinate">{square[0]}</span>}
        {targetMoves.length > 0 && <span className={game.pieces[square] ? "target-ring" : "target-dot"} />}
      </button>
    );
  });

  return (
    <>
      <div className="board-shell" data-variant={game.variant}>
        <div className="board-grid" role="grid" aria-label={`${game.variant} chessboard`}>
          {squareNodes}
          <div className="piece-layer" aria-hidden="true">
            {slots.map((slot) => {
              const { col, row } = coords(slot.square, flipped);
              return (
                <div
                  key={slot.id}
                  className={`piece-token ${drag?.square === slot.square ? "dragged-piece" : ""} ${slot.dropped ? "piece-dropped" : ""}`}
                  data-square={slot.square}
                  style={{ transform: `translate3d(${col * 100}%, ${row * 100}%, 0)` }}
                  onPointerDown={(event) => beginDrag(event, slot)}
                  onClick={() => squareClick(slot.square)}
                >
                  <svg viewBox="0 0 45 45" className="piece-svg"><use href={`${pieceSetUrl}#piece-${slot.code}`} /></svg>
                </div>
              );
            })}
            {ghosts.map((ghost) => {
              const { col, row } = coords(ghost.square, flipped);
              return <div key={ghost.id} className="piece-token captured-ghost" style={{ transform: `translate3d(${col * 100}%, ${row * 100}%, 0)` }}><svg viewBox="0 0 45 45" className="piece-svg"><use href={`${pieceSetUrl}#piece-${ghost.code}`} /></svg></div>;
            })}
          </div>
        </div>
        {game.last_move?.blast_squares.length ? <div className="blast-caption">Atomic blast</div> : null}
      </div>
      {drag && <div className="drag-ghost" style={{ left: drag.x, top: drag.y }}><svg viewBox="0 0 45 45"><use href={`${pieceSetUrl}#piece-${drag.code}`} /></svg></div>}
      {promotion && (
        <div className="dialog-backdrop" role="presentation" onClick={() => setPromotion(null)}>
          <div className="promotion-dialog" role="dialog" aria-modal="true" aria-label="Choose promotion" onClick={(event) => event.stopPropagation()}>
            <p>Promote pawn</p>
            <div className="promotion-options">
              {PROMOTIONS.map((symbol) => {
                const choice = promotion.find((move) => move.promotion === symbol);
                return choice ? <button type="button" key={symbol} aria-label={`Promote to ${symbol}`} onClick={() => { setPromotion(null); onMove(choice); }}><svg viewBox="0 0 45 45"><use href={`${pieceSetUrl}#piece-${colorCode(side)}${symbol.toUpperCase()}`} /></svg><span>{symbol.toUpperCase()}</span></button> : null;
              })}
            </div>
          </div>
        </div>
      )}
    </>
  );
}
