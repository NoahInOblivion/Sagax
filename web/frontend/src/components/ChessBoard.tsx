import React, { useMemo, useState } from "react";
import type { GameState, LegalMove, PieceCode } from "../types";
import { PieceIcon } from "./Pieces";

const FILES = ["a", "b", "c", "d", "e", "f", "g", "h"] as const;

const PREVIEW_PIECES: Record<string, PieceCode> = {
  a1: "wR", b1: "wN", c1: "wB", d1: "wQ", e1: "wK", f1: "wB", g1: "wN", h1: "wR",
  a2: "wP", b2: "wP", c2: "wP", d2: "wP", e2: "wP", f2: "wP", g2: "wP", h2: "wP",
  a7: "bP", b7: "bP", c7: "bP", d7: "bP", e7: "bP", f7: "bP", g7: "bP", h7: "bP",
  a8: "bR", b8: "bN", c8: "bB", d8: "bQ", e8: "bK", f8: "bB", g8: "bN", h8: "bR",
};

interface ChessBoardProps {
  game: GameState | null;
  flipped: boolean;
  busy: boolean;
  onMove: (move: LegalMove) => void;
}

export const ChessBoard: React.FC<ChessBoardProps> = ({ game, flipped, busy, onMove }) => {
  const [selectedSq, setSelectedSq] = useState<string | null>(null);
  const [promoMoves, setPromoMoves] = useState<LegalMove[]>([]);
  const [dragFrom, setDragFrom] = useState<string | null>(null);

  const pieces = game ? game.pieces : PREVIEW_PIECES;
  const canInteract = Boolean(game && !game.game_over && !busy && game.turn === game.player_color);
  const activeFrom = dragFrom ?? selectedSq;

  const targetMap = useMemo(() => {
    const map: Record<string, LegalMove[]> = {};
    if (!game || !canInteract || !activeFrom) return map;
    for (const m of game.legal_moves) {
      if (m.from !== activeFrom) continue;
      (map[m.to] ??= []).push(m);
      if (m.castle_dest) {
        (map[m.castle_dest] ??= []).push(m);
      }
    }
    return map;
  }, [game, canInteract, activeFrom]);

  const isOwnPiece = (sq: string): boolean => {
    if (!game || !canInteract) return false;
    const p = pieces[sq];
    if (!p) return false;
    return (p[0] === "w" && game.player_color === "white") || (p[0] === "b" && game.player_color === "black");
  };

  const triggerMoveList = (moves: LegalMove[]) => {
    setSelectedSq(null);
    setDragFrom(null);
    if (moves.length > 1 && moves[0].promo) {
      setPromoMoves(moves);
      return;
    }
    onMove(moves[0]);
  };

  const handleSquareClick = (sq: string) => {
    if (!canInteract) return;
    const targets = targetMap[sq];
    if (targets && targets.length > 0) {
      triggerMoveList(targets);
      return;
    }
    if (isOwnPiece(sq)) {
      setSelectedSq((prev) => (prev === sq ? null : sq));
    } else {
      setSelectedSq(null);
    }
  };

  const handleDrop = (sq: string) => {
    if (!canInteract || !dragFrom) {
      setDragFrom(null);
      return;
    }
    const targets = targetMap[sq];
    if (targets && targets.length > 0) {
      triggerMoveList(targets);
    } else {
      setDragFrom(null);
    }
  };

  const promoColor = game?.player_color === "black" ? "b" : "w";

  return (
    <div className="board-shell">
      <div className="board-grid" role="grid" aria-label="Chess960 Board">
        {Array.from({ length: 8 }, (_, rIdx) => {
          const rank = flipped ? rIdx + 1 : 8 - rIdx;
          return Array.from({ length: 8 }, (_, fIdx) => {
            const fileIdx = flipped ? 7 - fIdx : fIdx;
            const sq = `${FILES[fileIdx]}${rank}`;
            const isLight = (fileIdx + rank) % 2 === 0;
            const piece = pieces[sq];
            const isLast = Boolean(game?.last_move && (game.last_move[0] === sq || game.last_move[1] === sq));
            const isSel = selectedSq === sq;
            const isChk = game?.check_square === sq;
            const targets = targetMap[sq];
            const draggable = isOwnPiece(sq);

            const classes = [
              "sq",
              isLight ? "sq-light" : "sq-dark",
              isLast ? "sq-last" : "",
              isSel ? "sq-selected" : "",
              isChk ? "sq-check" : "",
              draggable ? "sq-draggable" : "",
            ]
              .filter(Boolean)
              .join(" ");

            return (
              <div
                key={sq}
                className={classes}
                onClick={() => handleSquareClick(sq)}
                onDragOver={(e) => {
                  if (targets && targets.length > 0) e.preventDefault();
                }}
                onDrop={(e) => {
                  e.preventDefault();
                  handleDrop(sq);
                }}
              >
                {fIdx === 0 && <span className="coord coord-rank">{rank}</span>}
                {rIdx === 7 && <span className="coord coord-file">{FILES[fileIdx]}</span>}

                {piece && (
                  <div
                    className="piece-wrap"
                    draggable={draggable}
                    onDragStart={(e) => {
                      if (!draggable) {
                        e.preventDefault();
                        return;
                      }
                      e.dataTransfer.effectAllowed = "move";
                      e.dataTransfer.setData("text/plain", sq);
                      setDragFrom(sq);
                      setSelectedSq(sq);
                    }}
                    onDragEnd={() => setDragFrom(null)}
                  >
                    <PieceIcon code={piece} className="piece-svg" />
                  </div>
                )}

                {targets && targets.length > 0 && (
                  <>
                    {targets[0].is_castling && <span className="castle-badge">{targets[0].san}</span>}
                    <span className={piece ? "legal-ring" : "legal-dot"} />
                  </>
                )}
              </div>
            );
          });
        })}
      </div>

      {promoMoves.length > 0 && (
        <div className="modal-backdrop" onClick={() => setPromoMoves([])}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="modal-title">Promote pawn</div>
            <div className="promo-row">
              {(["q", "r", "b", "n"] as const).map((sym) => {
                const code = `${promoColor}${sym.toUpperCase()}` as PieceCode;
                return (
                  <button
                    key={sym}
                    type="button"
                    className="btn promo-btn"
                    onClick={() => {
                      const chosen = promoMoves.find((m) => m.promo === sym) ?? promoMoves[0];
                      setPromoMoves([]);
                      onMove(chosen);
                    }}
                  >
                    <PieceIcon code={code} className="promo-svg" />
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
