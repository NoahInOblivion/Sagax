import type { Variant } from "./types";

export const VARIANT_RULES: Record<Variant, { goal: string; rules: string; tip: string }> = {
  standard: {
    goal: "Checkmate your opponent's king.",
    rules: "Use the usual chess moves, check, castling, en passant, promotion, and draw rules.",
    tip: "Protect your king, develop your pieces, and look for forcing checks and captures.",
  },
  chess960: {
    goal: "Checkmate your opponent's king, as in standard chess.",
    rules: "The back-rank pieces start in one of 960 legal arrangements. Bishops start on opposite colors and the king starts between the rooks. Castling finishes with the king on c- or g-file and the rook beside it on d- or f-file.",
    tip: "#518 is the standard setup. To castle, move the king onto its rook or onto its usual c/g destination square.",
  },
  threecheck: {
    goal: "Checkmate the king, or be the first player to give three checks.",
    rules: "Standard chess rules apply. Each player's remaining checks are shown above and below the board.",
    tip: "Checks count even when they do not lead to checkmate. Keep track of how many checks each side has left.",
  },
  kingofthehill: {
    goal: "Checkmate your opponent, or move your king onto d4, e4, d5, or e5 to win immediately.",
    rules: "Pieces follow standard chess rules. The king must still move legally and cannot move into check.",
    tip: "Balance king safety with a route toward the four center squares.",
  },
  atomic: {
    goal: "Win by exploding the opposing king or checkmating it.",
    rules: "Every capture explodes: the capturing piece, captured piece, and adjacent non-pawns are removed. Pawns next to the blast survive.",
    tip: "Check every piece near a capture square, including your own king. Kings can stand next to each other when no capture can explode them.",
  },
  crazyhouse: {
    goal: "Checkmate your opponent's king.",
    rules: "Standard chess rules apply, but captured pieces change sides and enter your pocket. On your turn, drop a pocket piece onto an empty square; pawns cannot be dropped on the first or eighth rank.",
    tip: "Select a piece in your pocket, then click a legal destination. Captured promoted pieces return to the pocket as pawns.",
  },
  racingkings: {
    goal: "Race your king to the eighth rank before your opponent.",
    rules: "Pieces move and capture normally, but no move may give check. If White reaches the eighth rank first and Black still has a legal route, Black gets one reply; if both kings arrive, the game is a draw.",
    tip: "Clear a path for your king while blocking your opponent's route. Checks are illegal for both sides.",
  },
  antichess: {
    goal: "Lose all your pieces, or reach a position where you have no legal moves.",
    rules: "Captures are compulsory whenever one is available. Kings are ordinary pieces: they can be captured, and there is no check or checkmate.",
    tip: "Offer captures to your opponent and plan how to get rid of your last pieces.",
  },
  horde: {
    goal: "White wins by checkmating Black. Black wins by capturing every White piece.",
    rules: "White starts with a large group of pawns and no king. Black starts with a standard army and king. Normal chess movement and check rules apply to Black's king.",
    tip: "As White, use the pawn mass to advance and contain Black. As Black, trade safely and work toward clearing the board.",
  },
};
