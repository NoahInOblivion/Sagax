export type Variant =
  | "chess960"
  | "standard"
  | "threecheck"
  | "kingofthehill"
  | "atomic"
  | "crazyhouse"
  | "racingkings"
  | "antichess"
  | "horde";

export type Side = "white" | "black";
export type PieceCode = `${"w" | "b"}${"K" | "Q" | "R" | "B" | "N" | "P"}`;

export interface LegalMove {
  uci: string;
  san: string;
  from: string;
  to: string;
  visual_to: string;
  promotion: string | null;
  drop: string | null;
  is_capture: boolean;
  is_castling: boolean;
  castle_king_to: string | null;
  castle_rook_from: string | null;
  castle_rook_to: string | null;
}

export interface LastMove extends LegalMove {
  blast_squares: string[];
}

export interface GameRequest {
  variant: Variant;
  start_fen: string | null;
  moves: string[];
  position_id: number | null;
}

export interface GameState {
  variant: Variant;
  position_id: number | null;
  start_fen: string;
  fen: string;
  turn: Side;
  in_check: boolean;
  check_square: string | null;
  pieces: Record<string, PieceCode>;
  legal_moves: LegalMove[];
  legal_moves_by_square: Record<string, LegalMove[]>;
  pockets: Record<Side, Record<string, number>> | null;
  remaining_checks: Record<Side, number> | null;
  captured_material: {
    by_white: string[];
    by_black: string[];
    white_value: number;
    black_value: number;
    diff: number;
  };
  eval_cp: number;
  game_over: boolean;
  result: string;
  termination: string | null;
  pgn: string;
  san_history: string[];
  last_move: LastMove | null;
  ply: number;
}

export interface BotMoveResult {
  move_uci: string;
  move_san: string;
  think_ms: number;
  state: GameState;
}
