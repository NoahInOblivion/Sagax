export type PieceColor = "w" | "b";
export type PieceCode =
  | "wK" | "wQ" | "wR" | "wB" | "wN" | "wP"
  | "bK" | "bQ" | "bR" | "bB" | "bN" | "bP";

export interface LegalMove {
  uci: string;
  san: string;
  from: string;
  to: string;
  promo: "q" | "r" | "b" | "n" | null;
  is_capture: boolean;
  is_castling: boolean;
  castle_dest: string | null;
}

export interface AuthSession {
  handle: string;
  display_name: string;
  token: string;
}

export interface StandingEntry {
  rank: number | null;
  handle: string;
  display_name: string;
  points: number;
  games: number;
  wins: number;
  draws: number;
  losses: number;
  win_pct: number;
  best_win_plies: number | null;
  is_me: boolean;
}

export interface RecentGame {
  id: string;
  display_name: string;
  position_id: number;
  player_color: "white" | "black";
  result: string;
  termination: string;
  player_points: number;
  plies: number;
  created_at: number;
}

export interface LeaderboardData {
  standings: StandingEntry[];
  me: StandingEntry | null;
  recent: RecentGame[];
}

export interface GameState {
  game_id: string;
  pieces: Record<string, PieceCode>;
  turn: "white" | "black";
  player_color: "white" | "black";
  position_id: number;
  is_chess960: boolean;
  time_limit: number;
  ranked: boolean;
  ply: number;
  game_over: boolean;
  result: string;
  status: string;
  player_points: number | null;
  last_move: [string, string] | null;
  check_square: string | null;
  legal_moves: LegalMove[];
  history: string[];
  last_bot_time: number | null;
  captured: {
    by_white: PieceCode[];
    by_black: PieceCode[];
  };
  pgn: string;
  leaderboard?: LeaderboardData;
}
