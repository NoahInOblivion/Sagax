import type { BotMoveResult, GameRequest, GameState, LegalMove } from "./types";

async function post<T>(path: string, body: unknown): Promise<T> {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = (await response.json()) as T & { detail?: string };
  if (!response.ok) throw new Error(data.detail || `Request failed (${response.status})`);
  return data;
}

export const fetchState = (game: GameRequest) => post<GameState>("/api/game/state", game);
export const submitMove = (game: GameRequest, move: LegalMove) =>
  post<GameState>("/api/game/move", { ...game, uci: move.uci });
export const requestBotMove = (game: GameRequest, time_limit: number) =>
  post<BotMoveResult>("/api/game/bot-move", { ...game, time_limit });
