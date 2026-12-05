import type { AuthSession, GameState, LeaderboardData } from "./types";

export interface ApiResult<T> {
  ok: boolean;
  status: number;
  data: T & { error?: string };
}

async function request<T>(url: string, init?: RequestInit): Promise<ApiResult<T>> {
  const res = await fetch(url, init);
  const data = (await res.json()) as T & { error?: string };
  return { ok: res.ok, status: res.status, data };
}

export function postJson<T>(url: string, body: unknown): Promise<ApiResult<T>> {
  return request<T>(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export function getLeaderboard(handle?: string): Promise<ApiResult<LeaderboardData>> {
  const q = handle ? `?handle=${encodeURIComponent(handle)}` : "";
  return request<LeaderboardData>(`/api/leaderboard${q}`);
}

export function authPlayer(handle: string, passcode: string) {
  return postJson<AuthSession & { is_new: boolean; leaderboard: LeaderboardData }>("/api/auth", {
    handle,
    passcode,
  });
}

export function startNewGame(params: {
  token: string | null;
  ranked: boolean;
  position_id: number;
  color: "random" | "white" | "black";
  time_limit: number;
}) {
  return postJson<GameState>("/api/new_game", params);
}

export function playMove(game_id: string, uci: string) {
  return postJson<GameState>("/api/move", { game_id, uci });
}

export function resignGame(game_id: string) {
  return postJson<GameState>("/api/resign", { game_id });
}

export function undoMove(game_id: string) {
  return postJson<GameState>("/api/undo", { game_id });
}
