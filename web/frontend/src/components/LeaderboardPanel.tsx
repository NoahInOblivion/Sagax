import React, { useState } from "react";
import type { LeaderboardData } from "../types";

interface LeaderboardPanelProps {
  data: LeaderboardData | null;
}

const fmtPts = (pts: number) => (pts > 0 ? `+${pts}` : `${pts}`);
const ptsClass = (pts: number) => (pts > 0 ? "pts-pos" : pts < 0 ? "pts-neg" : "pts-zero");

export const LeaderboardPanel: React.FC<LeaderboardPanelProps> = ({ data }) => {
  const [tab, setTab] = useState<"standings" | "recent">("standings");

  return (
    <section className="panel">
      <div className="panel-header">
        <div className="tab-group" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={tab === "standings"}
            className={`tab-btn ${tab === "standings" ? "active" : ""}`}
            onClick={() => setTab("standings")}
          >
            Leaderboard
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "recent"}
            className={`tab-btn ${tab === "recent" ? "active" : ""}`}
            onClick={() => setTab("recent")}
          >
            Recent Games
          </button>
        </div>
        <span className="meta-label">+1 / +0.5 / -1</span>
      </div>

      {data?.me && (
        <div className="me-banner">
          <div>
            <strong>{data.me.display_name}</strong>
            <span className="me-rank">
              {data.me.rank ? ` · Rank #${data.me.rank}` : " · Unranked"}
            </span>
          </div>
          <div className={`me-score ${ptsClass(data.me.points)}`}>
            {fmtPts(data.me.points)} pts ({data.me.wins}W-{data.me.draws}D-{data.me.losses}L)
          </div>
        </div>
      )}

      {tab === "standings" ? (
        <div className="table-scroll">
          <table className="lb-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Player</th>
                <th className="num">Pts</th>
                <th className="num">W-D-L</th>
                <th className="num">Win%</th>
                <th className="num">Best</th>
              </tr>
            </thead>
            <tbody>
              {!data || data.standings.length === 0 ? (
                <tr>
                  <td colSpan={6} className="empty-cell">
                    No ranked games finished yet. Be the first!
                  </td>
                </tr>
              ) : (
                data.standings.map((row) => (
                  <tr key={row.handle} className={row.is_me ? "row-me" : ""}>
                    <td>{row.rank}</td>
                    <td className="player-cell">{row.display_name}</td>
                    <td className={`num ${ptsClass(row.points)}`}>{fmtPts(row.points)}</td>
                    <td className="num">
                      {row.wins}-{row.draws}-{row.losses}
                    </td>
                    <td className="num">{row.win_pct}%</td>
                    <td className="num">{row.best_win_plies ? `${row.best_win_plies}p` : "—"}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="recent-list">
          {!data || data.recent.length === 0 ? (
            <div className="empty-cell">Waiting for completed ranked games.</div>
          ) : (
            data.recent.map((g) => (
              <div key={g.id} className="recent-row">
                <div>
                  <strong>{g.display_name}</strong> vs Sagax
                  <div className="recent-sub">
                    #{g.position_id} · {g.player_color} · {g.termination} ({g.plies}p)
                  </div>
                </div>
                <span className={ptsClass(g.player_points)}>{fmtPts(g.player_points)}</span>
              </div>
            ))
          )}
        </div>
      )}
    </section>
  );
};
