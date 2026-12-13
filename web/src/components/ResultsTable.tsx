import type { PublishedResult } from "../lib/types";

interface Props {
  rows: PublishedResult[];
}

/** The published evaluation: every controller on the same 10 held-out days. */
export function ResultsTable({ rows }: Props) {
  const worst = Math.max(...rows.map((r) => r.mean_travel_time_s.mean));
  const best = Math.min(...rows.map((r) => r.mean_travel_time_s.mean));
  return (
    <div className="table-wrap">
      <table className="results">
        <thead>
          <tr>
            <th>Controller</th>
            <th className="bar-col">Mean trip time</th>
            <th className="num">Stopped</th>
            <th className="num">Queue</th>
            <th className="num">Max queue</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const ours = r.label.includes("DQN");
            const top = r.mean_travel_time_s.mean === best;
            return (
              <tr key={r.label} className={ours ? "ours" : undefined}>
                <td>
                  {r.label}
                  {top && <span className="pill">best</span>}
                </td>
                <td className="bar-col">
                  <div className="bar">
                    <span style={{ width: `${(r.mean_travel_time_s.mean / worst) * 100}%` }} />
                    <em>
                      {r.mean_travel_time_s.mean.toFixed(0)} s
                      <small> ± {r.mean_travel_time_s.std.toFixed(0)}</small>
                    </em>
                  </div>
                </td>
                <td className="num">{r.mean_stopped_time_s.mean.toFixed(0)} s</td>
                <td className="num">{r.mean_junction_queue.mean.toFixed(1)}</td>
                <td className="num">{r.max_junction_queue.mean.toFixed(0)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
