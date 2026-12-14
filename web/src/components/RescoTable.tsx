import resco from "../data/resco.json";

/** One cell: [mean, standard deviation], or a bare number for RESCO's published values. */
type Value = [number, number];

interface MapEntry {
  title: string;
  ours: Record<string, Record<string, Value>>;
  published: Record<string, Record<string, number>>;
}

interface Summary {
  meta: { maps: string[]; policies: string[]; train_seeds: number[]; published_source: string };
  maps: Record<string, MapEntry>;
}

const data = resco as unknown as Summary;

const OURS: [string, string][] = [
  ["fixed", "Fixed-time (RESCO's plans)"],
  ["actuated", "Actuated (SUMO, gap-based)"],
  ["max-pressure", "Max-pressure"],
  ["dqn", "Double DQN, one per signal (final policy)"],
  ["dqn-best-episode", "Double DQN, best training hour"],
];

/**
 * JunctionIQ's controllers on the six RESCO tasks, beside the learned controllers RESCO
 * published. Delay in seconds per vehicle; lower is better.
 */
export function RescoTable() {
  const maps = data.meta.maps;
  const published = Object.keys(data.maps[maps[0]].published);
  // the best of our own rows in each column, ignoring the best-training-hour row,
  // which is measured differently (it is RESCO's own way of reporting)
  const best = Object.fromEntries(
    maps.map((m) => {
      const values = OURS.filter(([k]) => k !== "dqn-best-episode")
        .map(([k]) => data.maps[m].ours[k]?.delay?.[0])
        .filter((v): v is number => v !== undefined);
      return [m, Math.min(...values)];
    }),
  );
  return (
    <div className="table-wrap">
      <table className="results resco">
        <thead>
          <tr>
            <th>Controller</th>
            {maps.map((m) => (
              <th key={m} className="num">
                {data.maps[m].title}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {OURS.filter(([k]) => data.maps[maps[0]].ours[k]).map(([k, label]) => (
            <tr key={k} className={k.startsWith("dqn") ? "ours" : undefined}>
              <td>{label}</td>
              {maps.map((m) => {
                const v = data.maps[m].ours[k]?.delay;
                return (
                  <td key={m} className="num">
                    {v ? v[0].toFixed(1) : ""}
                    {v && k !== "dqn-best-episode" && v[0] === best[m] && (
                      <span className="pill">best</span>
                    )}
                  </td>
                );
              })}
            </tr>
          ))}
          {published.map((alg) => (
            <tr key={alg} className="published">
              <td>{alg} (RESCO paper)</td>
              {maps.map((m) => (
                <td key={m} className="num">
                  {data.maps[m].published[alg].delay.toFixed(1)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
