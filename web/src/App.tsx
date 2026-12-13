import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { NetworkView } from "./components/NetworkView";
import { QueueChart } from "./components/QueueChart";
import { RescoTable } from "./components/RescoTable";
import { ResultsTable } from "./components/ResultsTable";
import { connect, type DataSource } from "./lib/data";
import { clock, frameIndexAt, improvement, lastTime, totalQueue } from "./lib/replay";
import type { Geometry, Policy, PublishedResult, Replay } from "./lib/types";

const REPO = "https://github.com/imkarthiknr/JunctionIQ";
const COLOURS = ["#94a3b8", "#34d399"];
const SPEEDS = [1, 5, 15, 30, 60];
const DEMANDS = [
  { value: 0.6, label: "Light" },
  { value: 1.0, label: "Normal rush hour" },
  { value: 1.3, label: "Heavy" },
];

interface Choice {
  a: string;
  b: string;
  seed: number;
  scale: number;
}

function initialChoice(): Choice {
  const q = new URLSearchParams(window.location.search);
  return {
    a: q.get("a") ?? "fixed",
    b: q.get("b") ?? "dqn",
    seed: Number(q.get("day") ?? 1000),
    scale: Number(q.get("demand") ?? 1),
  };
}

export default function App() {
  const [source, setSource] = useState<DataSource | null>(null);
  const [geometry, setGeometry] = useState<Geometry | null>(null);
  const [results, setResults] = useState<PublishedResult[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [choice, setChoice] = useState<Choice>(initialChoice);
  const [draft, setDraft] = useState<Choice>(initialChoice);
  const [replays, setReplays] = useState<[Replay | null, Replay | null]>([null, null]);
  const [loading, setLoading] = useState(false);
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(15);
  // ?t=1800 opens the first day at that second (useful for links and screenshots).
  const startAt = useRef(Math.max(0, Number(new URLSearchParams(window.location.search).get("t")) || 0));

  // Connect to the API, or fall back to the bundled recordings.
  useEffect(() => {
    connect()
      .then(async (src) => {
        setSource(src);
        const [geo, res] = await Promise.all([src.geometry(), src.results()]);
        setGeometry(geo);
        setResults(res);
        if (src.seeds && !src.seeds.includes(choice.seed)) {
          const fixed = { ...choice, seed: src.seeds[0], scale: src.scales![0] };
          setChoice(fixed);
          setDraft(fixed);
        }
      })
      .catch((e: Error) => setError(e.message));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Load (or simulate) the two days being compared.
  useEffect(() => {
    if (!source) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    Promise.all([
      source.replay(choice.a, choice.seed, choice.scale),
      source.replay(choice.b, choice.seed, choice.scale),
    ])
      .then(([ra, rb]) => {
        if (cancelled) return;
        setReplays([ra, rb]);
        setTime(startAt.current);
        startAt.current = 0;
        setPlaying(true);
      })
      .catch((e: Error) => !cancelled && setError(e.message))
      .finally(() => !cancelled && setLoading(false));
    const q = new URLSearchParams({
      a: choice.a,
      b: choice.b,
      day: String(choice.seed),
      demand: String(choice.scale),
    });
    window.history.replaceState(null, "", `?${q}`);
    return () => {
      cancelled = true;
    };
  }, [source, choice]);

  const duration = Math.max(lastTime(replays[0]), lastTime(replays[1]));

  // Playback clock.
  const last = useRef<number | null>(null);
  useEffect(() => {
    if (!playing || !duration) {
      last.current = null;
      return;
    }
    let id = 0;
    const tick = (now: number) => {
      if (last.current !== null) {
        const dt = (now - last.current) / 1000;
        setTime((t) => {
          const next = t + dt * speed;
          if (next >= duration) {
            setPlaying(false);
            return duration;
          }
          return next;
        });
      }
      last.current = now;
      id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(id);
      last.current = null;
    };
  }, [playing, speed, duration]);

  const togglePlay = useCallback(() => {
    setPlaying((p) => {
      if (!p && time >= duration) setTime(0);
      return !p;
    });
  }, [time, duration]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.code === "Space" && !(e.target instanceof HTMLInputElement)) {
        e.preventDefault();
        togglePlay();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [togglePlay]);

  const policies = source?.policies ?? [];
  const label = (id: string) => policies.find((p) => p.id === id)?.label ?? id;

  const verdict = useMemo(() => {
    const [ra, rb] = replays;
    if (!ra || !rb) return null;
    const a = ra.metrics.mean_travel_time_s;
    const b = rb.metrics.mean_travel_time_s;
    const pct = improvement(b, a);
    return { a, b, pct };
  }, [replays]);

  const pick = (key: "a" | "b", value: string) => {
    const next = { ...choice, [key]: value };
    setDraft(next);
    setChoice(next);
  };

  return (
    <div className="app">
      <header className="top">
        <div className="brand">
          <TrafficLight />
          <div>
            <h1>JunctionIQ</h1>
            <p>Learning traffic signal control for city junctions</p>
          </div>
        </div>
        <nav>
          {source && (
            <span className={`badge ${source.mode}`}>
              {source.mode === "live" ? "Live simulation" : "Recorded demo"}
            </span>
          )}
          <a href={REPO} target="_blank" rel="noreferrer">
            GitHub
          </a>
        </nav>
      </header>

      <section className="intro">
        <h2>
          Four junctions in Kowdenahalli, Bengaluru, through one rush hour. Same vehicles, two
          ways of running the lights.
        </h2>
        <p>
          Pick any two controllers. To start with, the left runs the fixed-time plan a city would
          use, and the right a Double DQN agent that learned when to switch in the SUMO traffic
          simulator. Red vehicles are queued; the bubbles count the queue at each junction.
        </p>
      </section>

      {verdict && (
        <section className="verdict">
          <div>
            {verdict.pct === 0 ? (
              <span>
                About the same trip times on this day with{" "}
                <b style={{ color: COLOURS[1] }}>{label(choice.b)}</b>
              </span>
            ) : (
              <>
                <span className="big">{Math.abs(verdict.pct)}%</span>
                <span>
                  {verdict.pct > 0 ? "shorter" : "longer"} trips on this day with{" "}
                  <b style={{ color: COLOURS[1] }}>{label(choice.b)}</b>
                </span>
              </>
            )}
          </div>
          <div className="pair">
            <Metric colour={COLOURS[0]} label={label(choice.a)} value={verdict.a} />
            <Metric colour={COLOURS[1]} label={label(choice.b)} value={verdict.b} />
          </div>
        </section>
      )}

      <section className="controls">
        <button className="play" onClick={togglePlay} disabled={!duration}>
          {playing ? "Pause" : time >= duration && duration ? "Replay" : "Play"}
        </button>
        <input
          className="scrub"
          type="range"
          min={0}
          max={duration || 1}
          step={1}
          value={Math.min(time, duration)}
          onChange={(e) => setTime(Number(e.target.value))}
          aria-label="Time in the simulated day"
        />
        <span className="clock">
          {clock(time)} <small>/ {clock(duration)}</small>
        </span>
        <div className="speeds" role="group" aria-label="Playback speed">
          {SPEEDS.map((s) => (
            <button key={s} className={s === speed ? "on" : ""} onClick={() => setSpeed(s)}>
              {s}×
            </button>
          ))}
        </div>
        <div className="day">
          {source?.seeds ? (
            <label>
              Day
              <select
                value={choice.seed}
                onChange={(e) => {
                  const next = { ...choice, seed: Number(e.target.value) };
                  setDraft(next);
                  setChoice(next);
                }}
              >
                {source.seeds.map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
            </label>
          ) : (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                setChoice({ ...draft });
              }}
            >
              <label>
                Day
                <input
                  type="number"
                  min={0}
                  max={1000000}
                  value={draft.seed}
                  onChange={(e) => setDraft({ ...draft, seed: Number(e.target.value) })}
                />
              </label>
              <label>
                Traffic
                <select
                  value={draft.scale}
                  onChange={(e) => setDraft({ ...draft, scale: Number(e.target.value) })}
                >
                  {DEMANDS.map((d) => (
                    <option key={d.value} value={d.value}>
                      {d.label}
                    </option>
                  ))}
                </select>
              </label>
              <button type="submit" disabled={loading}>
                Simulate
              </button>
            </form>
          )}
        </div>
      </section>

      {error && <div className="error">Could not load the simulation: {error}</div>}

      <section className="panels">
        {(["a", "b"] as const).map((key, i) => (
          <Panel
            key={key}
            colour={COLOURS[i]}
            policies={policies}
            value={choice[key]}
            onChange={(v) => pick(key, v)}
            replay={replays[i]}
            geometry={geometry}
            time={time}
            loading={loading}
            live={source?.mode === "live"}
          />
        ))}
      </section>

      <section className="card">
        <div className="card-head">
          <h3>Vehicles queued at the four junctions</h3>
          <div className="legend">
            {(["a", "b"] as const).map((key, i) => (
              <span key={key}>
                <i style={{ background: COLOURS[i] }} />
                {label(choice[key])}
              </span>
            ))}
          </div>
        </div>
        <QueueChart
          series={replays.map((r, i) => ({ replay: r, colour: COLOURS[i] }))}
          time={time}
          duration={duration}
          onSeek={setTime}
        />
        <p className="hint">Click or drag on the chart to jump to a moment.</p>
      </section>

      {results && (
        <section className="card">
          <div className="card-head">
            <h3>Published evaluation</h3>
            <span className="muted">10 held-out days, mean ± standard deviation</span>
          </div>
          <ResultsTable rows={results} />
          <p className="hint">
            The learned controller cuts the average trip by about half against the best fixed-time
            plan. Max-pressure, a simple rule with a stability guarantee, is still about 8% better;
            beating it is the next milestone.
          </p>
        </section>
      )}

      <section className="card">
        <div className="card-head">
          <h3>RESCO benchmark</h3>
          <span className="muted">Average delay per vehicle (s), six real-world SUMO tasks</span>
        </div>
        <RescoTable />
        <p className="hint">
          One Double DQN per signal has the lowest delay on the three Cologne tasks and Ingolstadt
          single, though only just ahead of max-pressure on the Cologne corridor. On the Ingolstadt corridor and region it starves one side road: hundreds of cars
          wait to enter, unseen by the controller, so delay jumps. SUMO's actuated control, which
          serves every phase in turn, does far better there. RESCO's published numbers come from
          an older SUMO and different signal logic, so read them as a guide.
        </p>
      </section>

      <section className="how">
        <article>
          <h4>Simulation</h4>
          <p>
            The road network comes from OpenStreetMap, rebuilt for left-hand traffic in SUMO. Each
            day is a rush hour of about 1,800 cars, two-wheelers and trucks.
          </p>
        </article>
        <article>
          <h4>Safe signals</h4>
          <p>
            Controllers can only ask a junction to change. A change waits for 10 s of green and
            always shows a 3 s yellow.
          </p>
        </article>
        <article>
          <h4>Learning</h4>
          <p>
            Every 5 s the agent sees each approach's queue and the current phases, and picks the
            next green for all four junctions. Its reward is minus the queue.
          </p>
        </article>
        <article>
          <h4>Vision</h4>
          <p>
            YOLOX and ByteTrack count vehicles and queues in road video, the same kind of number
            the controller reads from the simulator.
          </p>
        </article>
      </section>

      <footer>
        <span>
          JunctionIQ {source ? `· ${source.mode === "live" ? "API" : "static"} mode` : ""} · MIT
          licence
        </span>
        <span>
          Map data © <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>{" "}
          (ODbL) · Simulated with <a href="https://eclipse.dev/sumo/">Eclipse SUMO</a>
        </span>
      </footer>
    </div>
  );
}

function Metric({ colour, label, value }: { colour: string; label: string; value: number }) {
  return (
    <div className="metric">
      <span className="dot" style={{ background: colour }} />
      <span className="metric-label">{label}</span>
      <b>{value.toFixed(0)} s</b>
      <small>mean trip</small>
    </div>
  );
}

interface PanelProps {
  colour: string;
  policies: Policy[];
  value: string;
  onChange: (value: string) => void;
  replay: Replay | null;
  geometry: Geometry | null;
  time: number;
  loading: boolean;
  live: boolean;
}

function Panel({
  colour,
  policies,
  value,
  onChange,
  replay,
  geometry,
  time,
  loading,
  live,
}: PanelProps) {
  const frame = replay ? replay.frames[frameIndexAt(replay.frames, time)] : undefined;
  return (
    <article className="panel" style={{ "--accent": colour } as React.CSSProperties}>
      <div className="panel-head">
        <span className="dot" style={{ background: colour }} />
        <select value={value} onChange={(e) => onChange(e.target.value)} aria-label="Controller">
          {policies.map((p) => (
            <option key={p.id} value={p.id}>
              {p.label}
            </option>
          ))}
        </select>
      </div>
      <div className="stats">
        <Stat label="On the road" value={frame?.n ?? 0} />
        <Stat label="Queued" value={totalQueue(frame)} warn={totalQueue(frame) > 40} />
        <Stat label="Arrived" value={frame?.a ?? 0} />
        <Stat label="Mean trip so far" value={frame?.tt ? `${frame.tt.toFixed(0)} s` : "–"} />
      </div>
      <div className="map">
        {geometry && <NetworkView geometry={geometry} replay={replay} time={time} accent={colour} />}
        {loading && (
          <div className="loading">
            {live ? "Simulating the day in SUMO…" : "Loading the recording…"}
          </div>
        )}
      </div>
    </article>
  );
}

function Stat({ label, value, warn }: { label: string; value: number | string; warn?: boolean }) {
  return (
    <div className={`stat${warn ? " warn" : ""}`}>
      <b>{value}</b>
      <span>{label}</span>
    </div>
  );
}

function TrafficLight() {
  return (
    <svg width="26" height="40" viewBox="0 0 26 40" aria-hidden="true">
      <rect x="1" y="1" width="24" height="38" rx="7" fill="#161b24" stroke="#2a3242" />
      <circle cx="13" cy="10" r="4.5" fill="#ff5d6c" />
      <circle cx="13" cy="20" r="4.5" fill="#ffc44d" opacity="0.35" />
      <circle cx="13" cy="30" r="4.5" fill="#34d399" />
    </svg>
  );
}
