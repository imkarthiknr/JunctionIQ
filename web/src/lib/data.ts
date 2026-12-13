/**
 * Where the dashboard gets its data.
 *
 * - Live: `junctioniq serve` is running, so any day and demand level can be simulated.
 * - Static: a folder written by `junctioniq export-demo` (for example on GitHub Pages),
 *   holding a few pre-recorded days.
 */
import type { Geometry, Manifest, Policy, PublishedResult, Replay } from "./types";

export interface DataSource {
  mode: "live" | "static";
  policies: Policy[];
  /** Days available; `null` means any day number can be simulated. */
  seeds: number[] | null;
  scales: number[] | null;
  geometry(): Promise<Geometry>;
  results(): Promise<PublishedResult[] | null>;
  replay(policy: string, seed: number, scale: number): Promise<Replay>;
}

async function getJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(url, { signal });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      detail = typeof body.detail === "string" ? body.detail : detail;
    } catch {
      /* not JSON */
    }
    throw new Error(`${url}: ${detail}`);
  }
  return (await response.json()) as T;
}

class LiveSource implements DataSource {
  mode = "live" as const;
  seeds = null;
  scales = null;
  constructor(
    private base: string,
    public policies: Policy[],
  ) {}

  geometry() {
    return getJson<Geometry>(`${this.base}/scenario`);
  }

  async results() {
    try {
      return await getJson<PublishedResult[]>(`${this.base}/results`);
    } catch {
      return null;
    }
  }

  replay(policy: string, seed: number, scale: number) {
    const query = new URLSearchParams({
      policy,
      seed: String(seed),
      scale: String(scale),
      every: "2",
    });
    return getJson<Replay>(`${this.base}/replay?${query}`);
  }
}

class StaticSource implements DataSource {
  mode = "static" as const;
  policies: Policy[];
  seeds: number[];
  scales: number[];
  constructor(
    private base: string,
    private manifest: Manifest,
  ) {
    this.policies = manifest.policies;
    this.seeds = manifest.seeds;
    this.scales = [manifest.scale];
  }

  geometry() {
    return getJson<Geometry>(`${this.base}/geometry.json`);
  }

  async results() {
    if (!this.manifest.results) return null;
    return getJson<PublishedResult[]>(`${this.base}/${this.manifest.results}`);
  }

  replay(policy: string, seed: number, scale: number) {
    const entry = this.manifest.replays.find(
      (r) => r.policy === policy && r.seed === seed && r.scale === scale,
    );
    if (!entry) return Promise.reject(new Error(`No recording of ${policy} on day ${seed}`));
    return getJson<Replay>(`${this.base}/${entry.file}`);
  }
}

/** Use the API when it answers, otherwise the bundled recordings. */
export async function connect(apiBase = "api", staticBase = "demo"): Promise<DataSource> {
  try {
    const signal = AbortSignal.timeout(2500);
    const health = await getJson<{ status: string }>(`${apiBase}/health`, signal);
    if (health.status === "ok") {
      const policies = await getJson<Policy[]>(`${apiBase}/policies`);
      return new LiveSource(apiBase, policies);
    }
  } catch {
    /* no API: fall through to the static recordings */
  }
  const manifest = await getJson<Manifest>(`${staticBase}/manifest.json`);
  return new StaticSource(staticBase, manifest);
}
