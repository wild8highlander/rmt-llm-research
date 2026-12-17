/**
 * Deep links — the whole bench state fits into the URL.
 *
 * Every slider, the bench itself, the seed and the free/circular
 * parameters are encoded into a compact query string, so any state of the
 * laboratory can be shared as a link and restored exactly. The URL is kept
 * in sync while you explore, which also makes the browser history a
 * replay of the session.
 *
 * The keys are short on purpose: a shared link should stay readable in a
 * chat window.
 */

import type { Ensemble } from "./rmt/engine";
import { BENCH_LIST, type Bench } from "./rmt/presets";

export type ShareState = {
  bench?: Bench;
  n?: number;
  q?: number;
  sigma2?: number;
  phi?: number;
  phi2?: number;
  ensemble?: Ensemble;
  nu?: number;
  seed?: number;
  dysonN?: number;
  beta?: 1 | 2 | 4;
  hnN?: number;
  gamma?: number;
  delta?: number;
  mu?: number;
  caputoBeta?: number;
  thetaB?: number;
  tokens?: number;
  tempK?: number;
  memoryChar?: string;
  memoryGain?: number;
  probeSeed?: number;
  freeQ?: number;
  freeSigma2?: number;
  freeLambda?: number;
  circN?: number;
  circSamples?: number;
  circBeta?: 1 | 2 | 4;
  circSeed?: number;
};

/** Numeric state: alias in the URL, key in the store. */
const NUMERIC_KEYS = {
  n: "n",
  q: "q",
  sigma2: "s2",
  phi: "ph",
  phi2: "ph2",
  nu: "nu",
  seed: "sd",
  dysonN: "dn",
  beta: "b",
  hnN: "hn",
  gamma: "gm",
  delta: "dl",
  mu: "mu",
  caputoBeta: "cb",
  thetaB: "tb",
  tokens: "tk",
  tempK: "tp",
  memoryGain: "mg",
  probeSeed: "ps",
  freeQ: "fq",
  freeSigma2: "fs",
  freeLambda: "fl",
  circN: "cn",
  circSamples: "cs",
  circBeta: "cbe",
  circSeed: "cse",
} as const;

/** Textual state: alias in the URL, key in the store. */
const TEXT_KEYS = {
  bench: "bch",
  ensemble: "ens",
  memoryChar: "mc",
} as const;

const BETA_VALUES = [1, 2, 4];
const ENSEMBLES = ["gaussian", "student"];

/** Encode the state into a query string (without the leading question mark). */
export function encodeShare(state: ShareState): string {
  const params = new URLSearchParams();
  const bag = state as unknown as Record<string, unknown>;
  for (const [key, alias] of Object.entries(NUMERIC_KEYS)) {
    const value = bag[key];
    if (typeof value === "number" && Number.isFinite(value)) params.set(alias, String(value));
  }
  for (const [key, alias] of Object.entries(TEXT_KEYS)) {
    const value = bag[key];
    if (typeof value === "string" && value.length > 0) params.set(alias, value);
  }
  return params.toString();
}

/** Decode a query string back into a partial bench state. */
export function decodeShare(params: URLSearchParams): ShareState {
  const out: Record<string, unknown> = {};
  for (const [key, alias] of Object.entries(NUMERIC_KEYS)) {
    const raw = params.get(alias);
    if (raw === null || raw.length === 0) continue;
    const value = Number(raw);
    if (Number.isFinite(value)) out[key] = value;
  }
  for (const [key, alias] of Object.entries(TEXT_KEYS)) {
    const raw = params.get(alias);
    if (raw !== null && raw.length > 0) out[key] = raw;
  }

  // Keep only values the benches actually understand.
  if (typeof out.bench === "string" && !BENCH_LIST.some((item) => item.id === out.bench)) delete out.bench;
  if (typeof out.ensemble === "string" && !ENSEMBLES.includes(out.ensemble)) delete out.ensemble;
  if (!BETA_VALUES.includes(out.beta as number)) delete out.beta;
  if (!BETA_VALUES.includes(out.circBeta as number)) delete out.circBeta;

  return out as ShareState;
}

/** The absolute URL of the current state, ready to be pasted. */
export function shareUrl(state: ShareState): string {
  const search = encodeShare(state);
  const base = window.location.origin + window.location.pathname;
  return search ? base + "?" + search : base;
}
