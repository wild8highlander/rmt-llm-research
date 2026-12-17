/**
 * Spectral engine for the RMT laboratory.
 *
 * Marchenko–Pastur and the Baik–Ben Arous–Péché transition are computed,
 * then checked against a Jacobi diagonalization of a real sample covariance.
 * Nothing in the readout is a canned eigenvalue.
 *
 * `bbpLambda` is the classical, continuous BBP branch: it returns exactly
 * the bulk edge at θ=√q. The repository's pre-correction branch
 * σ²(1+θ²/q) was discontinuous there; it survives as `repoBbpLambda` for
 * comparison only, and the ledger prints both side by side.
 */

export const GAMMA_1 = 14.134725;
export const THETA_B_DEG = 7.07;
export const KB = 1.380649e-23;
export const TW_MEAN_F2 = -1.7711;
export const TW_VAR_F2 = 0.8132;

const TW_F2: ReadonlyArray<readonly [number, number]> = [
  [-5, 0.00000013],
  [-4.5, 0.00000159],
  [-4, 0.0000161],
  [-3.5, 0.000131],
  [-3, 0.000777],
  [-2.5, 0.00343],
  [-2, 0.0117],
  [-1.5, 0.0317],
  [-1, 0.0697],
  [-0.5, 0.127],
  [0, 0.204],
  [0.5, 0.293],
  [1, 0.387],
  [1.5, 0.477],
  [2, 0.555],
  [2.5, 0.618],
  [3, 0.668],
  [3.5, 0.707],
  [4, 0.737],
  [4.5, 0.76],
  [5, 0.778],
];

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function gaussian(rng: () => number): number {
  const u = Math.max(rng(), 1e-12);
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function marsagliaGamma(rng: () => number, shape: number): number {
  if (shape < 1) {
    return marsagliaGamma(rng, shape + 1) * Math.pow(rng(), 1 / shape);
  }
  const d = shape - 1 / 3;
  const c = 1 / Math.sqrt(9 * d);
  for (;;) {
    let x = 0;
    let v = 0;
    do {
      x = gaussian(rng);
      v = 1 + c * x;
    } while (v <= 0);
    v = v * v * v;
    const u = rng();
    if (u < 1 - 0.0331 * x * x * x * x) return d * v;
    if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
  }
}

/** Unit-variance Student-t (requires ν > 2). */
export function studentUnit(rng: () => number, nu: number): number {
  const z = gaussian(rng);
  const chi2 = marsagliaGamma(rng, nu / 2) * 2;
  return (z / Math.sqrt(chi2 / nu)) * Math.sqrt((nu - 2) / nu);
}

export function clamp(x: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, x));
}

export function mpBounds(q: number, sigma2 = 1): [number, number] {
  const s = Math.sqrt(q);
  return [sigma2 * (1 - s) * (1 - s), sigma2 * (1 + s) * (1 + s)];
}

export function mpDensity(lam: number, q: number, sigma2 = 1): number {
  if (!(lam > 0) || !(q > 0) || !(q <= 1) || !(sigma2 > 0)) return 0;
  const [lo, hi] = mpBounds(q, sigma2);
  if (lam <= lo || lam >= hi) return 0;
  return (
    Math.sqrt((hi - lam) * (lam - lo)) / (2 * Math.PI * sigma2 * lam * q)
  );
}

export function mpIntegral(q: number, sigma2 = 1, points = 2000): number {
  const [lo, hi] = mpBounds(q, sigma2);
  const eps = (hi - lo) * 1e-6;
  let acc = 0;
  const n = points;
  let prev = mpDensity(lo + eps, q, sigma2);
  const dx = (hi - lo - 2 * eps) / n;
  for (let i = 1; i <= n; i++) {
    const y = mpDensity(lo + eps + i * dx, q, sigma2);
    acc += (prev + y) * 0.5 * dx;
    prev = y;
  }
  return acc;
}

const cdfCache = new Map<string, { grid: Float64Array; cum: Float64Array; lo: number; hi: number }>();

function mpCdfTable(q: number, sigma2: number) {
  const key = `${q.toFixed(6)}|${sigma2.toFixed(6)}`;
  const hit = cdfCache.get(key);
  if (hit) return hit;
  const [lo, hi] = mpBounds(q, sigma2);
  const n = 1200;
  const eps = (hi - lo) * 1e-5;
  const grid = new Float64Array(n);
  const cum = new Float64Array(n);
  let acc = 0;
  let prevX = lo + eps;
  let prevY = mpDensity(prevX, q, sigma2);
  for (let i = 0; i < n; i++) {
    const x = lo + eps + ((hi - lo - 2 * eps) * (i + 1)) / n;
    const y = mpDensity(x, q, sigma2);
    acc += (prevY + y) * 0.5 * (x - prevX);
    grid[i] = x;
    cum[i] = acc;
    prevX = x;
    prevY = y;
  }
  const table = { grid, cum, lo, hi };
  cdfCache.set(key, table);
  return table;
}

export function mpCdf(lam: number, q: number, sigma2 = 1): number {
  const table = mpCdfTable(q, sigma2);
  if (lam <= table.lo) return 0;
  if (lam >= table.hi) return 1;
  const g = table.grid;
  let lo = 0;
  let hi = g.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (g[mid] < lam) lo = mid + 1;
    else hi = mid;
  }
  if (lo === 0) return table.cum[0];
  const x0 = g[lo - 1];
  const x1 = g[lo];
  const y0 = table.cum[lo - 1];
  const y1 = table.cum[lo];
  const t = (lam - x0) / (x1 - x0);
  return y0 + t * (y1 - y0);
}

/** Classical BBP. ϕ = ℓ / σ² for Σ = σ² I + ℓ vvᵀ. Continuous at ϕ = √q. */
export function bbpLambda(phi: number, q: number, sigma2 = 1): number {
  const [_, lamPlus] = mpBounds(q, sigma2);
  if (phi <= Math.sqrt(q)) return lamPlus;
  return sigma2 * (1 + phi) * (1 + q / phi);
}

/** The pre-correction repository branch σ²(1+θ²/q) — comparison ledger only. */
export function repoBbpLambda(theta: number, q: number, sigma2 = 1): number {
  const [_, lamPlus] = mpBounds(q, sigma2);
  if (theta <= Math.sqrt(q)) return lamPlus;
  return sigma2 * (1 + (theta * theta) / q);
}

export function nCrit(thetaBDeg = THETA_B_DEG, gamma1 = GAMMA_1): number {
  return gamma1 / ((thetaBDeg * Math.PI) / 180);
}

export function caputoCollapse(mu: number, beta: number, c = 1): number {
  return c * Math.pow(mu, -1 / beta);
}

export function landauerJoules(bits: number, tempK: number): number {
  return bits * KB * tempK * Math.LN2;
}

export function tracyWidomF2(s: number): number {
  if (s <= TW_F2[0][0]) return TW_F2[0][1];
  const last = TW_F2[TW_F2.length - 1];
  if (s >= last[0]) return Math.min(0.999, last[1] + (s - last[0]) * 0.01);
  for (let i = 0; i < TW_F2.length - 1; i++) {
    const [s1, f1] = TW_F2[i];
    const [s2, f2] = TW_F2[i + 1];
    if (s >= s1 && s <= s2) return f1 + ((s - s1) / (s2 - s1)) * (f2 - f1);
  }
  return last[1];
}

/**
 * Johnstone (2001) centering for the largest eigenvalue of a real Wishart,
 * rescaled to M = XXᵀ / T with entry variance σ². Law is Tracy–Widom F₁,
 * not the repository's F₂ table.
 */
export function johnstoneEdge(n: number, t: number, sigma2: number): { mu: number; sigma: number } {
  const a = Math.sqrt(Math.max(t - 1, 1));
  const b = Math.sqrt(n);
  const muW = (a + b) * (a + b);
  const sigmaW = (a + b) * Math.pow(1 / a + 1 / b, 1 / 3);
  return { mu: (sigma2 / t) * muW, sigma: (sigma2 / t) * sigmaW };
}

export function jacobiEigenvalues(matrix: Float64Array, n: number): Float64Array {
  const A = matrix.slice();
  const scale = (() => {
    let s = 0;
    for (let i = 0; i < n; i++) s += Math.abs(A[i * n + i]);
    return Math.max(1, s / n);
  })();
  for (let sweep = 0; sweep < 48; sweep++) {
    let maxOff = 0;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = A[p * n + q];
        const mag = Math.abs(apq);
        if (mag > maxOff) maxOff = mag;
        if (mag < 1e-15 * scale) continue;
        const app = A[p * n + p];
        const aqq = A[q * n + q];
        const theta = (aqq - app) / (2 * apq);
        const sign = theta >= 0 ? 1 : -1;
        const t =
          Math.abs(theta) > 1e12
            ? 1 / (2 * theta)
            : sign / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;
        A[p * n + p] = app - t * apq;
        A[q * n + q] = aqq + t * apq;
        A[p * n + q] = 0;
        A[q * n + p] = 0;
        for (let k = 0; k < n; k++) {
          if (k === p || k === q) continue;
          const aik = A[p * n + k];
          const aqk = A[q * n + k];
          const np = c * aik - s * aqk;
          const nq = s * aik + c * aqk;
          A[p * n + k] = np;
          A[k * n + p] = np;
          A[q * n + k] = nq;
          A[k * n + q] = nq;
        }
      }
    }
    if (maxOff < 1e-12 * scale) break;
  }
  const vals = new Float64Array(n);
  for (let i = 0; i < n; i++) vals[i] = A[i * n + i];
  vals.sort();
  return vals;
}

export function participationRatio(v: Float64Array): number {
  let s4 = 0;
  for (let i = 0; i < v.length; i++) {
    const a = v[i] * v[i];
    s4 += a * a;
  }
  return s4 > 0 ? 1 / s4 : 0;
}

export function topEigenpair(C: Float64Array, n: number, rng: () => number): { lambda: number; vector: Float64Array } {
  const v = new Float64Array(n);
  let norm = 0;
  for (let i = 0; i < n; i++) {
    v[i] = gaussian(rng);
    norm += v[i] * v[i];
  }
  norm = Math.sqrt(norm);
  for (let i = 0; i < n; i++) v[i] /= norm;
  const w = new Float64Array(n);
  for (let iter = 0; iter < 48; iter++) {
    w.fill(0);
    for (let i = 0; i < n; i++) {
      let s = 0;
      const row = i * n;
      for (let k = 0; k < n; k++) s += C[row + k] * v[k];
      w[i] = s;
    }
    let n2 = 0;
    for (let i = 0; i < n; i++) n2 += w[i] * w[i];
    n2 = Math.sqrt(n2) || 1;
    for (let i = 0; i < n; i++) v[i] = w[i] / n2;
  }
  let lam = 0;
  for (let i = 0; i < n; i++) {
    let s = 0;
    const row = i * n;
    for (let k = 0; k < n; k++) s += C[row + k] * v[k];
    lam += v[i] * s;
  }
  return { lambda: lam, vector: v };
}

export type Ensemble = "gaussian" | "student";

export type WishartInput = {
  n: number;
  q: number;
  sigma2: number;
  phi: number;
  phi2: number;
  ensemble: Ensemble;
  nu: number;
  seed: number;
};

export type WishartMeasure = {
  evals: number[];
  n: number;
  t: number;
  q: number;
  sigma2: number;
  phi: number;
  phi2: number;
  ensemble: Ensemble;
  lambdaMin: number;
  lambdaMax: number;
  lambdaPlus: number;
  lambdaMinus: number;
  lambdaTheory: number;
  lambdaTheory2: number;
  repoTheory: number;
  gapMeasured: number;
  ksAll: number;
  insideBulk: number;
  entropy: number;
  participation: number;
  regime: "bulk" | "critical" | "spike";
  edgeS: number | null;
  twF2: number | null;
  elapsedMs: number;
};

function ksOf(sorted: number[], q: number, sigma2: number): number {
  const n = sorted.length;
  if (n === 0) return 0;
  let max = 0;
  for (let i = 0; i < n; i++) {
    const F = mpCdf(sorted[i], q, sigma2);
    max = Math.max(max, Math.abs((i + 1) / n - F), Math.abs(i / n - F));
  }
  return max;
}

export function spectralEntropy(evals: number[]): number {
  let total = 0;
  for (const e of evals) if (e > 0) total += e;
  if (total <= 0) return 0;
  let s = 0;
  for (const e of evals) {
    if (e <= 0) continue;
    const p = e / total;
    s -= p * Math.log(p);
  }
  return s;
}

export function measureWishart(input: WishartInput): WishartMeasure {
  const t0 = performance.now();
  const n = Math.round(input.n);
  const q = clamp(input.q, 0.05, 0.98);
  const t = Math.max(n + 1, Math.round(n / q));
  const qEff = n / t;
  const sigma2 = input.sigma2;
  const rng = mulberry32(input.seed >>> 0);
  const X = new Float64Array(n * t);
  const spikes = [Math.max(0, input.phi), Math.max(0, input.phi2)];
  for (let i = 0; i < n; i++) {
    const phi = i < spikes.length ? spikes[i] : 0;
    const scale = Math.sqrt(sigma2 * (1 + phi));
    for (let j = 0; j < t; j++) {
      const z = input.ensemble === "student" ? studentUnit(rng, input.nu) : gaussian(rng);
      X[i * t + j] = scale * z;
    }
  }
  const C = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let k = i; k < n; k++) {
      let s = 0;
      const ri = i * t;
      const rk = k * t;
      for (let j = 0; j < t; j++) s += X[ri + j] * X[rk + j];
      s /= t;
      C[i * n + k] = s;
      C[k * n + i] = s;
    }
  }
  const evalsArr = jacobiEigenvalues(C, n);
  const evals = Array.from(evalsArr);
  const lambdaMax = evals[n - 1];
  const lambdaMin = evals[0];
  const [lambdaMinus, lambdaPlus] = mpBounds(qEff, sigma2);
  const th1 = bbpLambda(spikes[0], qEff, sigma2);
  const th2 = bbpLambda(spikes[1], qEff, sigma2);
  const lambdaTheory = Math.max(th1, th2);
  const lambdaTheory2 = Math.min(th1, th2);
  const top = topEigenpair(C, n, mulberry32((input.seed + 17) >>> 0));
  const phiStar = Math.max(spikes[0], spikes[1]);
  const phiC = Math.sqrt(qEff);
  let regime: WishartMeasure["regime"] = "bulk";
  if (phiStar > phiC * 1.08) regime = "spike";
  else if (phiStar > phiC * 0.92 && phiStar > 0) regime = "critical";
  const spiked = phiStar > phiC;
  const edge = johnstoneEdge(n, t, sigma2);
  const edgeS = spiked ? null : (lambdaMax - edge.mu) / edge.sigma;
  const inside = evals.filter((e) => e >= lambdaMinus * 0.98 && e <= lambdaPlus * 1.02).length / n;
  return {
    evals,
    n,
    t,
    q: qEff,
    sigma2,
    phi: spikes[0],
    phi2: spikes[1],
    ensemble: input.ensemble,
    lambdaMin,
    lambdaMax,
    lambdaPlus,
    lambdaMinus,
    lambdaTheory,
    lambdaTheory2,
    repoTheory: repoBbpLambda(phiStar, qEff, sigma2),
    gapMeasured: lambdaMax - lambdaPlus,
    ksAll: ksOf(evals, qEff, sigma2),
    insideBulk: inside,
    entropy: spectralEntropy(evals),
    participation: participationRatio(top.vector),
    regime,
    edgeS,
    twF2: edgeS == null ? null : tracyWidomF2(edgeS),
    elapsedMs: performance.now() - t0,
  };
}

export type HistBin = { x: number; density: number; theory: number; lo: number; hi: number };

export function histogram(evals: number[], q: number, sigma2: number, bins = 28): HistBin[] {
  if (evals.length === 0) return [];
  const [loB, hiB] = mpBounds(q, sigma2);
  const lo = Math.min(0, evals[0], loB);
  const hi = Math.max(evals[evals.length - 1], hiB) * 1.04;
  const width = (hi - lo) / bins || 1;
  const counts = new Array<number>(bins).fill(0);
  for (const e of evals) {
    let idx = Math.floor((e - lo) / width);
    if (idx < 0) idx = 0;
    if (idx >= bins) idx = bins - 1;
    counts[idx] += 1;
  }
  return counts.map((c, i) => {
    const a = lo + i * width;
    const b = a + width;
    const mid = (a + b) / 2;
    return {
      x: mid,
      lo: a,
      hi: b,
      density: c / (evals.length * width),
      theory: mpDensity(mid, q, sigma2),
    };
  });
}

export type HnPoint = { re: number; im: number };

/** Analytic Hatano–Nelson spectrum. Open chain is similar to a symmetric hop. */
export function hatanoNelson(n: number, gamma: number, boundary: "periodic" | "open"): HnPoint[] {
  const pts: HnPoint[] = [];
  if (boundary === "periodic") {
    for (let j = 0; j < n; j++) {
      const k = (2 * Math.PI * j) / n;
      pts.push({
        re: 2 * Math.cosh(gamma) * Math.cos(k),
        im: 2 * Math.sinh(gamma) * Math.sin(k),
      });
    }
  } else {
    for (let j = 1; j <= n; j++) {
      pts.push({ re: 2 * Math.cos((Math.PI * j) / (n + 1)), im: 0 });
    }
  }
  return pts;
}

/** Winding of h(k) = e^γ e^{ik} + e^{-γ} e^{-ik} + δ around 0. */
export function hatanoWinding(gamma: number, delta: number, samples = 720): number {
  let prev = 0;
  let total = 0;
  for (let i = 0; i <= samples; i++) {
    const k = (2 * Math.PI * i) / samples;
    const re = 2 * Math.cosh(gamma) * Math.cos(k) + delta;
    const im = 2 * Math.sinh(gamma) * Math.sin(k);
    const ang = Math.atan2(im, re);
    if (i > 0) {
      let d = ang - prev;
      if (d > Math.PI) d -= 2 * Math.PI;
      if (d < -Math.PI) d += 2 * Math.PI;
      total += d;
    }
    prev = ang;
  }
  return Math.round(total / (2 * Math.PI));
}

export function repoWinding(nRatio: number): 0 | 1 {
  return nRatio > 1 ? 1 : 0;
}

export type DysonState = { x: Float64Array };

export function dysonInit(n: number, seed: number): Float64Array {
  const rng = mulberry32(seed);
  const x = new Float64Array(n);
  for (let i = 0; i < n; i++) x[i] = -1.6 + (3.2 * i) / Math.max(1, n - 1) + 0.02 * gaussian(rng);
  x.sort();
  return x;
}

/** One Euler–Maruyama step of DBM with quadratic confinement, repulsion β/(2N). */
export function dysonStep(x: Float64Array, beta: number, dt: number, rng: () => number): void {
  const n = x.length;
  const drift = new Float64Array(n);
  const eps = 1e-4;
  for (let i = 0; i < n; i++) {
    let f = -x[i];
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      const d = x[i] - x[j];
      f += (beta / (2 * n)) * (d / (d * d + eps));
    }
    drift[i] = f;
  }
  const noise = Math.sqrt((2 / n) * dt);
  for (let i = 0; i < n; i++) x[i] += clamp(drift[i], -40, 40) * dt + noise * gaussian(rng);
}

export function selfTest(): { jacobiOk: boolean; mpIntegral: number; bbpContinuous: boolean; powerAgrees: boolean } {
  const A = new Float64Array([2, 1, 1, 2]);
  const ev = jacobiEigenvalues(A, 2);
  const jacobiOk = Math.abs(ev[0] - 1) < 1e-8 && Math.abs(ev[1] - 3) < 1e-8;
  const mpI = mpIntegral(0.5, 1);
  const q = 0.36;
  const phiC = Math.sqrt(q);
  const at = bbpLambda(phiC, q, 1);
  const edge = mpBounds(q, 1)[1];
  const bbpContinuous = Math.abs(at - edge) < 1e-9;
  const C = new Float64Array([4, 0, 0, 0, 1, 0, 0, 0, 0.2]);
  const vals = jacobiEigenvalues(C, 3);
  const top = topEigenpair(C, 3, mulberry32(1));
  const powerAgrees = Math.abs(top.lambda - vals[2]) < 1e-6;
  return { jacobiOk, mpIntegral: mpI, bbpContinuous, powerAgrees };
}

/* ------------------------------ micro-transformer ------------------------------ */

export const PROBE_ALPHABET =
  " абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯabcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,:;!?-—«»\"'\n";

const PROBE_D = 28;
const PROBE_HEADS = 4;
const PROBE_DFF = 56;
const PROBE_LAYERS = 2;

type ProbeNet = {
  embed: Float64Array;
  pos: Float64Array;
  wq: Float64Array[];
  wk: Float64Array[];
  wv: Float64Array[];
  wo: Float64Array[];
  w1: Float64Array[];
  w2: Float64Array[];
  vocab: number;
};

const netCache = new Map<string, ProbeNet>();

function fillGauss(dst: Float64Array, rng: () => number, std: number) {
  for (let i = 0; i < dst.length; i++) dst[i] = gaussian(rng) * std;
}

function buildNet(seed: number, memoryIndex: number, memoryGain: number): ProbeNet {
  const key = `${seed}|${memoryIndex}|${memoryGain.toFixed(4)}`;
  const cached = netCache.get(key);
  if (cached) return cached;
  const rng = mulberry32(seed >>> 0);
  const vocab = PROBE_ALPHABET.length;
  const embed = new Float64Array(vocab * PROBE_D);
  fillGauss(embed, rng, 0.45);
  if (memoryIndex >= 0 && memoryIndex < vocab && memoryGain !== 0) {
    embed[memoryIndex * PROBE_D] += memoryGain;
  }
  const pos = new Float64Array(512 * PROBE_D);
  for (let t = 0; t < 512; t++) {
    for (let i = 0; i < PROBE_D; i++) {
      const freq = 1 / Math.pow(10000, (2 * Math.floor(i / 2)) / PROBE_D);
      const arg = t * freq;
      pos[t * PROBE_D + i] = i % 2 === 0 ? Math.sin(arg) : Math.cos(arg);
    }
  }
  const stdAttn = 1 / Math.sqrt(PROBE_D);
  const wq: Float64Array[] = [];
  const wk: Float64Array[] = [];
  const wv: Float64Array[] = [];
  const wo: Float64Array[] = [];
  const w1: Float64Array[] = [];
  const w2: Float64Array[] = [];
  for (let L = 0; L < PROBE_LAYERS; L++) {
    const Wq = new Float64Array(PROBE_D * PROBE_D);
    const Wk = new Float64Array(PROBE_D * PROBE_D);
    const Wv = new Float64Array(PROBE_D * PROBE_D);
    const Wo = new Float64Array(PROBE_D * PROBE_D);
    fillGauss(Wq, rng, stdAttn);
    fillGauss(Wk, rng, stdAttn);
    fillGauss(Wv, rng, stdAttn);
    fillGauss(Wo, rng, stdAttn);
    wq.push(Wq);
    wk.push(Wk);
    wv.push(Wv);
    wo.push(Wo);
    const A = new Float64Array(PROBE_D * PROBE_DFF);
    const B = new Float64Array(PROBE_DFF * PROBE_D);
    fillGauss(A, rng, 1 / Math.sqrt(PROBE_D));
    fillGauss(B, rng, 1 / Math.sqrt(PROBE_DFF));
    w1.push(A);
    w2.push(B);
  }
  const net: ProbeNet = { embed, pos, wq, wk, wv, wo, w1, w2, vocab };
  netCache.set(key, net);
  if (netCache.size > 6) {
    const first = netCache.keys().next().value;
    if (first) netCache.delete(first);
  }
  return net;
}

function layernorm(h: Float64Array, t: number, d: number) {
  for (let i = 0; i < t; i++) {
    let m = 0;
    const row = i * d;
    for (let k = 0; k < d; k++) m += h[row + k];
    m /= d;
    let v = 0;
    for (let k = 0; k < d; k++) {
      const z = h[row + k] - m;
      v += z * z;
    }
    const inv = 1 / Math.sqrt(v / d + 1e-5);
    for (let k = 0; k < d; k++) h[row + k] = (h[row + k] - m) * inv;
  }
}

function geluStd(x: number): number {
  const x3 = x * x * x;
  return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x3)));
}

function matvecRows(W: Float64Array, h: Float64Array, t: number, inD: number, outD: number, dst: Float64Array) {
  for (let i = 0; i < t; i++) {
    for (let o = 0; o < outD; o++) {
      let s = 0;
      const row = i * inD;
      const wrow = o * inD;
      for (let k = 0; k < inD; k++) s += W[wrow + k] * h[row + k];
      dst[i * outD + o] = s;
    }
  }
}

export type ProbeMeasure = {
  text: string;
  source: "local" | "grok-text";
  tokens: number;
  unknown: number;
  memoryHits: number;
  memoryChar: string;
  memoryGain: number;
  evals: number[];
  q: number;
  sigma2: number;
  n: number;
  t: number;
  lambdaMax: number;
  lambdaPlus: number;
  lambdaMinus: number;
  ksAll: number;
  entropy: number;
  participation: number;
  tokenNorms: number[];
  layerEntropy: number[];
  regime: "bulk" | "critical" | "spike";
  elapsedMs: number;
  note: string;
  controlRatio: number;
  controlLambda: number;
  excess: number;
};

function covarianceSpectrum(H: Float64Array, t: number, d: number, seed: number): {
  evals: number[];
  participation: number;
  sigmaMedian: number;
} {
  const mean = new Float64Array(d);
  for (let i = 0; i < t; i++) {
    for (let k = 0; k < d; k++) mean[k] += H[i * d + k];
  }
  for (let k = 0; k < d; k++) mean[k] /= t;
  const C = new Float64Array(d * d);
  for (let i = 0; i < t; i++) {
    for (let a = 0; a < d; a++) {
      const za = H[i * d + a] - mean[a];
      for (let b = a; b < d; b++) {
        const zb = H[i * d + b] - mean[b];
        C[a * d + b] += za * zb;
      }
    }
  }
  for (let a = 0; a < d; a++) {
    for (let b = a; b < d; b++) {
      const v = C[a * d + b] / t;
      C[a * d + b] = v;
      C[b * d + a] = v;
    }
  }
  const evalsArr = jacobiEigenvalues(C, d);
  const top = topEigenpair(C, d, mulberry32(seed));
  const sorted = Array.from(evalsArr);
  const mid = sorted[Math.floor(sorted.length / 2)];
  const med1 = mpMedianUnit(d / t);
  const sigmaMedian = med1 > 1e-8 ? mid / med1 : 1;
  return { evals: sorted, participation: participationRatio(top.vector), sigmaMedian: Math.max(sigmaMedian, 1e-6) };
}

const medianCache = new Map<string, number>();

function mpMedianUnit(qRaw: number): number {
  const q = clamp(qRaw, 0.05, 0.98);
  const key = q.toFixed(4);
  const hit = medianCache.get(key);
  if (hit) return hit;
  const [lo, hi] = mpBounds(q, 1);
  let a = lo;
  let b = hi;
  for (let i = 0; i < 40; i++) {
    const m = (a + b) / 2;
    if (mpCdf(m, q, 1) < 0.5) a = m;
    else b = m;
  }
  const med = (a + b) / 2;
  medianCache.set(key, med);
  return med;
}

export function measureProbe(opts: {
  text: string;
  seed: number;
  memoryChar: string;
  memoryGain: number;
  source?: "local" | "grok-text";
  withControl?: boolean;
}): ProbeMeasure {
  const core = runProbeCore(opts);
  if (opts.withControl === false) {
    return { ...core, controlRatio: core.lambdaMax / Math.max(core.lambdaPlus, 1e-8), controlLambda: core.lambdaMax, excess: 1 };
  }
  const alphabet = PROBE_ALPHABET.replace(/\s/g, "");
  const rng = mulberry32((opts.seed + 4049) >>> 0);
  let controlText = "";
  const len = Math.max(8, Math.min(core.tokens, 480));
  for (let i = 0; i < len; i++) controlText += alphabet[Math.floor(rng() * alphabet.length)] ?? "а";
  const control = runProbeCore({
    text: controlText,
    seed: opts.seed,
    memoryChar: opts.memoryChar,
    memoryGain: opts.memoryGain,
    source: opts.source,
  });
  const ratio = core.lambdaMax / Math.max(core.lambdaPlus, 1e-8);
  const controlRatio = control.lambdaMax / Math.max(control.lambdaPlus, 1e-8);
  const excess = ratio / Math.max(controlRatio, 1e-8);
  let regime: ProbeMeasure["regime"] = "bulk";
  if (ratio > 28 || excess > 4) regime = "spike";
  else if (ratio > 14 || excess > 2) regime = "critical";
  return {
    ...core,
    regime,
    controlRatio,
    controlLambda: control.lambdaMax,
    excess,
    note:
      core.note +
      " Рядом снят контроль: та же сеть и та же длина, символы равномерно из алфавита. «Выброс» — это отношение λ_max/λ₊ к такому же отношению у контроля, а не вердикт о галлюцинации.",
  };
}

function runProbeCore(opts: {
  text: string;
  seed: number;
  memoryChar: string;
  memoryGain: number;
  source?: "local" | "grok-text";
}): Omit<ProbeMeasure, "controlRatio" | "controlLambda" | "excess"> {
  const t0 = performance.now();
  const text = opts.text.slice(0, 480);
  const memoryChar = opts.memoryChar.slice(0, 1) || "а";
  const memoryIndex = PROBE_ALPHABET.indexOf(memoryChar);
  const net = buildNet(opts.seed >>> 0, memoryIndex, opts.memoryGain);
  const ids: number[] = [];
  let unknown = 0;
  let memoryHits = 0;
  for (const ch of text) {
    const idx = PROBE_ALPHABET.indexOf(ch);
    if (idx < 0) {
      unknown += 1;
      ids.push(0);
    } else {
      ids.push(idx);
      if (ch === memoryChar) memoryHits += 1;
    }
  }
  if (ids.length < 4) {
    while (ids.length < 4) ids.push(0);
  }
  const t = ids.length;
  const d = PROBE_D;
  let H = new Float64Array(t * d);
  for (let i = 0; i < t; i++) {
    const tok = ids[i];
    for (let k = 0; k < d; k++) {
      H[i * d + k] = net.embed[tok * d + k] + net.pos[Math.min(i, 511) * d + k] * 0.25;
    }
  }
  const layerEntropy: number[] = [];
  const dh = PROBE_D / PROBE_HEADS;
  for (let L = 0; L < PROBE_LAYERS; L++) {
    const base = H.slice();
    layernorm(H, t, d);
    const Q = new Float64Array(t * d);
    const K = new Float64Array(t * d);
    const V = new Float64Array(t * d);
    matvecRows(net.wq[L], H, t, d, d, Q);
    matvecRows(net.wk[L], H, t, d, d, K);
    matvecRows(net.wv[L], H, t, d, d, V);
    const attnOut = new Float64Array(t * d);
    const scale = 1 / Math.sqrt(dh);
    for (let h = 0; h < PROBE_HEADS; h++) {
      const off = h * dh;
      const scores = new Float64Array(t * t);
      for (let i = 0; i < t; i++) {
        let m = -Infinity;
        for (let j = 0; j <= i; j++) {
          let s = 0;
          for (let k = 0; k < dh; k++) s += Q[i * d + off + k] * K[j * d + off + k];
          s *= scale;
          scores[i * t + j] = s;
          if (s > m) m = s;
        }
        let Z = 0;
        for (let j = 0; j <= i; j++) {
          const e = Math.exp(scores[i * t + j] - m);
          scores[i * t + j] = e;
          Z += e;
        }
        for (let k = 0; k < dh; k++) {
          let s = 0;
          for (let j = 0; j <= i; j++) s += (scores[i * t + j] / Z) * V[j * d + off + k];
          attnOut[i * d + off + k] = s;
        }
      }
    }
    const proj = new Float64Array(t * d);
    matvecRows(net.wo[L], attnOut, t, d, d, proj);
    for (let i = 0; i < H.length; i++) H[i] = base[i] + proj[i];
    const mid = H.slice();
    layernorm(H, t, d);
    const hidden = new Float64Array(t * PROBE_DFF);
    matvecRows(net.w1[L], H, t, d, PROBE_DFF, hidden);
    for (let i = 0; i < hidden.length; i++) hidden[i] = geluStd(hidden[i]);
    const back = new Float64Array(t * d);
    // w2 is (dff × d) stored as outD = d, inD = dff, row-major out*in
    for (let i = 0; i < t; i++) {
      for (let o = 0; o < d; o++) {
        let s = 0;
        for (let k = 0; k < PROBE_DFF; k++) s += net.w2[L][o * PROBE_DFF + k] * hidden[i * PROBE_DFF + k];
        back[i * d + o] = s;
      }
    }
    for (let i = 0; i < H.length; i++) H[i] = mid[i] + back[i];
    const spec = covarianceSpectrum(H, t, d, opts.seed + L + 3);
    layerEntropy.push(spectralEntropy(spec.evals));
  }
  const tokenNorms: number[] = [];
  for (let i = 0; i < t; i++) {
    let s = 0;
    for (let k = 0; k < d; k++) s += H[i * d + k] * H[i * d + k];
    tokenNorms.push(Math.sqrt(s));
  }
  const spec = covarianceSpectrum(H, t, d, opts.seed + 9);
  const qRaw = d / t;
  const q = clamp(qRaw, 0.05, 0.98);
  const sigma2 = spec.sigmaMedian;
  const [lambdaMinus, lambdaPlus] = mpBounds(q, sigma2);
  const ksAll = ksOf(spec.evals, q, sigma2);
  const gap = spec.evals[spec.evals.length - 1] - lambdaPlus;
  const rel = lambdaPlus > 0 ? gap / lambdaPlus : 0;
  let regime: ProbeMeasure["regime"] = "bulk";
  if (rel > 0.18) regime = "spike";
  else if (rel > 0.05) regime = "critical";
  return {
    text,
    source: opts.source ?? "local",
    tokens: text.length,
    unknown,
    memoryHits,
    memoryChar,
    memoryGain: opts.memoryGain,
    evals: spec.evals,
    q: Math.min(q, 0.999),
    sigma2,
    n: spec.evals.length,
    t,
    lambdaMax: spec.evals[spec.evals.length - 1] ?? 0,
    lambdaPlus,
    lambdaMinus,
    ksAll,
    entropy: spectralEntropy(spec.evals),
    participation: spec.participation,
    tokenNorms,
    layerEntropy,
    regime,
    elapsedMs: performance.now() - t0,
    note:
      qRaw > 0.98
        ? "Токенов мало относительно ширины сети (d = 28): q обрезано до 0.98, нули спектра остаются в гистограмме."
        : "Ковариация центрированных активаций последнего слоя, M = HᵀH / T, q = d/T. σ² — медиана спектра, делённая на медиану стандартного закона МП.",
  };
}

export const PROBE_D_MODEL = PROBE_D;
export const PROBE_N_LAYERS = PROBE_LAYERS;
