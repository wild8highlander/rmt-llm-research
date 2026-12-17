/**
 * Free convolution — the spectral density of the free sum A ⊞ B.
 *
 * The classical Marchenko–Pastur law is a free convolution of a single
 * Gaussian eigenvalue with a Marchenko–Poisson (free Poisson) measure:
 *
 *     MP(σ², q)  =  δ(σ²)  ⊞  Marchenko–Poisson(q)
 *
 * and the R-transform makes the algebra explicit:
 *
 *     R_MP(w)   = σ² / (1 − q·w)
 *     R_Pois(w) = λ  / (1 − λ·w)
 *     R_{A⊞B}(w) = R_A(w) + R_B(w)
 *
 * The spectral density is then ρ(x) = −Im G(x + i0)/π, where G is the
 * Stieltjes transform of the convolution. We invert the subordination
 * equation
 *
 *     G(z) = G_MP(z − R_Pois(G(z)))
 *
 * by fixed-point iteration — the same scheme the Python package uses in
 * `rmt_llm.free_probability`.
 *
 * Conventions: m(z) = ∫ ρ(x)/(z − x) dx (standard), so m(z) ~ 1/z and
 * the density is ρ(x) = −Im m(x + i0)/π.
 */

export type Cx = { re: number; im: number };

const cx = (re: number, im: number): Cx => ({ re, im });

function csqrt(re: number, im: number): Cx {
  const r = Math.hypot(re, im);
  if (r === 0) return cx(0, 0);
  const re2 = Math.sqrt(Math.max(0, (r + re) / 2));
  const im2 = Math.sqrt(Math.max(0, (r - re) / 2));
  return cx(re2, im >= 0 ? im2 : -im2);
}

/**
 * Stieltjes transform of the Marchenko–Pastur law in the standard
 * convention: m(z) = ∫ ρ(x)/(z − x) dx, so m(z) ~ 1/z as |z| → ∞.
 */
export function mpStieltjesStd(z: Cx, q: number, sigma2 = 1): Cx {
  const a = 1 - q - z.re;
  const b = -z.im;
  const dr = a * a - b * b - 4 * q * z.re;
  const di = 2 * a * b - 4 * q * z.im;
  let s = csqrt(dr, di);
  if (s.im < 0) s = cx(-s.re, -s.im);
  const numRe = a + s.re;
  const numIm = b + s.im;
  const denRe = 2 * sigma2 * q * z.re;
  const denIm = 2 * sigma2 * q * z.im;
  const den = denRe * denRe + denIm * denIm;
  if (den === 0) return cx(0, 0);
  const gRe = (numRe * denRe + numIm * denIm) / den;
  const gIm = (numIm * denRe - numRe * denIm) / den;
  return cx(-gRe, -gIm);
}

/** R-transform of the free Poisson law with rate λ: R(w) = λ / (1 − λw). */
export function rPoisson(w: Cx, lam: number): Cx {
  const dr = 1 - lam * w.re;
  const di = -lam * w.im;
  const den = dr * dr + di * di;
  if (den === 0) return cx(Number.POSITIVE_INFINITY, 0);
  // lam / (dr + i*di) = lam*(dr - i*di) / |den|^2
  return cx((lam * dr) / den, (-lam * di) / den);
}

/** Stieltjes transform of MP ⊞ free-Poisson(λ) by fixed-point iteration. */
export function freeStieltjes(z: Cx, q: number, sigma2: number, lam: number, iters = 240): Cx {
  let m = mpStieltjesStd(z, q, sigma2);
  for (let i = 0; i < iters; i++) {
    const rb = rPoisson(m, lam);
    const next = mpStieltjesStd(cx(z.re - rb.re, z.im - rb.im), q, sigma2);
    const delta = Math.hypot(next.re - m.re, next.im - m.im);
    m = next;
    if (delta < 1e-14 * (Math.hypot(m.re, m.im) + 1e-15)) break;
  }
  return m;
}

/** Spectral density of MP ⊞ free-Poisson(λ) at a single point. */
export function freeDensity(x: number, q: number, sigma2: number, lam: number, eps = 1e-8): number {
  const m = freeStieltjes(cx(x, eps), q, sigma2, lam);
  const rho = -m.im / Math.PI;
  return Number.isFinite(rho) && rho > 0 ? rho : 0;
}

export type FreePoint = {
  x: number;
  density: number;
  mpDensity: number;
};

export type FreeCurve = {
  points: FreePoint[];
  mass: number;
  mean: number;
  peak: number;
  peakX: number;
  leftEdge: number;
  rightEdge: number;
};

/**
 * The full convolution curve together with its checks: the mass must be 1
 * and the mean must be σ² + λ (the free cumulants add).
 */
export function freeConvolutionCurve(
  q: number,
  sigma2: number,
  lam: number,
  points = 260,
  span = 7,
): FreeCurve {
  const xs: number[] = [];
  const rho: number[] = [];
  const mp: number[] = [];
  const left = -0.6;
  const right = left + span;
  for (let i = 0; i < points; i++) {
    const x = left + (span * i) / (points - 1);
    xs.push(x);
    rho.push(freeDensity(x, q, sigma2, lam));
    mp.push(mpDensityRef(x, q, sigma2));
  }

  let mass = 0;
  let mean = 0;
  const dx = span / (points - 1);
  for (let i = 0; i < points; i++) {
    const w = i === 0 || i === points - 1 ? 0.5 : 1;
    mass += w * rho[i] * dx;
    mean += w * rho[i] * xs[i] * dx;
  }

  let peak = 0;
  let peakX = 0;
  let leftEdge = right;
  let rightEdge = left;
  for (let i = 0; i < points; i++) {
    if (rho[i] > peak) {
      peak = rho[i];
      peakX = xs[i];
    }
    if (rho[i] > 1e-4) {
      if (xs[i] < leftEdge) leftEdge = xs[i];
      if (xs[i] > rightEdge) rightEdge = xs[i];
    }
  }

  return {
    points: xs.map((x, i) => ({ x, density: rho[i], mpDensity: mp[i] })),
    mass,
    mean,
    peak,
    peakX,
    leftEdge,
    rightEdge,
  };
}

/**
 * MP density, duplicated here on purpose: this module must stay independent
 * of the engine so the convolution can be checked on its own.
 */
function mpDensityRef(lam: number, q: number, sigma2 = 1): number {
  if (!(lam > 0) || !(q > 0) || q > 1 || !(sigma2 > 0)) return 0;
  const s = Math.sqrt(q);
  const lo = sigma2 * (1 - s) * (1 - s);
  const hi = sigma2 * (1 + s) * (1 + s);
  if (lam <= lo || lam >= hi) return 0;
  return Math.sqrt((hi - lam) * (lam - lo)) / (2 * Math.PI * sigma2 * lam * q);
}
