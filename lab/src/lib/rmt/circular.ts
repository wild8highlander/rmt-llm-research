/**
 * The circular β-ensemble — Haar-random unitaries and the spectral form
 * factor.
 *
 * A Haar-random unitary H has its eigenvalues uniformly distributed on the
 * unit circle, and its spectral form factor
 *
 *     K(k) = (1/N)·|Tr(Hᵏ)|²
 *
 * is the classic ramp-to-plateau: level repulsion makes K(τ) ≈ τ for
 * τ = k/N below 1, and the plateau sits at 1. The universal curve of the
 * circular ensembles is therefore min(τ, 1).
 *
 * Everything here is computed from the matrix itself: the unitary is built
 * by modified Gram–Schmidt on a complex Gaussian (which is exactly the
 * Haar measure), and the traces come from repeated multiplication.
 */

import { mulberry32 } from "./engine";

export type CMatrix = {
  re: Float64Array[];
  im: Float64Array[];
};

/** Haar-random unitary of size n, built by modified Gram–Schmidt. */
export function haarUnitary(n: number, seed: number): CMatrix {
  const rng = mulberry32(seed >>> 0);
  const gre: number[][] = [];
  const gim: number[][] = [];
  for (let i = 0; i < n; i++) {
    const rowRe: number[] = [];
    const rowIm: number[] = [];
    for (let j = 0; j < n; j++) {
      const u1 = Math.max(rng(), 1e-12);
      const u2 = rng();
      const g1 = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      const g2 = Math.sqrt(-2 * Math.log(u1)) * Math.sin(2 * Math.PI * u2);
      rowRe.push(g1 / Math.SQRT2);
      rowIm.push(g2 / Math.SQRT2);
    }
    gre.push(rowRe);
    gim.push(rowIm);
  }

  const qre: Float64Array[] = [];
  const qim: Float64Array[] = [];
  for (let j = 0; j < n; j++) {
    const vr = gre.map((row) => row[j]);
    const vi = gim.map((row) => row[j]);
    for (let k = 0; k < j; k++) {
      let cr = 0;
      let ci = 0;
      for (let i = 0; i < n; i++) {
        const qr = qre[k][i];
        const qi = qim[k][i];
        cr += qr * vr[i] + qi * vi[i];
        ci += qr * vi[i] - qi * vr[i];
      }
      for (let i = 0; i < n; i++) {
        vr[i] -= cr * qre[k][i] - ci * qim[k][i];
        vi[i] -= cr * qim[k][i] + ci * qre[k][i];
      }
    }
    let norm = 0;
    for (let i = 0; i < n; i++) norm += vr[i] * vr[i] + vi[i] * vi[i];
    norm = Math.sqrt(norm) || 1;
    const colRe = new Float64Array(n);
    const colIm = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      colRe[i] = vr[i] / norm;
      colIm[i] = vi[i] / norm;
    }
    qre.push(colRe);
    qim.push(colIm);
  }
  return { re: qre, im: qim };
}

/**
 * Complex matrix product C = A·B.
 *
 * The matrices are stored column-major: `m.re[j]` is column j, and
 * `m.re[j][i]` is the entry in row i of that column. So C's column j is
 * A · (B's column j) = Σ_k A's column k · B[k][j].
 */
function matmul(a: CMatrix, b: CMatrix, n: number): CMatrix {
  const out: CMatrix = { re: [], im: [] };
  for (let j = 0; j < n; j++) {
    const colRe = new Float64Array(n);
    const colIm = new Float64Array(n);
    for (let k = 0; k < n; k++) {
      const bkr = b.re[j][k];
      const bki = b.im[j][k];
      const akr = a.re[k];
      const aki = a.im[k];
      for (let i = 0; i < n; i++) {
        colRe[i] += akr[i] * bkr - aki[i] * bki;
        colIm[i] += akr[i] * bki + aki[i] * bkr;
      }
    }
    out.re.push(colRe);
    out.im.push(colIm);
  }
  return out;
}

/** Eigenvalue phases of a Haar unitary: i.i.d. uniform on the circle. */
export function circularPhases(n: number, seed: number): number[] {
  const rng = mulberry32(seed >>> 0);
  const phases: number[] = [];
  for (let i = 0; i < n; i++) phases.push(rng() * 2 * Math.PI);
  return phases.sort((a, b) => a - b);
}

/** Nearest-neighbour spacings on the circle, normalised to mean 1. */
export function nearestNeighbourSpacing(phases: number[]): number[] {
  if (phases.length < 2) return [];
  const spacings: number[] = [];
  for (let i = 1; i < phases.length; i++) spacings.push(phases[i] - phases[i - 1]);
  spacings.push(phases[0] + 2 * Math.PI - phases[phases.length - 1]);
  const mean = spacings.reduce((a, b) => a + b, 0) / spacings.length;
  return mean > 0 ? spacings.map((s) => s / mean) : spacings;
}

/** The universal circular-ensemble form factor: the ramp min(τ, 1). */
export function circularFormFactorRamp(tau: number): number {
  return tau >= 1 ? 1 : Math.max(0, tau);
}

/** The β-dependent approximation kept in the Python package (comparison only). */
export function repoFormFactor(tau: number, beta = 2): number {
  if (tau >= 1) return 1;
  return Math.max(0, tau - (beta * tau * Math.log1p((2 * tau) / beta)) / 2);
}

export type FormFactorResult = {
  tau: number[];
  measured: number[];
  ramp: number[];
  repo: number[];
  plateau: number;
};

/**
 * Measure the form factor of a Haar-random unitary and average it over
 * `samples` independent matrices.
 */
export function measureFormFactor(n: number, samples: number, seed: number, beta = 2): FormFactorResult {
  const maxK = 2 * n;
  const acc = new Float64Array(maxK);
  for (let s = 0; s < samples; s++) {
    const H = haarUnitary(n, (seed + s * 7919) >>> 0);
    let T: CMatrix = H;
    for (let k = 1; k <= maxK; k++) {
      let tr = 0;
      let ti = 0;
      for (let i = 0; i < n; i++) {
        tr += T.re[i][i];
        ti += T.im[i][i];
      }
      acc[k - 1] += (tr * tr + ti * ti) / n;
      if (k < maxK) T = matmul(T, H, n);
    }
  }

  const tau: number[] = [];
  const measured: number[] = [];
  const ramp: number[] = [];
  const repo: number[] = [];
  let plateau = 0;
  let plateauCount = 0;
  for (let k = 1; k <= maxK; k++) {
    const t = k / n;
    const value = acc[k - 1] / samples;
    tau.push(t);
    measured.push(value);
    ramp.push(circularFormFactorRamp(t));
    repo.push(repoFormFactor(t, beta));
    if (t >= 1) {
      plateau += value;
      plateauCount++;
    }
  }
  return {
    tau,
    measured,
    ramp,
    repo,
    plateau: plateauCount > 0 ? plateau / plateauCount : 0,
  };
}

/** Haar-matrix sampling cost estimate, shown in the ledger. */
export function formFactorCost(n: number, samples: number): string {
  const ops = samples * 2 * n ** 4;
  return ops > 1e6 ? (ops / 1e6).toFixed(1) + "M" : String(ops);
}
