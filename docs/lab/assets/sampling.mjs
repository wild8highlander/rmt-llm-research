/**
 * sampling.mjs — Reproducible random matrices for the browser laboratory.
 *
 * The laboratory never fabricates a spectrum: every eigenvalue it shows is
 * diagonalised from a concrete matrix.  This module supplies only the
 * *inputs* of those matrices — a seeded generator and a standard normal
 * draw — so that the hero, the showcase and the verification harness all
 * work with reproducible data.
 *
 * @module sampling
 */

/**
 * mulberry32 generator: a small, fast and well-distributed 32-bit PRNG.
 *
 * @param {number} seed Seed value.
 * @returns {function(): number} Generator returning values in [0, 1).
 */
export function makeRng(seed) {
    let a = seed >>> 0;
    return function next() {
        a += 0x6d2b79f5;
        let t = a;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

/**
 * Standard normal matrix of shape n x t, stored row-major.
 *
 * Box-Muller transform of the uniform stream of the supplied generator.
 *
 * @param {number} n Number of rows.
 * @param {number} t Number of columns.
 * @param {function(): number} rng Uniform generator.
 * @returns {Float64Array} n * t standard normal entries.
 */
export function gaussianMatrix(n, t, rng) {
    const out = new Float64Array(n * t);
    for (let i = 0; i < n * t; i += 2) {
        const u = Math.max(rng(), 1e-12);
        const v = rng();
        const radius = Math.sqrt(-2 * Math.log(u));
        const angle = 2 * Math.PI * v;
        out[i] = radius * Math.cos(angle);
        if (i + 1 < n * t) out[i + 1] = radius * Math.sin(angle);
    }
    return out;
}

/**
 * Standard normal vector, normalised to unit length.
 *
 * Used as the direction of a rank-1 population spike.
 *
 * @param {number} n Length of the vector.
 * @param {function(): number} rng Uniform generator.
 * @returns {Float64Array} Unit vector with n standard normal components.
 */
export function normalVector(n, rng) {
    const out = new Float64Array(n);
    for (let i = 0; i < n; i += 2) {
        const u = Math.max(rng(), 1e-12);
        const v = rng();
        const radius = Math.sqrt(-2 * Math.log(u));
        const angle = 2 * Math.PI * v;
        out[i] = radius * Math.cos(angle);
        if (i + 1 < n) out[i + 1] = radius * Math.sin(angle);
    }
    let norm = 0;
    for (let i = 0; i < n; i++) norm += out[i] * out[i];
    norm = Math.sqrt(norm) || 1;
    for (let i = 0; i < n; i++) out[i] /= norm;
    return out;
}
