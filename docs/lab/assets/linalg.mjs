/**
 * linalg.mjs — Real linear algebra for the browser laboratory.
 *
 * A dependency-free port of the NumPy primitives that the Python
 * laboratory uses for spectral analysis, so that the browser computes
 * exactly the same quantities as `laboratory/python/lab_en/probe_real_gpt2.py`:
 *
 *   - `np.cov(hidden.T)`            -> {@link covariance}
 *   - `np.linalg.eigvalsh(cov)`     -> {@link jacobiEigen}
 *   - `np.mean(all_eigvals)`        -> sigma^2 estimator (trace / H)
 *
 * The symmetric eigensolver is the cyclic Jacobi method with a
 * convergence threshold.  It is numerically backward stable for the
 * symmetric positive semi-definite covariances used here and is
 * verified against NumPy by `scripts/verify_lab_math.py`.
 *
 * @module linalg
 */

/**
 * Centre a matrix of observations and compute the covariance matrix.
 *
 * Mirrors `numpy.cov(M, rowvar=False)` for a single random variable
 * per column: the columns are centred and the sum of outer products is
 * divided by `T - 1` (Bessel correction), exactly as NumPy does.
 *
 * @param {number[][]|Float64Array[]} rows Rows of observations: T rows of H features.
 * @returns {Float64Array} Flattened H x H covariance matrix (row-major).
 */
export function covariance(rows) {
    const T = rows.length;
    const H = rows[0].length;
    const cov = new Float64Array(H * H);
    if (T < 2) return cov;

    // Column means.
    const mean = new Float64Array(H);
    for (const row of rows) {
        for (let j = 0; j < H; j++) mean[j] += row[j];
    }
    for (let j = 0; j < H; j++) mean[j] /= T;

    // Centred outer products, normalised by T - 1 (NumPy convention).
    const denom = T - 1;
    for (const row of rows) {
        for (let i = 0; i < H; i++) {
            const di = row[i] - mean[i];
            if (di === 0) continue;
            for (let j = 0; j < H; j++) {
                cov[i * H + j] += di * (row[j] - mean[j]);
            }
        }
    }
    for (let k = 0; k < cov.length; k++) cov[k] /= denom;
    return cov;
}

/**
 * Eigenvalues of a symmetric matrix by the cyclic Jacobi method.
 *
 * Repeatedly rotates the plane spanned by the two largest off-diagonal
 * entries until the matrix is diagonal to machine precision.  The
 * eigenvalues are returned in ascending order, matching
 * `numpy.linalg.eigvalsh`.
 *
 * @param {Float64Array} matrix Flattened n x n symmetric matrix (row-major).
 * @param {number} n Matrix dimension.
 * @param {{maxSweeps?: number, tol?: number}} [options] Solver options.
 * @returns {Float64Array} Ascending eigenvalues.
 */
export function jacobiEigen(matrix, n, options = {}) {
    const maxSweeps = options.maxSweeps ?? 60;
    const relTol = options.tol ?? 1e-14;

    const a = Float64Array.from(matrix);

    // Scale-aware convergence threshold.
    let scale = 0;
    for (let i = 0; i < n; i++) scale = Math.max(scale, Math.abs(a[i * n + i]));
    if (scale === 0) return new Float64Array(n);
    const eps = relTol * scale;

    for (let sweep = 0; sweep < maxSweeps; sweep++) {
        let maxOff = 0;
        // Cyclic sweep over all pairs (p < q).
        for (let p = 0; p < n - 1; p++) {
            for (let q = p + 1; q < n; q++) {
                const apq = a[p * n + q];
                const absApq = Math.abs(apq);
                if (absApq <= eps) continue;
                if (absApq > maxOff) maxOff = absApq;

                const app = a[p * n + p];
                const aqq = a[q * n + q];

                // Rotation angle that annihilates a[p][q]:
                // with t = tan(phi) solving t^2 + 2*theta*t = 1 and
                // theta = (a_qq - a_pp) / (2 * a_pq).
                const theta = (aqq - app) / (2 * apq);
                const t =
                    Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
                const c = 1 / Math.sqrt(t * t + 1);
                const s = t * c;

                // Update the off-diagonal entries, keeping symmetry.
                for (let k = 0; k < n; k++) {
                    if (k === p || k === q) continue;
                    const akp = a[k * n + p];
                    const akq = a[k * n + q];
                    const npk = c * akp - s * akq;
                    const nqk = s * akp + c * akq;
                    a[k * n + p] = npk;
                    a[p * n + k] = npk;
                    a[k * n + q] = nqk;
                    a[q * n + k] = nqk;
                }

                // Update the 2x2 diagonal block and zero the pivot.
                a[p * n + p] = c * c * app - 2 * s * c * apq + s * s * aqq;
                a[q * n + q] = s * s * app + 2 * s * c * apq + c * c * aqq;
                a[p * n + q] = 0;
                a[q * n + p] = 0;
            }
        }
        if (maxOff <= eps) break;
    }

    const values = new Float64Array(n);
    for (let i = 0; i < n; i++) values[i] = a[i * n + i];
    return values.sort();
}

/**
 * Gram matrix of the observation rows: G[i][j] = <x_i, x_j> / (T - 1)
 * after centring each row.
 *
 * When there are fewer tokens than features, this T x T matrix carries the
 * same non-zero spectrum as the H x H feature covariance, and is much
 * cheaper to diagonalise.
 *
 * @param {number[][]} rows Rows of observations: T rows of H features.
 * @returns {Float64Array} Flattened T x T Gram matrix (row-major).
 */
export function gramMatrix(rows) {
    const T = rows.length;
    const H = rows[0].length;
    const g = new Float64Array(T * T);
    if (T < 2) return g;

    // Column means: the Gram matrix must be built from the same
    // feature-centred data as the H x H covariance, so that both share
    // the non-zero spectrum exactly.
    const mean = new Float64Array(H);
    for (const row of rows) {
        for (let j = 0; j < H; j++) mean[j] += row[j];
    }
    for (let j = 0; j < H; j++) mean[j] /= T;
    for (let i = 0; i < T; i++) {
        for (let k = i; k < T; k++) {
            let dot = 0;
            for (let j = 0; j < H; j++) {
                dot += (rows[i][j] - mean[j]) * (rows[k][j] - mean[j]);
            }
            g[i * T + k] = dot / (T - 1);
            g[k * T + i] = dot / (T - 1);
        }
    }
    return g;
}

/**
 * Full spectrum of the feature covariance of `rows` (ascending).
 *
 * The feature covariance is the H x H matrix
 * `C = sum_t (x_t - mean)(x_t - mean)^T / (T - 1)` — the object studied
 * by the formal proof (chapter 2, "the layer operator") and by
 * `_safe_svd_cov` of the 3D research module.
 *
 * When the number of tokens `T` is smaller than the feature dimension
 * `H`, the covariance has `H - T` exact zero eigenvalues.  Computing
 * the spectrum of the `T x T` Gram matrix instead and appending those
 * zeros is mathematically identical and much cheaper.
 *
 * @param {number[][]} rows Rows of observations: T rows of H features.
 * @returns {{values: Float64Array, dim: number, nTokens: number}} Spectrum.
 */
export function spectrumOf(rows) {
    const T = rows.length;
    const H = rows[0].length;

    if (T >= H) {
        const cov = covariance(rows);
        return { values: jacobiEigen(cov, H), dim: H, nTokens: T };
    }

    const eig = jacobiEigen(gramMatrix(rows), T);
    const values = new Float64Array(H);
    values.set(eig, 0);
    values.sort();
    return { values, dim: H, nTokens: T };
}

/**
 * Transpose a matrix given as an array of rows.
 *
 * @param {number[][]} rows Rows of observations.
 * @returns {number[][]} Transposed rows.
 */
export function transpose(rows) {
    const T = rows.length;
    const H = rows[0].length;
    const out = new Array(H);
    for (let i = 0; i < H; i++) {
        const col = new Array(T);
        for (let j = 0; j < T; j++) col[j] = rows[j][i];
        out[i] = col;
    }
    return out;
}

/**
 * Participation ratio of an eigenvalue spectrum: the effective
 * dimension of the covariance.
 *
 * `PR = (sum lambda)^2 / sum lambda^2`.  Matches the "PCA
 * participation ratio" used by experiment 7 of the 3D research module
 * (`laboratory/python/lab_en/research_3d.py`).
 *
 * @param {Float64Array|number[]} values Eigenvalues.
 * @returns {number} Participation ratio.
 */
export function participationRatio(values) {
    let s1 = 0;
    let s2 = 0;
    for (const v of values) {
        s1 += v;
        s2 += v * v;
    }
    return s2 > 0 ? (s1 * s1) / s2 : 0;
}

/**
 * Shannon entropy of the normalised eigenvalue distribution.
 *
 * This is the `S_spec` term of the repository's free-energy formula
 * `F = U - T * S_spec`: the "crystal" (factual) mode has low spectral
 * entropy, the "gas" (creative) mode has high entropy.
 *
 * @param {Float64Array|number[]} values Eigenvalues.
 * @returns {number} Entropy in nats.
 */
export function spectralEntropy(values) {
    let total = 0;
    for (const v of values) total += v > 0 ? v : 0;
    if (total <= 0) return 0;
    let h = 0;
    for (const v of values) {
        if (v <= 0) continue;
        const p = v / total;
        h -= p * Math.log(p);
    }
    return h;
}
