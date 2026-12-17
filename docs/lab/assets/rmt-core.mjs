/**
 * rmt-core.mjs — Random Matrix Theory core of the browser laboratory.
 *
 * A faithful port of the repository's Python modules so that the
 * interactive laboratory computes the *same* quantities as the offline
 * laboratory:
 *
 *   - `src/rmt_llm/marchenko_pastur.py` -> {@link mpBounds}, {@link mpDensity},
 *     {@link mpCdf}
 *   - `src/rmt_llm/tracy_widom.py`      -> {@link tracyWidomCdf},
 *     {@link tracyWidomPdf}
 *   - `src/rmt_llm/bbp_transition.py`   -> {@link bbpCriticalTheta},
 *     {@link bbpLambdaMax}, {@link bbpIsSupercritical}
 *   - `laboratory/python/lab_en/probe_real_gpt2.py` -> {@link analyzeLayer}
 *   - `laboratory/python/lab_en/tiny_gpt.py`       -> Tracy-Widom fluctuation
 *     scale used by the spectral analysis of the local model
 *
 * Numerical agreement with the Python implementations is asserted by
 * `scripts/verify_lab_math.py` (see `docs/lab/verification.md`).
 *
 * @module rmt-core
 */

import { spectrumOf, participationRatio, spectralEntropy, jacobiEigen } from './linalg.mjs';

/** Aspect ratio bounds used by the MP law (q may exceed 1). */
export const MP_Q_MAX = Number.POSITIVE_INFINITY;

/**
 * Support endpoints of the Marchenko-Pastur law.
 *
 * Port of `src/rmt_llm.marchenko_pastur.mp_bounds` and of the
 * generalised helper `_mp_bounds_general` in the laboratory probe,
 * which allows `q > 1` (more features than observations).
 *
 * @param {number} q Aspect ratio N/T.
 * @param {number} sigma2 Population variance.
 * @returns {[number, number]} `(lambda_minus, lambda_plus)`.
 */
export function mpBounds(q, sigma2 = 1.0) {
    if (!(q > 0)) throw new Error(`q must be positive, got ${q}`);
    if (!(sigma2 > 0)) throw new Error(`sigma2 must be positive, got ${sigma2}`);
    const sq = Math.sqrt(q);
    return [sigma2 * (1 - sq) ** 2, sigma2 * (1 + sq) ** 2];
}

/**
 * Marchenko-Pastur density at a single point.
 *
 * Port of `src/rmt_llm.marchenko_pastur.mp_density`.
 *
 * @param {number} lam Eigenvalue.
 * @param {number} q Aspect ratio N/T.
 * @param {number} sigma2 Population variance.
 * @returns {number} Density value.
 */
export function mpDensity(lam, q, sigma2 = 1.0) {
    const [lamMinus, lamPlus] = mpBounds(q, sigma2);
    if (!(lam > lamMinus && lam < lamPlus && lam > 0)) return 0;
    const factor = 1 / (2 * Math.PI * sigma2 * lam * q);
    return factor * Math.sqrt((lamPlus - lam) * (lam - lamMinus));
}

/**
 * Marchenko-Pastur CDF, evaluated by the same numerical quadrature as
 * `src/rmt_llm.marchenko_pastur.mp_cdf`.
 *
 * @param {number} lam Point at which to evaluate the CDF.
 * @param {number} q Aspect ratio N/T.
 * @param {number} sigma2 Population variance.
 * @param {number} [nPoints] Quadrature resolution.
 * @returns {number} CDF value in [0, 1].
 */
export function mpCdf(lam, q, sigma2 = 1.0, nPoints = 10000) {
    const [lamMinus, lamPlus] = mpBounds(q, sigma2);
    // For q > 1 the continuous part of the law carries the mass 1/q;
    // the remainder sits at the origin (see mpCdfWithAtom).
    const continuousMass = q > 1 ? 1 / q : 1;
    if (lam <= lamMinus) return 0;
    if (lam >= lamPlus) return continuousMass;

    const eps = (lamPlus - lamMinus) * 1e-6;
    const step = (lamPlus - lamMinus - 2 * eps) / (nPoints - 1);
    let cumulative = 0;
    let previous = 0;
    let previousCum = 0;
    for (let i = 0; i < nPoints; i++) {
        const x = lamMinus + eps + i * step;
        cumulative += mpDensity(x, q, sigma2) * step;
        if (x >= lam) {
            const frac = (lam - previous) / (x - previous);
            return previousCum + frac * (cumulative - previousCum);
        }
        previous = x;
        previousCum = cumulative;
    }
    return 1;
}

/**
 * Marchenko-Pastur CDF including the atom at zero.
 *
 * For q > 1 the continuous part of the Marchenko-Pastur law carries
 * the mass 1/q and the remaining mass 1 - 1/q sits at the origin.  A
 * covariance matrix built from T tokens and D > T features indeed has
 * exactly D - T zero eigenvalues, so the atom has to be included when
 * the measured spectrum is compared with the law.
 *
 * @param {number} lam Point at which to evaluate the CDF.
 * @param {number} q Aspect ratio N/T.
 * @param {number} sigma2 Population variance.
 * @param {number} [nPoints] Quadrature resolution.
 * @returns {number} CDF value in [0, 1].
 */
export function mpCdfWithAtom(lam, q, sigma2 = 1.0, nPoints = 10000) {
    const atom = q > 1 ? 1 - 1 / q : 0;
    return atom + mpCdf(lam, q, sigma2, nPoints);
}

/**
 * Empirical CDF of a spectrum at a point.
 *
 * @param {Float64Array|number[]} values Ascending eigenvalues.
 * @param {number} lam Evaluation point.
 * @returns {number} Fraction of eigenvalues below `lam`.
 */
export function empiricalCdf(values, lam) {
    let count = 0;
    for (const v of values) {
        if (v <= lam) count++;
        else break;
    }
    return count / values.length;
}

/**
 * Kolmogorov-Smirnov distance between the empirical spectrum and the
 * Marchenko-Pastur law: the largest gap between the two CDFs.
 *
 * Zero means the measured spectrum is indistinguishable from a random
 * matrix bulk; large values mean the activations carry structure the
 * random-matrix model cannot explain.
 *
 * @param {Float64Array|number[]} values Ascending eigenvalues (all of them).
 * @param {number} q Aspect ratio N/T.
 * @param {number} sigma2 Population variance.
 * @returns {number} KS distance in [0, 1].
 */
export function ksDistanceToMP(values, q, sigma2) {
    let best = 0;
    for (const v of values) {
        const d = Math.abs(empiricalCdf(values, v) - mpCdfWithAtom(v, q, sigma2));
        if (d > best) best = d;
    }
    return best;
}

/** High-accuracy F_2 CDF table, copied from `src/rmt_llm/tracy_widom.py`. */
export const TW_F2_CDF_TABLE = [
    [-5.0, 0.00000013],
    [-4.5, 0.00000159],
    [-4.0, 0.0000161],
    [-3.5, 0.000131],
    [-3.0, 0.000777],
    [-2.5, 0.00343],
    [-2.0, 0.0117],
    [-1.5, 0.0317],
    [-1.0, 0.0697],
    [-0.5, 0.127],
    [0.0, 0.204],
    [0.5, 0.293],
    [1.0, 0.387],
    [1.5, 0.477],
    [2.0, 0.555],
    [2.5, 0.618],
    [3.0, 0.668],
    [3.5, 0.707],
    [4.0, 0.737],
    [4.5, 0.760],
    [5.0, 0.778],
];

/**
 * Tracy-Widom F_2 CDF by linear interpolation of the lookup table.
 *
 * Port of `src/rmt_llm.tracy_widom.tracy_widom_cdf`.
 *
 * @param {number} s Argument.
 * @returns {number} CDF value in [0, 1].
 */
export function tracyWidomCdf(s) {
    const table = TW_F2_CDF_TABLE;
    if (s <= table[0][0]) return table[0][1];
    if (s >= table[table.length - 1][0]) return table[table.length - 1][1];
    for (let i = 0; i < table.length - 1; i++) {
        const [s1, f1] = table[i];
        const [s2, f2] = table[i + 1];
        if (s1 <= s && s <= s2) {
            const t = (s - s1) / (s2 - s1);
            return f1 + t * (f2 - f1);
        }
    }
    return table[table.length - 1][1];
}

/**
 * Tracy-Widom F_2 PDF by central difference, as in the Python module.
 *
 * @param {number} s Argument.
 * @param {number} [eps] Difference step.
 * @returns {number} Density value.
 */
export function tracyWidomPdf(s, eps = 0.01) {
    return (tracyWidomCdf(s + eps) - tracyWidomCdf(s - eps)) / (2 * eps);
}

/** Mean of the Tracy-Widom F_2 distribution. */
export const TRACY_WIDOM_MEAN = -1.7711;
/** Variance of the Tracy-Widom F_2 distribution. */
export const TRACY_WIDOM_VARIANCE = 0.8132;
/** Skewness of the Tracy-Widom F_2 distribution. */
export const TRACY_WIDOM_SKEWNESS = 0.2241;

/**
 * Critical BBP signal strength `theta_c = sqrt(q)`.
 *
 * @param {number} q Aspect ratio N/T.
 * @returns {number} Critical theta.
 */
export function bbpCriticalTheta(q) {
    if (!(q > 0)) throw new Error(`q must be positive, got ${q}`);
    return Math.sqrt(q);
}

/**
 * Asymptotic largest eigenvalue under a rank-1 spike.
 *
 * @param {number} theta Signal strength.
 * @param {number} q Aspect ratio N/T.
 * @param {number} sigma2 Background variance.
 * @returns {number} Asymptotic lambda_max.
 */
export function bbpLambdaMax(theta, q, sigma2 = 1.0) {
    const thetaC = bbpCriticalTheta(q);
    const lamPlus = sigma2 * (1 + Math.sqrt(q)) ** 2;
    if (theta <= thetaC) return lamPlus;
    return sigma2 * (1 + (theta * theta) / q);
}

/**
 * Signal separation `lambda_max - lambda_+`.
 *
 * @param {number} theta Signal strength.
 * @param {number} q Aspect ratio N/T.
 * @param {number} sigma2 Background variance.
 * @returns {number} Separation gap.
 */
export function bbpSignalSeparation(theta, q, sigma2 = 1.0) {
    return bbpLambdaMax(theta, q, sigma2) - sigma2 * (1 + Math.sqrt(q)) ** 2;
}

/**
 * Whether the BBP transition has occurred.
 *
 * @param {number} theta Signal strength.
 * @param {number} q Aspect ratio N/T.
 * @returns {boolean} True when supercritical.
 */
export function bbpIsSupercritical(theta, q) {
    return theta > bbpCriticalTheta(q);
}

/**
 * Eigenvalues of a rank-1 spiked sample covariance matrix.
 *
 * Port of \`src/rmt_llm/bbp_transition.py::bbp_sample\`: a Gaussian matrix
 * \`X\` of shape N x T is spiked along its first row,
 *
 *     X[0, :] += theta / sqrt(T)

 * and the spectrum of \`M = X X^T / T\` is returned in ascending order.
 *
 * The Gaussian entries are supplied by the caller, so the very same matrix
 * can be pushed through NumPy and through this implementation and the two
 * spectra compared eigenvalue by eigenvalue.  That is exactly what
 * \`scripts/verify_lab_math.py\` does.
 *
 * @param {Float64Array|number[]} gaussian Standard normal entries, row-major, N x T.
 * @param {number} n Matrix dimension N.
 * @param {number} t Number of samples T.
 * @param {number} theta Signal strength.
 * @param {number} [sigma2] Population variance of the background.
 * @returns {Float64Array} Ascending eigenvalues of M.
 */
export function bbpSample(gaussian, n, t, theta, sigma2 = 1.0) {
    const sigma = Math.sqrt(sigma2);
    const spike = theta / Math.sqrt(t);

    const x = new Float64Array(n * t);
    for (let i = 0; i < n * t; i++) x[i] = sigma * gaussian[i];
    for (let j = 0; j < t; j++) x[j] += spike;

    const m = new Float64Array(n * n);
    for (let i = 0; i < n; i++) {
        for (let j = i; j < n; j++) {
            let dot = 0;
            for (let k = 0; k < t; k++) dot += x[i * t + k] * x[j * t + k];
            const value = dot / t;
            m[i * n + j] = value;
            m[j * n + i] = value;
        }
    }
    return jacobiEigen(m, n);
}

/**
 * Eigenvalues of a sample covariance drawn from a rank-1 spiked population.
 *
 * The population covariance is
 *
 *     Sigma = sigma^2 * I + theta^2 * v v^T,   |v| = 1,
 *
 * so every observation is \`x_k = sigma * g_k + theta * v * eta_k\` with
 * \`g_k\` a standard normal vector and \`eta_k\` a standard normal scalar.
 * The sample covariance \`M = X X^T / T\` is then diagonalised, which is
 * exactly the model whose largest eigenvalue performs the BBP transition.
 *
 * The Gaussian entries, the scalars \`eta\` and the spike direction \`v\`
 * are supplied by the caller, so the identical ensemble can be evaluated
 * by NumPy and by this module and the two spectra compared.
 *
 * @param {Float64Array|number[]} gaussian Standard normal entries, row-major, N x T.
 * @param {Float64Array|number[]} eta Standard normal scalars, one per sample.
 * @param {Float64Array|number[]} direction Unit spike direction, length N.
 * @param {number} n Matrix dimension N.
 * @param {number} t Number of samples T.
 * @param {number} theta Signal strength (population spike is theta^2).
 * @param {number} [sigma2] Population variance of the background.
 * @returns {Float64Array} Ascending eigenvalues of M.
 */
export function populationSpikeSample(
    gaussian,
    eta,
    direction,
    n,
    t,
    theta,
    sigma2 = 1.0,
) {
    const sigma = Math.sqrt(sigma2);
    const x = new Float64Array(n * t);
    for (let k = 0; k < t; k++) {
        const scale = theta * eta[k];
        for (let i = 0; i < n; i++) {
            x[i * t + k] = sigma * gaussian[i * t + k] + scale * direction[i];
        }
    }

    const m = new Float64Array(n * n);
    for (let i = 0; i < n; i++) {
        for (let j = i; j < n; j++) {
            let dot = 0;
            for (let k = 0; k < t; k++) dot += x[i * t + k] * x[j * t + k];
            const value = dot / t;
            m[i * n + j] = value;
            m[j * n + i] = value;
        }
    }
    return jacobiEigen(m, n);
}

/**
 * Tracy-Widom fluctuation scale of the largest eigenvalue.
 *
 * Uses the convention of `laboratory/python/lab_en/tiny_gpt.py`:
 * `tw_scale = sigma2 * q^(2/3) / T^(2/3)`.
 *
 * @param {number} lambdaMax Largest eigenvalue.
 * @param {number} mpUpper Upper bulk edge.
 * @param {number} q Aspect ratio N/T.
 * @param {number} sigma2 Population variance.
 * @param {number} nTokens Number of tokens T.
 * @returns {{scale: number, fluctuation: number, pValue: number}} Fluctuation data.
 */
export function tracyWidomFluctuation(lambdaMax, mpUpper, q, sigma2, nTokens) {
    const scale = (sigma2 * Math.pow(q, 2 / 3)) / Math.pow(nTokens, 2 / 3);
    const fluctuation = (lambdaMax - mpUpper) / Math.max(scale, 1e-12);
    return { scale, fluctuation, pValue: tracyWidomCdf(fluctuation) };
}

/**
 * Full RMT diagnostics for one layer of activations.
 *
 * This is the browser counterpart of `GPT2Probe.analyze_layer` in
 * `laboratory/python/lab_en/probe_real_gpt2.py`.  Every field of the
 * Python `LayerSpectrum` dataclass is reproduced with identical
 * semantics; the additional fields (Tracy-Widom fluctuation, KS
 * distance, entropy, participation ratio) are documented extensions.
 *
 * @param {number[][]} hidden Rows of activations: T tokens by H features.
 * @param {number} layer Layer index.
 * @param {{signalFactor?: number}} [options] Options.
 * @returns {object} Spectral diagnostics.
 */
export function analyzeLayer(hidden, layer, options = {}) {
    const signalFactor = options.signalFactor ?? 1.05;
    const T = hidden.length;
    const H = hidden[0] ? hidden[0].length : 0;
    const q = H / Math.max(T, 1);

    const empty = {
        layer,
        nTokens: T,
        hiddenDim: H,
        lambdaMax: 0,
        lambdaMin: 0,
        lambdaMean: 0,
        mpUpper: 0,
        mpLower: 0,
        q,
        signalDetected: false,
        bbpTheta: 0,
        spectralGap: 0,
        nBulkEigvals: 0,
        nOutlierEigvals: 0,
        sigma2: 0,
        trace: 0,
        twScale: 0,
        twFluctuation: 0,
        twPValue: 0,
        ksDistance: 0,
        entropy: 0,
        participationRatio: 0,
        eigenvalues: [],
    };
    if (T < 2 || H === 0) return empty;

    const { values } = spectrumOf(hidden);
    const positive = Array.from(values).filter((v) => v > 1e-12);
    if (positive.length === 0) return empty;

    const lambdaMax = positive[positive.length - 1];
    const lambdaMin = positive[0];
    const lambdaMean = positive.reduce((a, b) => a + b, 0) / positive.length;

    // sigma^2 estimator: mean of ALL eigenvalues (zeros included), as in
    // the Python probe. For q > 1 this is the correct MP variance.
    let trace = 0;
    for (const v of values) trace += v;
    let sigma2 = trace / H;
    if (sigma2 <= 0) sigma2 = lambdaMean;

    const [mpLower, mpUpper] = mpBounds(q, sigma2);
    const tw = tracyWidomFluctuation(lambdaMax, mpUpper, q, sigma2, T);

    let nBulk = 0;
    let nOutlier = 0;
    for (const v of positive) {
        if (v >= mpLower && v <= mpUpper) nBulk++;
        if (v > mpUpper) nOutlier++;
    }

    return {
        layer,
        nTokens: T,
        hiddenDim: H,
        lambdaMax,
        lambdaMin,
        lambdaMean,
        mpUpper,
        mpLower,
        q,
        signalDetected: lambdaMax > mpUpper * signalFactor,
        bbpTheta: lambdaMax / sigma2 - 1,
        spectralGap: lambdaMax - lambdaMin,
        nBulkEigvals: nBulk,
        nOutlierEigvals: nOutlier,
        sigma2,
        trace,
        twScale: tw.scale,
        twFluctuation: tw.fluctuation,
        twPValue: tw.pValue,
        ksDistance: ksDistanceToMP(values, q, sigma2),
        entropy: spectralEntropy(values),
        participationRatio: participationRatio(values),
        eigenvalues: Array.from(values),
    };
}

/**
 * Analyse every layer of a stacked activation tensor.
 *
 * @param {number[][][]} layers One array of rows per layer.
 * @param {{signalFactor?: number}} [options] Options.
 * @returns {object[]} Per-layer diagnostics.
 */
export function analyzeLayers(layers, options = {}) {
    return layers.map((hidden, i) => analyzeLayer(hidden, i, options));
}

/**
 * First layer at which the BBP signal separates from the bulk.
 *
 * Mirrors `PromptResult.bbp_transition_layer` of the Python probe.
 *
 * @param {object[]} layers Per-layer diagnostics.
 * @returns {number|null} Layer index or null.
 */
export function bbpTransitionLayer(layers) {
    for (const spec of layers) {
        if (spec.signalDetected) return spec.layer;
    }
    return null;
}
