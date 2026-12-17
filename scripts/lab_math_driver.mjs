/**
 * lab_math_driver.mjs — Node bridge for `scripts/verify_lab_math.py`.
 *
 * Reads a JSON job from stdin and prints the JSON result produced by the
 * browser laboratory core (`docs/lab/assets/rmt-core.mjs`).  Keeping the
 * bridge separate from the application code means the parity check runs
 * against exactly the modules the website ships.
 *
 * @module lab_math_driver
 */

import {
    mpBounds,
    mpDensity,
    mpCdf,
    mpCdfWithAtom,
    tracyWidomCdf,
    tracyWidomPdf,
    bbpCriticalTheta,
    bbpLambdaMax,
    bbpSignalSeparation,
    bbpIsSupercritical,
    bbpSample,
    populationSpikeSample,
    analyzeLayer,
} from '../docs/lab/assets/rmt-core.mjs';

const chunks = [];
for await (const chunk of process.stdin) chunks.push(chunk);
const job = JSON.parse(Buffer.concat(chunks).toString('utf8'));

const out = { mp: [], tw: [], bbp: [], spike: [], layers: [] };

for (const c of job.mp ?? []) {
    const [lo, hi] = mpBounds(c.q, c.sigma2);
    out.mp.push({
        q: c.q,
        sigma2: c.sigma2,
        lambda: c.lambda,
        lower: lo,
        upper: hi,
        density: mpDensity(c.lambda, c.q, c.sigma2),
        cdf: mpCdf(c.lambda, c.q, c.sigma2),
        cdfWithAtom: mpCdfWithAtom(c.lambda, c.q, c.sigma2),
    });
}

for (const c of job.tw ?? []) {
    out.tw.push({
        s: c.s,
        cdf: tracyWidomCdf(c.s),
        pdf: tracyWidomPdf(c.s),
    });
}

for (const c of job.bbp ?? []) {
    out.bbp.push({
        theta: c.theta,
        q: c.q,
        sigma2: c.sigma2,
        critical: bbpCriticalTheta(c.q),
        lambdaMax: bbpLambdaMax(c.theta, c.q, c.sigma2),
        separation: bbpSignalSeparation(c.theta, c.q, c.sigma2),
        supercritical: bbpIsSupercritical(c.theta, c.q),
    });
}

for (const c of job.spike ?? []) {
    const sigma2 = c.sigma2 ?? 1.0;
    const values = bbpSample(c.gaussian, c.n, c.t, c.theta, sigma2);
    const population = populationSpikeSample(
        c.gaussian,
        c.eta,
        c.direction,
        c.n,
        c.t,
        c.theta,
        sigma2,
    );
    out.spike.push({
        eigenvalues: Array.from(values),
        populationEigenvalues: Array.from(population),
    });
}

for (const c of job.layers ?? []) {
    const spec = analyzeLayer(c.hidden, c.layer);
    out.layers.push({
        layer: spec.layer,
        nTokens: spec.nTokens,
        hiddenDim: spec.hiddenDim,
        lambdaMax: spec.lambdaMax,
        lambdaMin: spec.lambdaMin,
        lambdaMean: spec.lambdaMean,
        mpUpper: spec.mpUpper,
        mpLower: spec.mpLower,
        q: spec.q,
        signalDetected: spec.signalDetected,
        bbpTheta: spec.bbpTheta,
        spectralGap: spec.spectralGap,
        nBulkEigvals: spec.nBulkEigvals,
        nOutlierEigvals: spec.nOutlierEigvals,
        sigma2: spec.sigma2,
        trace: spec.trace,
        twScale: spec.twScale,
        twFluctuation: spec.twFluctuation,
        twPValue: spec.twPValue,
        ksDistance: spec.ksDistance,
        entropy: spec.entropy,
        participationRatio: spec.participationRatio,
        eigenvalues: spec.eigenvalues,
    });
}

process.stdout.write(JSON.stringify(out));
