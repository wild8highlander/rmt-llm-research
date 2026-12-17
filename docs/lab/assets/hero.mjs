/**
 * hero.mjs — Cinematic hero of the laboratory landing page.
 *
 * Nothing on the canvas is drawn by hand.  The stems that fall onto the
 * density are the actual eigenvalues of a rank-1 spiked sample covariance,
 * sampled and diagonalised in the browser with the same Jacobi solver the
 * laboratory uses.  The cyan curve is the Marchenko-Pastur density
 * evaluated by rmt-core.mjs; the golden column is the measured largest
 * eigenvalue that has left the bulk.
 *
 * The composition follows the brand artwork of the repository: a near-black
 * void, the cyan bulk, a single golden outlier and violet contours.
 *
 * @module hero
 */

import { mpBounds, mpDensity, populationSpikeSample } from './rmt-core.mjs';
import { makeRng, gaussianMatrix, normalVector } from './sampling.mjs';

/** Ensemble size of the measured spectrum: N dimensions, T samples. */
const HERO_DIM = 288;
const HERO_SAMPLES = 400;

/** Population spike amplitude; the population eigenvalue is 1 + theta^2. */
const HERO_THETA = 1.7;

/** Seconds between two independent samples of the spiked ensemble. */
const HERO_RESAMPLE = 4.2;

/**
 * Mount the hero animation on a canvas.
 *
 * @param {HTMLCanvasElement} canvas Target canvas.
 * @param {{compact?: boolean}} [options] Options.
 * @returns {{destroy: function(): void}} Handle.
 */
export function mountHero(canvas, options = {}) {
    const compact = options.compact ?? false;
    // Fraction of the canvas reserved for a text column on the left.
    const inset = options.inset ?? 0.06;
    const context = canvas.getContext('2d');
    const rng = makeRng(20260815);

    const state = {
        spectrum: new Float64Array(0),
        lambdaMax: 0,
        shownMax: 0,
        edge: 0,
        lower: 0,
        upper: 0,
        q: HERO_DIM / HERO_SAMPLES,
        started: performance.now(),
        lastSample: -HERO_RESAMPLE,
        pointer: { x: 0.5, y: 0.5 },
        reduced:
            typeof window.matchMedia === 'function' &&
            window.matchMedia('(prefers-reduced-motion: reduce)').matches,
    };

    const onPointer = (event) => {
        const rect = canvas.getBoundingClientRect();
        state.pointer.x = (event.clientX - rect.left) / rect.width;
        state.pointer.y = (event.clientY - rect.top) / rect.height;
    };
    canvas.addEventListener('pointermove', onPointer);

    const resize = () => {
        const ratio = Math.min(window.devicePixelRatio || 1, 2);
        const width = canvas.clientWidth || 900;
        const height = canvas.clientHeight || 460;
        canvas.width = Math.round(width * ratio);
        canvas.height = Math.round(height * ratio);
        context.setTransform(ratio, 0, 0, ratio, 0, 0);
    };
    resize();
    window.addEventListener('resize', resize);

    /**
     * Draw one independent sample of the spiked ensemble.
     *
     * @returns {void}
     */
    function resample() {
        const n = HERO_DIM;
        const t = HERO_SAMPLES;
        const gaussian = gaussianMatrix(n, t, rng);
        const eta = new Float64Array(t);
        for (let k = 0; k < t; k += 2) {
            const u = Math.max(rng(), 1e-12);
            const v = rng();
            const radius = Math.sqrt(-2 * Math.log(u));
            const angle = 2 * Math.PI * v;
            eta[k] = radius * Math.cos(angle);
            if (k + 1 < t) eta[k + 1] = radius * Math.sin(angle);
        }
        const direction = normalVector(n, rng);
        state.spectrum = populationSpikeSample(gaussian, eta, direction, n, t, HERO_THETA);
        state.lambdaMax = state.spectrum[state.spectrum.length - 1];
        if (!state.shownMax) state.shownMax = state.lambdaMax;
        const [lower, upper] = mpBounds(state.q);
        state.lower = lower;
        state.upper = upper;
        state.edge = upper;
    }

    resample();

    let frame = 0;

    /**
     * Draw one frame.
     *
     * @param {number} now Timestamp in milliseconds.
     * @returns {void}
     */
    function draw(now) {
        const elapsed = (now - state.started) / 1000;
        const width = canvas.clientWidth || 900;
        const height = canvas.clientHeight || 460;

        if (elapsed - state.lastSample > HERO_RESAMPLE && !state.reduced) {
            state.lastSample = elapsed;
            resample();
        }

        context.clearRect(0, 0, width, height);

        // Void with a faint brand grid.
        context.fillStyle = '#06090d';
        context.fillRect(0, 0, width, height);
        context.strokeStyle = 'rgba(22, 32, 46, 0.55)';
        context.lineWidth = 1;
        const step = compact ? 44 : 62;
        const offsetX = (state.pointer.x - 0.5) * 14;
        const offsetY = (state.pointer.y - 0.5) * 8;
        for (let x = offsetX % step; x < width; x += step) {
            context.beginPath();
            context.moveTo(x, 0);
            context.lineTo(x, height);
            context.stroke();
        }
        for (let y = offsetY % step; y < height; y += step) {
            context.beginPath();
            context.moveTo(0, y);
            context.lineTo(width, y);
            context.stroke();
        }

        // Violet contour rings, the brand device.
        context.save();
        context.globalCompositeOperation = 'screen';
        for (let ring = 0; ring < 3; ring++) {
            context.beginPath();
            context.ellipse(
                width * (inset + (0.95 - inset) * (0.54 + ring * 0.07)) + offsetX * 0.4,
                height * (0.30 + ring * 0.03) + offsetY * 0.4,
                width * (0.13 - ring * 0.03),
                height * (0.075 - ring * 0.016),
                -0.42,
                0,
                Math.PI * 2,
            );
            context.strokeStyle = `rgba(155, 123, 240, ${0.4 - ring * 0.1})`;
            context.lineWidth = 1.2;
            context.stroke();
        }
        context.restore();

        // Plot frame.
        const plotLeft = width * inset;
        const plotRight = width * 0.95;
        const baseline = height * 0.84;
        const peak = height * 0.56;
        const span = Math.max(state.shownMax, state.upper) * 1.07;
        // The axis starts slightly below zero so that the hard lower edge
        // of the Marchenko-Pastur density is drawn instead of being
        // clipped by the frame — the shape of the brand artwork.
        const axisMin = -0.05 * span;
        const toX = (value) =>
            plotLeft + ((value - axisMin) / (span - axisMin)) * (plotRight - plotLeft);

        // The measured outlier is eased towards its new position so that
        // the resampling of the ensemble reads as a live instrument.
        state.shownMax += (state.lambdaMax - state.shownMax) * 0.07;

        // Height scale: the Marchenko-Pastur peak of the current bulk.
        let densityMax = 1e-6;
        for (let i = 0; i <= 120; i++) {
            const fraction = i / 120;
            const density = mpDensity(
                state.lower + fraction * (state.upper - state.lower),
                state.q,
            );
            if (density > densityMax) densityMax = density;
        }
        const toY = (density) => baseline - (density / densityMax) * peak;

        // The Marchenko-Pastur density, in the brand cyan.
        context.save();
        context.shadowColor = 'rgba(42, 212, 230, 0.55)';
        context.shadowBlur = 18;
        context.beginPath();
        for (let i = 0; i <= 900; i++) {
            const fraction = i / 900;
            const lambda = state.lower + fraction * (state.upper - state.lower);
            const density = mpDensity(lambda, state.q);
            const x = toX(lambda);
            const y = toY(density);
            if (i === 0) context.moveTo(x, y);
            else context.lineTo(x, y);
        }
        context.strokeStyle = '#2ad4e6';
        context.lineWidth = 2.4;
        context.stroke();
        context.restore();

        // The bulk under the curve.
        context.save();
        context.beginPath();
        for (let i = 0; i <= 900; i++) {
            const fraction = i / 900;
            const lambda = state.lower + fraction * (state.upper - state.lower);
            const density = mpDensity(lambda, state.q);
            const x = toX(lambda);
            const y = toY(density);
            if (i === 0) context.moveTo(x, y);
            else context.lineTo(x, y);
        }
        context.lineTo(toX(state.upper), baseline);
        context.lineTo(toX(axisMin), baseline);
        context.closePath();
        const gradient = context.createLinearGradient(0, baseline - peak, 0, baseline);
        gradient.addColorStop(0, 'rgba(42, 212, 230, 0.22)');
        gradient.addColorStop(1, 'rgba(42, 212, 230, 0.01)');
        context.fillStyle = gradient;
        context.fill();
        context.restore();

        // The baseline of the instrument, drawn across the whole frame.
        context.save();
        context.strokeStyle = 'rgba(42, 212, 230, 0.35)';
        context.lineWidth = 1;
        context.beginPath();
        context.moveTo(plotLeft - 12, baseline);
        context.lineTo(plotRight + 8, baseline);
        context.stroke();
        context.restore();

        // The measured eigenvalues, falling onto the density.
        const spectrum = state.spectrum;
        const count = spectrum.length;
        context.save();
        for (let i = 0; i < count; i++) {
            const value = spectrum[i];
            if (value <= 0) continue;
            const outside = value > state.upper;
            const density = outside ? 0 : mpDensity(value, state.q);
            const x = toX(value);
            const top = toY(density);
            const phase = (elapsed * 0.5 + i * 0.035) % 3.4;
            const progress = Math.min(1, Math.max(0, phase / 1.5));
            const y = baseline - (baseline - top) * progress;
            const intensity = 0.22 + progress * 0.6;

            if (outside) {
                // The golden outlier: the measured lambda_max that has left
                // the bulk.
                const columnHeight = peak * 1.16;
                context.strokeStyle = `rgba(232, 176, 75, ${0.35 + intensity * 0.55})`;
                context.lineWidth = 2;
                context.beginPath();
                context.moveTo(x, baseline);
                context.lineTo(x, baseline - columnHeight * progress);
                context.stroke();
                context.save();
                context.shadowColor = 'rgba(232, 176, 75, 0.85)';
                context.shadowBlur = 22;
                context.fillStyle = `rgba(255, 216, 145, ${0.55 + intensity * 0.45})`;
                context.beginPath();
                context.arc(x, baseline - columnHeight * progress, 3.1, 0, Math.PI * 2);
                context.fill();
                context.restore();
                continue;
            }

            context.strokeStyle = `rgba(190, 226, 242, ${intensity * 0.5})`;
            context.lineWidth = 1;
            context.beginPath();
            context.moveTo(x, baseline);
            context.lineTo(x, y);
            context.stroke();
            context.fillStyle = `rgba(214, 240, 252, ${intensity})`;
            context.beginPath();
            context.arc(x, y, 1.5, 0, Math.PI * 2);
            context.fill();
        }
        context.restore();

        // The bulk edge.
        context.save();
        context.setLineDash([3, 5]);
        context.strokeStyle = 'rgba(155, 123, 240, 0.55)';
        context.lineWidth = 1;
        context.beginPath();
        context.moveTo(toX(state.upper), baseline + 6);
        context.lineTo(toX(state.upper), baseline - peak * 0.42);
        context.stroke();
        context.restore();

        // Instrument readout.
        const label = (text, x, y, colour, size) => {
            context.font = `${size}px 'JetBrains Mono', ui-monospace, monospace`;
            context.fillStyle = colour;
            context.fillText(text, x, y);
        };
        const hudSize = compact ? 10 : 11;
        label('N = 288   T = 400', plotLeft, height * 0.12, 'rgba(201, 209, 217, 0.55)', hudSize);
        label(
            `q = ${state.q.toFixed(2)}    theta = ${HERO_THETA.toFixed(2)}`,
            plotLeft,
            height * 0.12 + hudSize * 1.6,
            'rgba(201, 209, 217, 0.55)',
            hudSize,
        );
        label(
            `lambda+ = ${state.upper.toFixed(2)}`,
            toX(state.upper) - hudSize * 3.4,
            baseline - peak * 0.46,
            'rgba(155, 123, 240, 0.75)',
            hudSize,
        );
        label(
            `lambda_max = ${state.shownMax.toFixed(2)}`,
            Math.min(toX(state.shownMax) - hudSize * 7.4, plotRight - hudSize * 8),
            baseline + hudSize * 1.9,
            'rgba(255, 205, 120, 0.95)',
            hudSize,
        );

        // Vignette and grain.
        const vignette = context.createRadialGradient(
            width / 2,
            height / 2,
            Math.min(width, height) * 0.18,
            width / 2,
            height / 2,
            Math.max(width, height) * 0.78,
        );
        vignette.addColorStop(0, 'rgba(0,0,0,0)');
        vignette.addColorStop(1, 'rgba(0,0,0,0.62)');
        context.fillStyle = vignette;
        context.fillRect(0, 0, width, height);

        if (!state.reduced) {
            const grain = Math.floor(Math.random() * 18);
            context.fillStyle = `rgba(255,255,255,${grain / 10000})`;
            context.fillRect(0, 0, width, height);
        }

        if (!state.reduced) frame = requestAnimationFrame(draw);
    }

    frame = requestAnimationFrame(draw);

    return {
        destroy() {
            cancelAnimationFrame(frame);
            window.removeEventListener('resize', resize);
            canvas.removeEventListener('pointermove', onPointer);
        },
    };
}
