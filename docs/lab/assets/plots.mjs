/**
 * plots.mjs — Canvas 2D plots of the laboratory.
 *
 * All curves are computed from the measured spectra by `rmt-core.mjs`;
 * the Marchenko-Pastur and Tracy-Widom curves are the reference models of
 * the repository, drawn on top of the measurement for comparison.
 *
 * @module plots
 */

const COLORS = {
    background: '#0d1117',
    grid: '#1c2128',
    axis: '#7d8590',
    text: '#c9d1d9',
    accent: '#58a6ff',
    accentSoft: 'rgba(88, 166, 255, 0.18)',
    warn: '#f0883e',
    good: '#3fb950',
    purple: '#bc8cff',
};

/**
 * Prepare a canvas for drawing with a device-pixel-ratio aware size.
 *
 * @param {HTMLCanvasElement} canvas Target canvas.
 * @returns {{ctx: CanvasRenderingContext2D, w: number, h: number}} Drawing context.
 */
function prepare(canvas) {
    const ratio = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 480;
    const height = canvas.clientHeight || 260;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.fillStyle = COLORS.background;
    ctx.fillRect(0, 0, width, height);
    return { ctx, w: width, h: height };
}

/**
 * Draw the axis frame with ticks and labels.
 *
 * @param {CanvasRenderingContext2D} ctx Context.
 * @param {number} w Width.
 * @param {number} h Height.
 * @param {object} box Plot box.
 * @param {object} range Axis ranges.
 * @param {string} xLabel X axis label.
 * @param {string} yLabel Y axis label.
 */
function drawFrame(ctx, w, h, box, range, xLabel, yLabel) {
    ctx.strokeStyle = COLORS.grid;
    ctx.lineWidth = 1;
    for (let i = 0; i <= 5; i++) {
        const x = box.x + (i / 5) * box.w;
        ctx.beginPath();
        ctx.moveTo(x, box.y);
        ctx.lineTo(x, box.y + box.h);
        ctx.stroke();
        const y = box.y + box.h - (i / 5) * box.h;
        ctx.beginPath();
        ctx.moveTo(box.x, y);
        ctx.lineTo(box.x + box.w, y);
        ctx.stroke();
    }

    ctx.strokeStyle = COLORS.axis;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(box.x, box.y);
    ctx.lineTo(box.x, box.y + box.h);
    ctx.lineTo(box.x + box.w, box.y + box.h);
    ctx.stroke();

    ctx.fillStyle = COLORS.text;
    ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (let i = 0; i <= 5; i++) {
        const value = range.x0 + (i / 5) * (range.x1 - range.x0);
        const x = box.x + (i / 5) * box.w;
        ctx.fillText(formatNumber(value), x, box.y + box.h + 5);
    }
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let i = 0; i <= 4; i++) {
        const value = range.y0 + (i / 4) * (range.y1 - range.y0);
        const y = box.y + box.h - (i / 4) * box.h;
        ctx.fillText(formatNumber(value), box.x - 6, y);
    }
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText(xLabel, box.x + box.w / 2, box.y + box.h + 18);
    ctx.save();
    ctx.translate(4, 2);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();
}

/**
 * Format a number for axis labels.
 *
 * @param {number} value Value.
 * @returns {string} Formatted label.
 */
export function formatNumber(value) {
    if (!isFinite(value)) return '-';
    const abs = Math.abs(value);
    if (abs === 0) return '0';
    if (abs < 1e-3 || abs >= 1e5) return value.toExponential(1);
    if (abs < 1) return value.toFixed(4);
    if (abs < 10) return value.toFixed(3);
    return value.toFixed(2);
}

/**
 * Draw the eigenvalue spectrum of one layer with the MP reference.
 *
 * @param {HTMLCanvasElement} canvas Target canvas.
 * @param {object} spec Layer diagnostics (from `analyzeLayer`).
 * @param {object} [options] Plot options.
 * @returns {void}
 */
export function drawSpectrum(canvas, spec, options = {}) {
    const { ctx, w, h } = prepare(canvas);
    const box = { x: 52, y: 26, w: w - 68, h: h - 62 };
    const eigenvalues = (spec.eigenvalues ?? []).filter((v) => v > 0);
    if (!eigenvalues.length) {
        ctx.fillStyle = COLORS.text;
        ctx.font = '12px system-ui';
        ctx.textAlign = 'center';
        ctx.fillText('no measurement yet', w / 2, h / 2);
        return;
    }

    const xMax = Math.max(...eigenvalues) * 1.05;
    const xMin = 0;
    const positive = eigenvalues.filter((v) => v > 0);
    const yMax = Math.max(...positive) * 3;
    const range = { x0: xMin, x1: xMax, y0: 0, y1: yMax };
    const toX = (v) => box.x + ((v - xMin) / (xMax - xMin || 1)) * box.w;
    const toY = (v) => box.y + box.h - (v / (yMax || 1)) * box.h;

    drawFrame(ctx, w, h, box, range, 'lambda', 'rho(lambda)');

    // MP reference density (scaled to the measured spectrum).
    const q = spec.q;
    const sigma2 = spec.sigma2;
    const mpLower = spec.mpLower;
    const mpUpper = spec.mpUpper;
    const mpValues = [];
    for (let i = 0; i <= 200; i++) {
        const x = mpLower + ((i + 0.5) / 201) * (mpUpper - mpLower);
        mpValues.push({ x, d: mpDensityLocal(x, q, sigma2) });
    }
    const peak = Math.max(...mpValues.map((p) => p.d), 1e-12);
    const scale = (yMax * 0.55) / peak;

    ctx.beginPath();
    ctx.moveTo(toX(mpValues[0].x), toY(0));
    for (const point of mpValues) ctx.lineTo(toX(point.x), toY(point.d * scale));
    ctx.lineTo(toX(mpValues[mpValues.length - 1].x), toY(0));
    ctx.closePath();
    ctx.fillStyle = COLORS.accentSoft;
    ctx.fill();
    ctx.strokeStyle = COLORS.accent;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    mpValues.forEach((point, index) => {
        const px = toX(point.x);
        const py = toY(point.d * scale);
        if (index === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
    });
    ctx.stroke();

    // Measured eigenvalues as stems.
    ctx.strokeStyle = COLORS.purple;
    ctx.lineWidth = 1;
    eigenvalues.forEach((value) => {
        const x = toX(value);
        ctx.globalAlpha = 0.75;
        ctx.beginPath();
        ctx.moveTo(x, box.y + box.h);
        ctx.lineTo(x, toY(Math.min(value * 0.42, yMax)));
        ctx.stroke();
    });
    ctx.globalAlpha = 1;

    // Bulk edges.
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = COLORS.warn;
    for (const edge of [mpLower, mpUpper]) {
        if (edge < xMin || edge > xMax) continue;
        ctx.beginPath();
        ctx.moveTo(toX(edge), box.y);
        ctx.lineTo(toX(edge), box.y + box.h);
        ctx.stroke();
    }
    ctx.setLineDash([]);

    // Annotations.
    ctx.fillStyle = COLORS.text;
    ctx.font = '11px ui-monospace, monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText(
        `q=${spec.q.toFixed(3)}  sigma2=${spec.sigma2.toExponential(2)}  ` +
        `lambda_max=${spec.lambdaMax.toFixed(3)}  outliers=${spec.nOutlierEigvals}`,
        box.x + 8,
        box.y + box.h - 6,
    );
    ctx.textAlign = 'right';
    ctx.fillStyle = spec.signalDetected ? COLORS.good : COLORS.text;
    ctx.fillText(
        spec.signalDetected ? 'BBP signal separated' : 'inside MP bulk',
        box.x + box.w - 4,
        box.y + box.h - 6,
    );
}

/**
 * Local copy of the MP density (kept here to avoid a circular import).
 *
 * @param {number} lam Eigenvalue.
 * @param {number} q Aspect ratio.
 * @param {number} sigma2 Variance.
 * @returns {number} Density.
 */
function mpDensityLocal(lam, q, sigma2) {
    const sq = Math.sqrt(q);
    const lower = sigma2 * (1 - sq) ** 2;
    const upper = sigma2 * (1 + sq) ** 2;
    if (!(lam > lower && lam < upper) || lam <= 0) return 0;
    return Math.sqrt((upper - lam) * (lam - lower)) / (2 * Math.PI * sigma2 * lam * q);
}

/**
 * Draw the depth profile: normalised largest eigenvalue per layer.
 *
 * @param {HTMLCanvasElement} canvas Target canvas.
 * @param {object[]} layers Per-layer diagnostics.
 * @returns {void}
 */
export function drawDepthProfile(canvas, layers) {
    const { ctx, w, h } = prepare(canvas);
    const box = { x: 52, y: 26, w: w - 68, h: h - 62 };
    if (!layers.length) {
        ctx.fillStyle = COLORS.text;
        ctx.font = '12px system-ui';
        ctx.textAlign = 'center';
        ctx.fillText('no measurement yet', w / 2, h / 2);
        return;
    }

    const ratios = layers.map((spec) => (spec.mpUpper ? spec.lambdaMax / spec.mpUpper : 0));
    const yMax = Math.max(1.2, Math.max(...ratios) * 1.15);
    const range = { x0: 0, x1: layers.length - 1, y0: 0, y1: yMax };
    drawFrame(ctx, w, h, box, range, 'layer', 'lambda_max / lambda_MP+');

    // Detection threshold.
    const toY = (v) => box.y + box.h - (v / yMax) * box.h;
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = COLORS.warn;
    ctx.beginPath();
    ctx.moveTo(box.x, toY(1.05));
    ctx.lineTo(box.x + box.w, toY(1.05));
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.strokeStyle = COLORS.accent;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ratios.forEach((value, index) => {
        const x = box.x + (index / Math.max(ratios.length - 1, 1)) * box.w;
        const y = toY(value);
        if (index === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    });
    ctx.stroke();

    layers.forEach((spec, index) => {
        const x = box.x + (index / Math.max(layers.length - 1, 1)) * box.w;
        const y = toY(ratios[index]);
        ctx.fillStyle = spec.signalDetected ? COLORS.good : COLORS.accent;
        ctx.beginPath();
        ctx.arc(x, y, 2.8, 0, Math.PI * 2);
        ctx.fill();
    });
}

/**
 * Draw the Tracy-Widom CDF with the measured fluctuation marked.
 *
 * @param {HTMLCanvasElement} canvas Target canvas.
 * @param {number} fluctuation Measured Tracy-Widom fluctuation.
 * @param {number} pValue Corresponding CDF value.
 * @returns {void}
 */
export function drawTwCdf(canvas, fluctuation, pValue) {
    const { ctx, w, h } = prepare(canvas);
    const box = { x: 52, y: 26, w: w - 68, h: h - 62 };
    const xMin = -5;
    const xMax = 5;
    const range = { x0: xMin, x1: xMax, y0: 0, y1: 1 };
    const toX = (v) => box.x + ((v - xMin) / (xMax - xMin)) * box.w;
    const toY = (v) => box.y + box.h - v * box.h;

    drawFrame(ctx, w, h, box, range, 's', 'F_2(s)');

    ctx.strokeStyle = COLORS.purple;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    for (let i = 0; i <= 200; i++) {
        const s = xMin + (i / 200) * (xMax - xMin);
        const value = twCdfLocal(s);
        const x = toX(s);
        const y = toY(value);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    }
    ctx.stroke();

    if (isFinite(fluctuation)) {
        const x = toX(Math.max(xMin, Math.min(xMax, fluctuation)));
        const y = toY(pValue);
        ctx.strokeStyle = COLORS.warn;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(x, box.y + box.h);
        ctx.lineTo(x, y);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = COLORS.warn;
        ctx.beginPath();
        ctx.arc(x, y, 4, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = COLORS.text;
        ctx.font = '11px ui-monospace, monospace';
        ctx.textAlign = 'left';
        ctx.fillText(
            `s=${fluctuation.toFixed(3)}  F2=${pValue.toFixed(4)}`,
            Math.min(x + 8, box.x + box.w - 110),
            box.y + 16,
        );
    }
}

/**
 * Local copy of the Tracy-Widom CDF (see the note in mpDensityLocal).
 *
 * @param {number} s Argument.
 * @returns {number} CDF value.
 */
function twCdfLocal(s) {
    const table = [
        [-5, 0.00000013], [-4.5, 0.00000159], [-4, 0.0000161], [-3.5, 0.000131],
        [-3, 0.000777], [-2.5, 0.00343], [-2, 0.0117], [-1.5, 0.0317],
        [-1, 0.0697], [-0.5, 0.127], [0, 0.204], [0.5, 0.293], [1, 0.387],
        [1.5, 0.477], [2, 0.555], [2.5, 0.618], [3, 0.668], [3.5, 0.707],
        [4, 0.737], [4.5, 0.76], [5, 0.778],
    ];
    if (s <= table[0][0]) return table[0][1];
    if (s >= table[table.length - 1][0]) return table[table.length - 1][1];
    for (let i = 0; i < table.length - 1; i++) {
        const [s1, f1] = table[i];
        const [s2, f2] = table[i + 1];
        if (s1 <= s && s <= s2) return f1 + ((s - s1) / (s2 - s1)) * (f2 - f1);
    }
    return table[table.length - 1][1];
}
