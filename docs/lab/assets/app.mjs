/**
 * app.mjs — User interface of the interactive RMT laboratory.
 *
 * Wires the measurement engine, the 2D plots and the 3D viewport to the
 * control panel.  Every number shown on screen comes from the tensors
 * produced by the running model; the interface states the provenance of
 * each figure.
 *
 * @module app
 */

import { LabEngine } from './engine.mjs';
import { drawSpectrum, drawDepthProfile, drawTwCdf, formatNumber } from './plots.mjs';
import { LabScene } from './scene3d.mjs';
import { mountHero } from './hero.mjs';

const state = {
    presets: null,
    engine: new LabEngine(),
    scene: null,
    measurement: null,
    abort: null,
    ticker: null,
    view: 'measurement',
    layerIndex: 0,
};

/**
 * Query an element by id.
 *
 * @param {string} id Element id.
 * @returns {HTMLElement} Element.
 */
const el = (id) => document.getElementById(id);

/**
 * Set the status line.
 *
 * @param {string} message Message.
 * @param {string} [kind] One of info, busy, ok, error.
 * @returns {void}
 */
function setStatus(message, kind = 'info') {
    const status = el('status');
    status.textContent = message;
    status.className = `lab-status lab-status-${kind}`;
}

/**
 * Move the progress bar of the panel.
 *
 * @param {number|null} ratio Progress in [0, 1]; `null` hides the bar.
 * @returns {void}
 */
function setProgress(ratio) {
    const wrap = el('progress-wrap');
    const bar = el('progress-bar');
    if (!wrap || !bar) return;
    if (ratio === null || ratio === undefined) {
        wrap.classList.remove('is-active');
        return;
    }
    wrap.classList.add('is-active');
    bar.style.width = `${Math.max(2, Math.min(100, ratio * 100)).toFixed(1)}%`;
}

/**
 * Format bytes for the model catalogue.
 *
 * @param {number} bytes Size in bytes.
 * @returns {string} Human readable size.
 */
function formatBytes(bytes) {
    if (!bytes) return '-';
    const mb = bytes / 1e6;
    return mb >= 1000 ? `${(mb / 1000).toFixed(2)} GB` : `${mb.toFixed(0)} MB`;
}

/**
 * Fill the model selector with the catalogue.
 *
 * @returns {void}
 */
function fillModels() {
    const select = el('model-select');
    select.innerHTML = '';
    for (const model of state.presets.models) {
        const option = document.createElement('option');
        option.value = model.id;
        option.textContent = `${model.label} — ${model.layers} layers, ${formatBytes(model.approxBytes)}`;
        select.appendChild(option);
    }
    const info = state.presets.models.find((m) => m.id === select.value);
    el('model-note').textContent = info ? info.note : '';
    el('model-geometry').textContent = info
        ? `hidden=${info.hidden}  kv-dim=${info.kvDim}  context=${info.context}`
        : '';
}

/**
 * Parse a repository reference into a model id and an optional host.
 *
 * Accepts a bare model id (`gpt2`, `org/name`), a repository URL
 * (`https://huggingface.co/org/name`), a deep link
 * (`https://huggingface.co/org/name/tree/main`) and any mirror of the hub —
 * the mirror host is honoured, the model id is read from the path.
 *
 * @param {string} value What the user typed.
 * @returns {{modelId: string, host: string|null}|null} Parsed reference, or
 *   null when the text is not a repository at all.
 */
export function parseRepository(value) {
    const text = String(value || '').trim();
    if (!text) return null;

    if (/^https?:\/\//i.test(text)) {
        let url;
        try {
            url = new URL(text);
        } catch (error) {
            return null;
        }
        const parts = url.pathname.split('/').filter(Boolean);
        const stop = parts.findIndex((part) =>
            ['tree', 'blob', 'resolve', 'commit', 'releases'].includes(part));
        // A deep link carries the repository before the marker; a plain link
        // carries it in the first two segments.
        const repo = stop >= 0 ? parts.slice(0, stop) : parts.slice(0, 2);
        if (repo.length === 0) return null;
        const modelId = repo.length === 1 ? repo[0] : `${repo[0]}/${repo[1]}`;
        const hub = url.hostname === 'huggingface.co' || url.hostname === 'hf.co';
        return { modelId, host: hub ? null : url.origin };
    }

    const parts = text.split('/').filter(Boolean);
    if (parts.length === 1) return { modelId: parts[0], host: null };
    if (parts.length >= 2) return { modelId: `${parts[0]}/${parts[1]}`, host: null };
    return null;
}

/**
 * Explain a failed download in the terms of the repository that failed.
 *
 * @param {Error} error The error thrown by the runtime.
 * @param {string} modelId The repository that was asked for.
 * @returns {string} A sentence the visitor can act on.
 */
function explainLoadFailure(error, modelId) {
    const message = String((error && error.message) || error);
    if (/onnx|model\.onnx|Unable to load/i.test(message)) {
        const mirror = modelId.includes('/') ? `onnx-community/${modelId.split('/')[1]}` : `onnx-community/${modelId}`;
        return (
            `The repository ${modelId} has no ONNX export. ` +
            `The laboratory measures ONNX graphs — try ${mirror} or another ` +
            `onnx-community mirror of the same model.`
        );
    }
    if (/404|not found|404 Not Found/i.test(message)) {
        return `The repository ${modelId} was not found. Check the name, or paste the full URL of the model page.`;
    }
    if (/Failed to fetch|NetworkError|ERR_/i.test(message)) {
        return `The weights could not be fetched: the repository host is unreachable from this browser.`;
    }
    return message;
}

/**
 * Fill the preset buttons with the repository scenarios.
 *
 * @returns {void}
 */
function fillPresets() {
    const container = el('preset-list');
    container.innerHTML = '';
    for (const scenario of state.presets.scenarios) {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'lab-chip';
        button.title = scenario.description ?? '';
        button.textContent = scenario.id;
        button.addEventListener('click', () => {
            el('prompt-input').value = scenario.prompts[0] ?? '';
            const params = scenario.params ?? {};
            if (params.temperature !== null && params.temperature !== undefined) {
                el('temperature').value = String(params.temperature);
                el('temperature-value').textContent = Number(params.temperature).toFixed(2);
            }
            if (params.maxTokens) {
                el('max-tokens').value = String(Math.min(params.maxTokens, 256));
                el('max-tokens-value').textContent = el('max-tokens').value;
            }
            setStatus(`Preset ${scenario.id} loaded: ${scenario.name}`, 'info');
        });
        container.appendChild(button);
    }
}

/**
 * Wire a slider to its value label.
 *
 * @param {string} id Slider id.
 * @param {function(number): string} [format] Value formatter.
 * @returns {void}
 */
function bindSlider(id, format = (v) => v) {
    const slider = el(id);
    const label = el(`${id}-value`);
    const update = () => {
        label.textContent = format(Number(slider.value));
    };
    slider.addEventListener('input', update);
    update();
}

/**
 * Switch the visible panel.
 *
 * @param {string} view Panel id.
 * @returns {void}
 */
function showView(view) {
    state.view = view;
    for (const button of document.querySelectorAll('.lab-tab')) {
        button.classList.toggle('active', button.dataset.view === view);
    }
    for (const panel of document.querySelectorAll('.lab-view')) {
        panel.classList.toggle('active', panel.id === `view-${view}`);
    }
    if (view === 'spectrum' && state.measurement) renderSpectrum();
    if (view === 'depth' && state.measurement) renderDepth();
    if (view === 'tw' && state.measurement) renderTw();
}

/**
 * Render the per-layer spectrum plot.
 *
 * @returns {void}
 */
function renderSpectrum() {
    if (!state.measurement) return;
    const layers = state.measurement.layers;
    const index = Math.min(state.layerIndex, layers.length - 1);
    drawSpectrum(el('spectrum-canvas'), layers[index]);
}

/**
 * Render the depth profile plot.
 *
 * @returns {void}
 */
function renderDepth() {
    if (!state.measurement) return;
    drawDepthProfile(el('depth-canvas'), state.measurement.layers);
}

/**
 * Render the Tracy-Widom plot.
 *
 * @returns {void}
 */
function renderTw() {
    if (!state.measurement) return;
    const layers = state.measurement.layers;
    const index = Math.min(state.layerIndex, layers.length - 1);
    drawTwCdf(el('tw-canvas'), layers[index].twFluctuation, layers[index].twPValue);
}

/**
 * Fill the layer table.
 *
 * @returns {void}
 */
function renderLayerTable() {
    const body = el('layers-body');
    body.innerHTML = '';
    const layers = state.measurement.layers;
    for (const spec of layers) {
        const row = document.createElement('tr');
        if (spec.signalDetected) row.className = 'signal';
        row.innerHTML =
            `<td>${spec.layer}</td>` +
            `<td>${formatNumber(spec.lambdaMax)}</td>` +
            `<td>${formatNumber(spec.mpUpper)}</td>` +
            `<td>${spec.q.toFixed(3)}</td>` +
            `<td>${spec.nOutlierEigvals}</td>` +
            `<td>${spec.twFluctuation.toFixed(2)}</td>` +
            `<td>${spec.twPValue.toFixed(4)}</td>` +
            `<td>${spec.ksDistance.toFixed(4)}</td>` +
            `<td>${spec.entropy.toFixed(3)}</td>`;
        body.appendChild(row);
    }
}

/**
 * Fill the summary panel.
 *
 * @returns {void}
 */
function renderSummary() {
    const result = state.measurement;
    const layers = result.layers;
    const ks = layers.map((spec) => spec.ksDistance);
    const tw = layers.map((spec) => spec.twFluctuation);
    const entropies = layers.map((spec) => spec.entropy);

    el('summary').innerHTML =
        `<div class="lab-summary-grid">` +
        `<div><span class="lab-summary-label">model</span><span class="lab-summary-value">${result.modelId}</span></div>` +
        `<div><span class="lab-summary-label">weights</span><span class="lab-summary-value">${result.dtype} / ${result.device}</span></div>` +
        `<div><span class="lab-summary-label">tensors analysed</span><span class="lab-summary-value">${result.source} projections, ${result.tokenCount} tokens</span></div>` +
        `<div><span class="lab-summary-label">layers</span><span class="lab-summary-value">${layers.length}</span></div>` +
        `<div><span class="lab-summary-label">BBP transition layer</span><span class="lab-summary-value">${result.bbpLayer ?? 'none'}</span></div>` +
        `<div><span class="lab-summary-label">max KS distance to MP</span><span class="lab-summary-value">${Math.max(...ks).toFixed(4)}</span></div>` +
        `<div><span class="lab-summary-label">Tracy-Widom range</span><span class="lab-summary-value">${Math.min(...tw).toFixed(2)} … ${Math.max(...tw).toFixed(2)}</span></div>` +
        `<div><span class="lab-summary-label">spectral entropy range</span><span class="lab-summary-value">${Math.min(...entropies).toFixed(3)} … ${Math.max(...entropies).toFixed(3)}</span></div>` +
        `<div><span class="lab-summary-label">wall clock</span><span class="lab-summary-value">${(result.elapsedMs / 1000).toFixed(2)} s</span></div>` +
        `<div><span class="lab-summary-label">generated tokens</span><span class="lab-summary-value">${result.generatedTokens}</span></div>` +
        `</div>`;

    el('sample-text').textContent = result.fullText;
    el('sample-meta').textContent =
        `seed ${result.meta.seed} · temperature ${result.meta.temperature} · ` +
        `top_p ${result.meta.topP} · top_k ${result.meta.topK} · measured ${result.meta.analysedAt}`;
}

/**
 * Run a measurement.
 *
 * @returns {Promise<void>} Resolves when the measurement is finished.
 */
async function run() {
    const typed = el('model-input').value.trim();
    const parsed = parseRepository(typed);
    if (typed && !parsed) {
        setStatus(
            'That is not a repository: paste a model id (owner/name) or the URL of the model page.',
            'error',
        );
        return;
    }
    const modelId = parsed ? parsed.modelId : el('model-select').value;
    const host = parsed ? parsed.host : null;
    const dtype = el('dtype-select').value;
    const device = el('device-select').value;
    const prompt = el('prompt-input').value.trim();
    if (!prompt) {
        setStatus('Enter a prompt first — the laboratory measures real activations.', 'error');
        return;
    }

    const startedAt = Date.now();
    el('run-btn').disabled = true;
    state.abort = new AbortController();
    setStatus('Loading model weights from the HuggingFace CDN…', 'busy');
    setProgress(0);

    try {
        const bundle = await state.engine.load(
            { modelId, dtype, device, host },
            (ratio, info) => {
                if (!info) return;
                if (info.status === 'progress' && info.total) {
                    setStatus(`Downloading ${info.file ?? 'weights'} — ${Math.round(ratio * 100)}%`, 'busy');
                    setProgress(ratio);
                } else if (info.status === 'done') {
                    setStatus(`Loaded ${info.file ?? 'weights'}`, 'busy');
                } else if (info.status) {
                    setStatus(String(info.status), 'busy');
                }
            },
        );

        setStatus('Running the model and measuring every layer…', 'busy');
        const ticker = setInterval(() => {
            const seconds = ((Date.now() - startedAt) / 1000).toFixed(1);
            setStatus(`Running the model and measuring every layer — ${seconds} s`, 'busy');
            setProgress(0.85);
        }, 500);
        state.ticker = ticker;
        const measurement = await state.engine.measure(bundle, {
            prompt,
            maxNewTokens: Number(el('max-tokens').value),
            temperature: Number(el('temperature').value),
            topP: Number(el('top-p').value),
            topK: Number(el('top-k').value),
            seed: Number(el('seed').value),
            segments: Number(el('segments').value),
            source: el('source-select').value,
            signal: state.abort.signal,
        });

        state.measurement = measurement;
        state.layerIndex = 0;
        el('layer-select').innerHTML = measurement.layers
            .map((spec) => `<option value="${spec.layer}">layer ${spec.layer}</option>`)
            .join('');

        renderSummary();
        renderLayerTable();
        renderSpectrum();
        renderDepth();
        renderTw();
        state.scene?.setData(measurement, state.presets.constants);
        setStatus(
            `Measured ${measurement.layers.length} layers of ${measurement.modelId} in ` +
            `${(measurement.elapsedMs / 1000).toFixed(1)} s.`,
            'ok',
        );
    } catch (error) {
        console.error(error);
        setStatus(explainLoadFailure(error, modelId), 'error');
    } finally {
        if (state.ticker) clearInterval(state.ticker);
        state.ticker = null;
        el('run-btn').disabled = false;
        state.abort = null;
        setProgress(null);
    }
}

/**
 * Boot the application.
 *
 * @returns {Promise<void>} Resolves when the interface is ready.
 */
async function init() {
    const response = await fetch('assets/presets.json');
    state.presets = await response.json();

    fillModels();
    fillPresets();

    bindSlider('temperature', (v) => v.toFixed(2));
    bindSlider('top-p', (v) => v.toFixed(2));
    bindSlider('top-k', (v) => String(v));
    bindSlider('max-tokens', (v) => String(v));
    bindSlider('segments', (v) => String(v));

    el('model-select').addEventListener('change', fillModels);
    el('model-input').addEventListener('change', () => {
        const parsed = parseRepository(el('model-input').value);
        const note = el('model-note');
        if (!parsed) {
            note.textContent = '';
            return;
        }
        note.textContent = parsed.host
            ? `will be measured from ${parsed.modelId} via ${parsed.host}`
            : `will be measured from ${parsed.modelId}`;
    });
    el('run-btn').addEventListener('click', run);
    el('stop-btn').addEventListener('click', () => {
        state.abort?.abort();
        state.engine.abort();
        setStatus('Measurement stopped.', 'info');
    });
    el('layer-select').addEventListener('change', () => {
        state.layerIndex = Number(el('layer-select').value);
        renderSpectrum();
        renderTw();
    });
    el('source-select').addEventListener('change', () => {
        if (state.measurement) run();
    });

    for (const button of document.querySelectorAll('.lab-tab')) {
        button.addEventListener('click', () => showView(button.dataset.view));
    }

    const scene = new LabScene(el('lab3d'));
    state.scene = scene;
    // Expose the application state for debugging and automated checks.
    window.__rmtLab = state;

    el('film-toggle').addEventListener('change', (event) => {
        scene.setPostEnabled(event.target.checked);
    });

    const heroCanvas = el('lab-hero');
    // The instrument sits on the right half; the headline owns the left.
    if (heroCanvas) mountHero(heroCanvas, { inset: 0.46 });
    el('colormap-select').addEventListener('change', (event) => {
        scene.setColormap(event.target.value);
    });
    el('wireframe-toggle').addEventListener('change', (event) => {
        scene.setWireframe(event.target.checked);
    });
    for (const button of document.querySelectorAll('[data-scene]')) {
        button.addEventListener('click', () => {
            scene.setMode(button.dataset.scene);
            for (const other of document.querySelectorAll('[data-scene]')) {
                other.classList.toggle('active', other === button);
            }
        });
    }

    showView('measurement');
    setStatus(
        'Ready. Choose a model and press "Measure" — the weights are downloaded from the ' +
        'HuggingFace CDN and run locally in your browser.',
        'info',
    );
}

init().catch((error) => {
    console.error(error);
    setStatus(`Initialisation failed: ${error.message}`, 'error');
});
