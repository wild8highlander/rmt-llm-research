/**
 * worker.mjs — The model host of the browser laboratory.
 *
 * The worker owns transformers.js, the ONNX session and the decoding loop.
 * Keeping them off the main thread is what makes the laboratory usable:
 * the page keeps painting, the progress line keeps moving and the
 * three-dimensional figures keep rotating while 120 MB of weights are
 * downloaded and while the model is decoding.
 *
 * The worker never touches the DOM; it speaks a small message protocol
 * with `engine.mjs`:
 *
 *   page -> worker : { id, type: 'load' | 'measure', ... }
 *   worker -> page : { id, type: 'progress' | 'loaded' | 'result' | 'error' }
 *
 * @module worker
 */

import { loadTransformers, normaliseProgress, runMeasurement, setRemoteHost } from './engine.mjs';

/** @type {object|null} The transformers.js namespace. */
let transformers = null;

/** @type {Map<string, object>} Loaded models, keyed by `id|dtype|device`. */
const models = new Map();

/** @type {boolean} Set when the page asks for the run to stop. */
let aborted = false;

/**
 * Send one message to the page.
 *
 * @param {object} message Message payload.
 * @returns {void}
 */
function post(message) {
    self.postMessage(message);
}

/**
 * Handle a message of the page.
 *
 * @param {object} event Message event.
 * @returns {Promise<void>} Resolves when the request is answered.
 */
self.onmessage = async (event) => {
    const message = event.data;

    if (message.type === 'abort') {
        aborted = true;
        return;
    }

    try {
        if (message.type === 'load') {
            await loadModel(message);
        } else if (message.type === 'measure') {
            await runMeasure(message);
        }
    } catch (error) {
        post({
            id: message.id,
            type: 'error',
            message: String((error && error.message) || error),
        });
    }
};

/**
 * Download a model and create its ONNX session.
 *
 * @param {object} message Request message.
 * @returns {Promise<void>} Resolves when the model is ready.
 */
async function loadModel(message) {
    const { id, modelId, dtype, device, key, host } = message;
    const progress = (ratio, info) => {
        const normalised = normaliseProgress(ratio, info);
        post({ id, type: 'progress', ratio: normalised.ratio, info: normalised.info });
    };

    if (!transformers) {
        transformers = await loadTransformers(progress);
    }
    setRemoteHost(host);

    if (!models.has(key)) {
        const { AutoTokenizer, AutoModelForCausalLM } = transformers;
        const tokenizer = await AutoTokenizer.from_pretrained(modelId, {
            progress_callback: progress,
        });
        const model = await AutoModelForCausalLM.from_pretrained(modelId, {
            dtype,
            device,
            progress_callback: progress,
        });
        models.set(key, { modelId, dtype, device, tokenizer, model });
    }

    post({ id, type: 'loaded', payload: { modelId, dtype, device, key } });
}

/**
 * Run one measurement.
 *
 * @param {object} message Request message.
 * @returns {Promise<void>} Resolves when the measurement is finished.
 */
async function runMeasure(message) {
    const { id, key, options } = message;
    const bundle = models.get(key);
    if (!bundle) throw new Error('the model is not loaded');

    aborted = false;
    const signal = {
        get aborted() {
            return aborted;
        },
    };

    const result = await runMeasurement(transformers, bundle, { ...options, signal });
    post({ id, type: 'result', payload: result });
}
