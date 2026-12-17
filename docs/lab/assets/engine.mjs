/**
 * engine.mjs — Measurement engine of the browser laboratory.
 *
 * Runs a *real* pretrained language model in the browser through
 * transformers.js (ONNX Runtime Web), drives the decoding loop itself so
 * that the key/value tensors of every layer are observable, and turns
 * those tensors into the RMT diagnostics of `rmt-core.mjs`.
 *
 * What is measured
 * ----------------
 * The ONNX exports published on the HuggingFace Hub expose the logits and
 * the key/value cache of every layer — the residual hidden states are not
 * part of the public graph.  The laboratory therefore analyses the
 * per-layer key and value projections, which are genuine activations of
 * the network: for a prompt of T tokens the key matrix of layer l is a
 * T x (n_kv_heads * head_dim) matrix whose column covariance is a real
 * random-matrix observable.  Everything reported by the application is
 * computed from those tensors; nothing is simulated.
 *
 * @module engine
 */

import { analyzeLayer, mpBounds, mpDensity, tracyWidomCdf } from './rmt-core.mjs';

/** Version of transformers.js used by the laboratory. */
export const TRANSFORMERS_VERSION = '4.3.2';

/** CDN build of transformers.js (browser ESM). */
export const TRANSFORMERS_URL =
    `https://cdn.jsdelivr.net/npm/@huggingface/transformers@${TRANSFORMERS_VERSION}`;

/** Host the model repository is served from (null = the default). */
let remoteHost = null;

/**
 * Point the model download at another repository host.
 *
 * The laboratory measures whatever the user points it at, so a mirror of the
 * Hugging Face hub — `hf-mirror.com` and friends — works as well as the
 * hub itself: the mirror keeps the layout of the hub.
 *
 * @param {string|null} host Origin of the mirror, or null for the default.
 * @returns {void}
 */
export function setRemoteHost(host) {
    remoteHost = host || null;
}

/**
 * Apply the configured repository host to a transformers.js namespace.
 *
 * @param {object} lib The transformers.js namespace.
 * @returns {void}
 */
function applyRemoteHost(lib) {
    if (!remoteHost || !lib || !lib.env) return;
    lib.env.remoteHost = remoteHost;
    lib.env.remotePathTemplate = '{model}/resolve/{revision}/';
}

/**
 * Load transformers.js and configure it for browser use.
 *
 * @param {function(number, object): void} [onProgress] Progress callback.
 * @returns {Promise<object>} The transformers.js module namespace.
 */
export async function loadTransformers(onProgress) {
    const lib = await import(TRANSFORMERS_URL);
    lib.env.allowLocalModels = false;
    lib.env.useBrowserCache = true;
    applyRemoteHost(lib);
    if (lib.env.backends?.onnx?.wasm) {
        lib.env.backends.onnx.wasm.numThreads = 1;
    }
    if (onProgress) onProgress(0, { status: 'transformers.js loaded' });
    return lib;
}

/**
 * Normalise the progress callback of transformers.js.
 *
 * Version 3 of the library called the callback with `(ratio, info)`,
 * version 4 calls it with a single data object.  The laboratory accepts
 * both and always works with a fraction in [0, 1] and a data object.
 *
 * @param {number|object} ratio First argument of the callback.
 * @param {object} [info] Second argument of the callback.
 * @returns {{ratio: number, info: object|null}} Normalised progress.
 */
export function normaliseProgress(ratio, info) {
    const data =
        info && typeof info === 'object'
            ? info
            : ratio && typeof ratio === 'object'
              ? ratio
              : null;
    if (!data) return { ratio: typeof ratio === 'number' ? ratio : 0, info: null };
    const fraction =
        typeof data.progress === 'number'
            ? data.progress
            : data.total
              ? data.loaded / data.total
              : 0;
    return { ratio: fraction, info: data };
}

/**
 * Small deterministic PRNG (mulberry32) so that a run can be repeated.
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
 * Sample one token from the logits of the last position.
 *
 * Implements temperature, top-k and nucleus (top-p) filtering — the same
 * knobs the Python laboratory exposes in `parameters.py`.
 *
 * @param {ArrayLike<number>} logits Logits of the last position.
 * @param {{temperature?: number, topP?: number, topK?: number}} options Sampling options.
 * @param {function(): number} rng Random generator.
 * @returns {number} Sampled token id.
 */
export function sampleToken(logits, options, rng) {
    const temperature = Math.max(options.temperature ?? 0.7, 1e-5);
    const topP = options.topP ?? 1.0;
    const topK = options.topK ?? 0;

    const n = logits.length;
    const scaled = new Float64Array(n);
    let max = -Infinity;
    for (let i = 0; i < n; i++) {
        scaled[i] = logits[i] / temperature;
        if (scaled[i] > max) max = scaled[i];
    }
    let sum = 0;
    for (let i = 0; i < n; i++) {
        scaled[i] = Math.exp(scaled[i] - max);
        sum += scaled[i];
    }
    for (let i = 0; i < n; i++) scaled[i] /= sum;

    // Sort indices by probability (descending).
    const order = Array.from({ length: n }, (_, i) => i);
    order.sort((a, b) => scaled[b] - scaled[a]);

    let limit = order.length;
    if (topK > 0) limit = Math.min(limit, topK);

    // Nucleus filter.
    if (topP < 1.0) {
        let cumulative = 0;
        for (let i = 0; i < order.length; i++) {
            cumulative += scaled[order[i]];
            if (cumulative >= topP) {
                limit = Math.min(limit, i + 1);
                break;
            }
        }
    }

    let mass = 0;
    for (let i = 0; i < limit; i++) mass += scaled[order[i]];
    let target = rng() * mass;
    for (let i = 0; i < limit; i++) {
        target -= scaled[order[i]];
        if (target <= 0) return order[i];
    }
    return order[limit - 1];
}

/**
 * Extract the key/value cache tensors of a model output.
 *
 * @param {object} outputs Raw output object of a transformers.js forward pass.
 * @returns {Record<string, object>} Map from `past_key_values.N.key` to tensor.
 */
export function extractPast(outputs) {
    const past = {};
    for (const key of Object.keys(outputs)) {
        if (!key.startsWith('present.')) continue;
        past['past_key_values.' + key.slice('present.'.length)] = outputs[key];
    }
    return past;
}

/**
 * Reshape a key/value cache tensor into token rows.
 *
 * The cache tensor has shape [batch, kv_heads, seq, head_dim]; every token
 * is represented by the concatenation of its per-head vectors.
 *
 * @param {object} tensor Cache tensor.
 * @returns {number[][]} Rows: one vector of length kv_heads * head_dim per token.
 */
export function tensorToRows(tensor) {
    const [batch, heads, seq, dim] = tensor.dims;
    const data = tensor.data;
    const rows = [];
    for (let t = 0; t < seq; t++) {
        const row = new Array(heads * dim);
        for (let h = 0; h < heads; h++) {
            // Batch index 0: the cache tensor is laid out as
            // [batch, kv_heads, seq, head_dim] and the laboratory works
            // with a single sequence.
            const base = (h * seq * dim) + (t * dim);
            for (let d = 0; d < dim; d++) row[h * dim + d] = data[base + d];
        }
        rows.push(row);
    }
    return rows;
}

/**
 * Inner product of a row and a vector.
 *
 * @param {number[]} row Row of the activation matrix.
 * @param {number[]} vector Direction.
 * @returns {number} Scalar product.
 */
function dot(row, vector) {
    let sum = 0;
    for (let i = 0; i < vector.length; i++) sum += row[i] * vector[i];
    return sum;
}

/**
 * Principal components of the activation matrix via power iteration.
 *
 * Used for the 3D manifold view.  The eigenvectors are computed with a
 * deflation scheme on the covariance matrix, which is numerically stable
 * for the small, well-behaved spectra of the laboratory.
 *
 * @param {number[][]} rows Rows of observations (tokens x features).
 * @param {number} k Number of components.
 * @returns {{values: number[], vectors: number[][]}} Eigenvalues and eigenvectors.
 */
export function principalComponents(rows, k) {
    const T = rows.length;
    const H = rows[0].length;
    const mean = new Float64Array(H);
    for (const row of rows) for (let j = 0; j < H; j++) mean[j] += row[j];
    for (let j = 0; j < H; j++) mean[j] /= T;

    const centred = rows.map((row) => row.map((v, j) => v - mean[j]));

    const values = [];
    const vectors = [];
    let residual = centred;

    for (let c = 0; c < k; c++) {
        let vector = new Float64Array(H);
        for (let i = 0; i < H; i++) vector[i] = Math.sin(i + 1) + 0.1 * c;

        let value = 0;
        for (let iter = 0; iter < 120; iter++) {
            const next = new Float64Array(H);
            for (const row of residual) {
                let dot = 0;
                for (let j = 0; j < H; j++) dot += row[j] * vector[j];
                for (let j = 0; j < H; j++) next[j] += dot * row[j];
            }
            let norm = 0;
            for (let j = 0; j < H; j++) norm += next[j] * next[j];
            norm = Math.sqrt(norm);
            if (norm < 1e-14) break;
            for (let j = 0; j < H; j++) next[j] /= norm;

            // Deflate against the components already found.
            for (const previous of vectors) {
                let projection = 0;
                for (let j = 0; j < H; j++) projection += next[j] * previous[j];
                for (let j = 0; j < H; j++) next[j] -= projection * previous[j];
            }
            let norm2 = 0;
            for (let j = 0; j < H; j++) norm2 += next[j] * next[j];
            norm2 = Math.sqrt(norm2);
            if (norm2 < 1e-14) break;
            for (let j = 0; j < H; j++) next[j] /= norm2;
            vector = next;

            // Rayleigh quotient.
            let rayleigh = 0;
            for (const row of residual) {
                let dot = 0;
                for (let j = 0; j < H; j++) dot += row[j] * vector[j];
                for (let j = 0; j < H; j++) rayleigh += dot * vector[j] * row[j];
            }
            value = rayleigh / T;
        }

        values.push(value);
        vectors.push(Array.from(vector));

        // Deflate the residual for the next component.
        residual = residual.map((row) => {
            const out = new Array(H);
            for (let j = 0; j < H; j++) {
                let projection = 0;
                for (const v of vectors) {
                    let dot = 0;
                    for (let m = 0; m < H; m++) dot += row[m] * v[m];
                    projection += dot * v[j];
                }
                out[j] = row[j] - projection;
            }
            return out;
        });
    }

    return { values, vectors };
}

/**
 * The measurement engine: loads models and turns prompts into spectra.
 */

/**
 * Load a model and its tokenizer in the current thread.
 *
 * This is the fallback path of {@link LabEngine} for the rare case in
 * which a module worker cannot be started.
 *
 * @param {{modelId: string, dtype: string, device: string}} options Model options.
 * @param {object} transformers The transformers.js namespace.
 * @param {function(number, object): void} [onProgress] Progress callback.
 * @returns {Promise<object>} The model bundle.
 */
async function loadInline(options, transformers, onProgress) {
    const { AutoTokenizer, AutoModelForCausalLM } = transformers;
    const progress = (ratio, info) => {
        if (onProgress) onProgress(ratio, info);
    };
    const tokenizer = await AutoTokenizer.from_pretrained(options.modelId, {
        progress_callback: progress,
    });
    const model = await AutoModelForCausalLM.from_pretrained(options.modelId, {
        dtype: options.dtype,
        device: options.device,
        progress_callback: progress,
    });
    return { ...options, tokenizer, model };
}

export async function runMeasurement(transformers, bundle, options) {
    const {
        prompt,
        maxNewTokens = 24,
        temperature = 0.7,
        topP = 0.9,
        topK = 0,
        seed = 42,
        segments = 8,
        source = 'key',
        signal,
    } = options;

    const { tokenizer, model } = bundle;
    const rng = makeRng(seed);
    const started = performance.now();

    const encoded = tokenizer(prompt, { return_tensors: 'js' });
    const promptIds = encoded.input_ids.tolist()[0].map(Number);

    let outputs = await model(encoded);
    let past = extractPast(outputs);

    const generated = [];
    const textTokens = [];
    let pastLength = promptIds.length;

    for (let step = 0; step < maxNewTokens; step++) {
        if (signal?.aborted) break;
        const logits = outputs.logits;
        const width = logits.dims[2];
        const offset = (logits.dims[1] - 1) * width;
        const last = [];
        for (let i = 0; i < width; i++) last.push(logits.data[offset + i]);

        const token = sampleToken(last, { temperature, topP, topK }, rng);
        generated.push(token);
        textTokens.push(token);

        const nextId = BigInt64Array.from([BigInt(token)]);
        const attention = new BigInt64Array(pastLength + 1).fill(1n);
        const position = new BigInt64Array([BigInt(pastLength)]);

        outputs = await model({
            input_ids: new transformers.Tensor('int64', nextId, [1, 1]),
            attention_mask: new transformers.Tensor('int64', attention, [1, pastLength + 1]),
            position_ids: new transformers.Tensor('int64', position, [1, 1]),
            past_key_values: past,
        });
        past = extractPast(outputs);
        pastLength += 1;
    }

    const elapsed = performance.now() - started;

    // Build the per-layer activation matrices.
    const layerKeys = Object.keys(past)
        .filter((name) => name.endsWith('.key'))
        .sort((a, b) => Number(a.split('.')[1]) - Number(b.split('.')[1]));

    const layers = [];
    const layerRows = [];
    for (const name of layerKeys) {
        const index = Number(name.split('.')[1]);
        const keyTensor = past[name];
        const valueTensor = past['past_key_values.' + index + '.value'];
        const rows = tensorToRows(source === 'value' ? valueTensor : keyTensor);
        layerRows.push(rows);
        layers.push(analyzeLayer(rows, index));
    }

    // Spectral surface: lambda_max per (layer, context length).
    //
    // The spectrum is evaluated on the *cumulative* window [0, t), so
    // every point of the surface answers the question the repository
    // is about: how the spectral radius of a layer evolves while the
    // autoregressive context grows.
    const tokenCount = layerRows.length ? layerRows[0].length : 0;
    const nSegments = Math.max(2, Math.min(segments, Math.max(tokenCount - 1, 2)));
    const boundaries = [];
    for (let s = 1; s <= nSegments; s++) {
        const t = Math.round((s * tokenCount) / (nSegments + 1));
        boundaries.push(Math.min(tokenCount, Math.max(2, t)));
    }
    const surface = [];
    for (let l = 0; l < layerRows.length; l++) {
        const row = [];
        for (const t of boundaries) {
            const chunk = layerRows[l].slice(0, t);
            if (chunk.length < 2) {
                row.push(null);
                continue;
            }
            row.push(analyzeLayer(chunk, l).lambdaMax);
        }
        surface.push(row);
    }

    // 3D manifold of the activation matrix (top-3 principal components).
    const manifold = layerRows.length
        ? principalComponents(layerRows[layerRows.length - 1], 3)
        : { values: [], vectors: [] };

    // Project every token onto the three principal directions so the
    // manifold view can be drawn.
    const manifoldRows = manifold.vectors.length === 3
        ? layerRows[layerRows.length - 1].map((row) => [
            dot(row, manifold.vectors[0]),
            dot(row, manifold.vectors[1]),
            dot(row, manifold.vectors[2]),
        ])
        : [];

    const generatedText = tokenizer.decode(textTokens);
    const bbpLayer = layers.find((spec) => spec.signalDetected)?.layer ?? null;

    return {
        modelId: bundle.modelId,
        dtype: bundle.dtype,
        device: bundle.device,
        source,
        prompt,
        promptTokens: promptIds.length,
        generatedTokens: generated.length,
        generatedText,
        fullText: tokenizer.decode([...promptIds, ...textTokens]),
        elapsedMs: elapsed,
        tokenCount,
        layers,
        surface,
        boundaries,
        segmentSize: boundaries.length,
        manifold,
        manifoldRows,
        bbpLayer,
        meta: {
            temperature,
            topP,
            topK,
            seed,
            segments: nSegments,
            analysedAt: new Date().toISOString(),
        },
    };
}

/**
 * The measurement engine: loads models and turns prompts into spectra.
 *
 * The model lives inside a Web Worker.  Downloading 120 MB of weights and
 * running the decoding loop on the main thread would freeze the page for
 * half a minute; in a worker the interface keeps painting, the progress
 * line keeps updating and the three-dimensional views keep animating
 * while the measurement is running.
 *
 * If a module worker cannot be started, the engine falls back to the
 * main thread and behaves identically, only without the live progress.
 */
export class LabEngine {
    constructor() {
        /** @type {Worker|null} Worker that owns the model. */
        this.worker = null;
        /** @type {Map<number, object>} Pending requests, keyed by id. */
        this.pending = new Map();
        /** @type {number} Monotonic request counter. */
        this.nextId = 0;
        /** @type {Map<string, object>} Loaded models of the fallback path. */
        this.models = new Map();
        /** @type {object|null} transformers.js namespace of the fallback path. */
        this.transformers = null;
        /** @type {boolean} Set once the worker could not be used. */
        this.inline = false;
    }

    /**
     * Start the worker that hosts the model.
     *
     * @returns {Worker} The worker.
     */
    spawn() {
        if (this.worker) return this.worker;
        const worker = new Worker(new URL('./worker.mjs', import.meta.url), { type: 'module' });
        worker.onmessage = (event) => this.handle(event.data);
        worker.onerror = (event) => {
            this.failAll(event.message ?? 'worker error');
        };
        this.worker = worker;
        return worker;
    }

    /**
     * Handle one message of the worker.
     *
     * @param {object} message Message payload.
     * @returns {void}
     */
    handle(message) {
        const entry = this.pending.get(message.id);
        if (!entry) return;
        if (message.type === 'progress') {
            if (entry.onProgress) entry.onProgress(message.ratio, message.info);
            return;
        }
        this.pending.delete(message.id);
        if (message.type === 'error') entry.reject(new Error(message.message));
        else entry.resolve(message.payload);
    }

    /**
     * Reject every pending request.
     *
     * @param {string} reason Error message.
     * @returns {void}
     */
    failAll(reason) {
        for (const entry of this.pending.values()) entry.reject(new Error(reason));
        this.pending.clear();
    }

    /**
     * Send one request to the worker.
     *
     * @param {string} type Request type.
     * @param {object} payload Request payload.
     * @param {function(number, object): void} [onProgress] Progress callback.
     * @returns {Promise<object>} The payload of the answer.
     */
    request(type, payload, onProgress) {
        const id = ++this.nextId;
        const promise = new Promise((resolve, reject) => {
            this.pending.set(id, { resolve, reject, onProgress });
        });
        this.spawn().postMessage({ id, type, ...payload });
        return promise;
    }

    /**
     * Load a model (and its tokenizer) into the browser.
     *
     * @param {{modelId: string, dtype?: string, device?: string}} options Load options.
     * @param {function(number, object): void} [onProgress] Progress callback.
     * @returns {Promise<object>} A handle for the loaded model.
     */
    async load({ modelId, dtype = 'q4f16', device = 'wasm', host = null }, onProgress) {
        setRemoteHost(host);
        const key = `${modelId}|${dtype}|${device}|${host || ''}`;
        const handle = { modelId, dtype, device, host, key };
        if (this.inline) {
            if (!this.transformers) this.transformers = await loadTransformers(onProgress);
            applyRemoteHost(this.transformers);
            if (!this.models.has(key)) {
                this.models.set(key, await loadInline({ modelId, dtype, device }, this.transformers, onProgress));
            }
            return handle;
        }
        try {
            await this.request('load', { modelId, dtype, device, key, host }, onProgress);
            return handle;
        } catch (error) {
            // The worker cannot be used: fall back to the main thread.
            console.warn('Laboratory worker unavailable, running in the main thread.', error);
            this.inline = true;
            if (this.worker) this.worker.terminate();
            this.worker = null;
            this.failAll('worker failed');
            if (!this.transformers) this.transformers = await loadTransformers(onProgress);
            applyRemoteHost(this.transformers);
            if (!this.models.has(key)) {
                this.models.set(key, await loadInline({ modelId, dtype, device }, this.transformers, onProgress));
            }
            return handle;
        }
    }

    /**
     * Run a prompt through the model and measure the per-layer spectra.
     *
     * @param {object} bundle Handle returned by {@link LabEngine#load}.
     * @param {object} options Measurement options.
     * @returns {Promise<object>} The measurement result.
     */
    async measure(bundle, options) {
        if (this.inline) {
            return runMeasurement(this.transformers, this.models.get(bundle.key), options);
        }
        const payload = { ...options };
        delete payload.signal;
        return this.request('measure', { key: bundle.key, options: payload });
    }

    /**
     * Stop the running measurement.
     *
     * @returns {void}
     */
    abort() {
        if (this.worker && !this.inline) this.worker.postMessage({ type: 'abort' });
    }

    /**
     * Release the worker.
     *
     * @returns {void}
     */
    dispose() {
        if (this.worker) this.worker.terminate();
        this.worker = null;
        this.failAll('engine disposed');
    }
}


/**
 * Marchenko-Pastur reference curve for plotting.
 *
 * @param {number} q Aspect ratio.
 * @param {number} sigma2 Variance.
 * @param {number} points Number of points.
 * @returns {{lambda: number[], density: number[], lower: number, upper: number}} Curve.
 */
export function mpCurve(q, sigma2, points = 240) {
    const [lower, upper] = mpBounds(q, sigma2);
    const lambda = [];
    const density = [];
    for (let i = 0; i < points; i++) {
        const x = lower + ((i + 0.5) / points) * (upper - lower);
        lambda.push(x);
        density.push(mpDensity(x, q, sigma2));
    }
    return { lambda, density, lower, upper };
}
