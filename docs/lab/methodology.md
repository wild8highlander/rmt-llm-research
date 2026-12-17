# Methodology

This page states exactly what the interactive laboratory computes. Nothing on the
laboratory page is a simulation, a mock-up or a pre-baked animation: every number is
derived from tensors produced by a pretrained language model that runs in your browser.

## 1. Execution environment

| Component | Choice |
|---|---|
| Model runtime | [transformers.js](https://github.com/huggingface/transformers.js) 4.3.2 (ONNX Runtime Web) |
| Weights | HuggingFace Hub CDN, `q4f16` / `fp16` / `q4` quantised ONNX builds |
| Execution provider | WebGPU if the browser exposes it, otherwise WASM (SIMD) |
| Process | the model, the ONNX session and the decoding loop run in a **Web Worker**; the page keeps painting and the progress line keeps moving |
| Arithmetic | JavaScript `Float64Array` for the spectral analysis, `Float32` for inference |
| Privacy | The prompt is tokenised and executed locally; nothing is uploaded |

The decoding loop is driven by the laboratory itself rather than by the generic
`generate()` helper, because the per-layer key/value tensors have to be observable at
every step. The loop maintains the KV cache explicitly, feeds it back as
`past_key_values.N.key` / `.value`, and therefore measures exactly the tensors the
network produced.

## 2. What is measured

The public ONNX graphs published on the HuggingFace Hub expose the logits and the
key/value cache of every layer — the residual hidden states are not part of the exported
graph. The laboratory therefore analyses the **key projections** (or the value
projections) of every layer:

\[
    K^{(\ell)} \in \mathbb{R}^{T \times D}, \qquad
    D = n_{\text{kv-heads}} \cdot d_{\text{head}}
\]

with `T` the number of tokens in prompt plus generation and `\ell` the layer index.
These are genuine activations of the network: every column is the vector that the layer
actually used for attention. The analysis of `K^{(\ell)}` is the same kind of object as
the analysis of the hidden states performed offline by
`laboratory/python/lab_en/probe_real_gpt2.py`; the difference is a fixed linear map
(the key projection) applied to the residual stream.

If you need the residual stream itself, run the offline probe, which uses PyTorch and
therefore has access to `output_hidden_states`:

```bash
pip install torch transformers
python -c "from probe_real_gpt2 import GPT2Probe; GPT2Probe().report(GPT2Probe().analyze_prompts(['The capital of France is']))"
```

## 3. From activations to a spectrum

For a layer with \(T\) tokens and \(D\) features the laboratory forms the feature
covariance

\[
    C^{(\ell)} = \frac{1}{T-1} \sum_{t=1}^{T}
        (x_t - \bar{x})(x_t - \bar{x})^{\mathsf T} \in \mathbb{R}^{D \times D},
\]

centred per feature, with Bessel correction — exactly the convention of
`numpy.cov(hidden, rowvar=False)`. The eigenvalues are obtained with the cyclic Jacobi
method (`docs/lab/assets/linalg.mjs`). When there are fewer tokens than features the
laboratory diagonalises the \(T \times T\) Gram matrix instead and appends the \(D - T\)
exact zeros; the non-zero spectrum is identical, and the identity is asserted by the
verification harness.

The diagnostics then follow the Python probe:

| Quantity | Definition |
|---|---|
| \(\sigma^2\) | \(\mathrm{Tr}(C)/D\) — mean of *all* eigenvalues, including zeros |
| \(q\) | \(D/T\) — aspect ratio (features per token) |
| Bulk edges | \(\lambda_\pm = \sigma^2 (1 \pm \sqrt{q})^2\) |
| Signal detection | \(\lambda_{\max} > 1.05\,\lambda_+\) |
| Effective spike | \(\theta = \lambda_{\max}/\sigma^2 - 1\), critical at \(\sqrt{q}\) |
| Tracy-Widom scale | \(\sigma^2 q^{2/3} T^{-2/3}\), fluctuation \((\lambda_{\max}-\lambda_+)/\text{scale}\) |
| KS distance | \(\max_\lambda \lvert F_{\text{measured}}(\lambda) - F_{\text{MP}}(\lambda)\rvert\) |
| Spectral entropy | Shannon entropy of the normalised eigenvalue distribution (the \(S_{\text{spec}}\) of \(F = U - T S_{\text{spec}}\)) |
| Participation ratio | \((\sum\lambda)^2 / \sum\lambda^2\) — effective dimension |

## 4. Two covariance conventions in the repository

The Python laboratory contains two conventions, and the interactive laboratory states
which one it uses:

- `probe_real_gpt2.py` and `tiny_gpt.py` call `numpy.cov(hidden.T)`, which produces the
  \(T \times T\) token-token covariance. Its **non-zero** spectrum is identical to the
  feature covariance, but the \(\sigma^2\) estimator then averages over \(T\) values
  instead of \(D\).
- `research_3d.py` and the formal proof (chapter 2, *the layer operator*) use the
  \(D \times D\) feature covariance, with the mean eigenvalue pinned by the RMSNorm trace
  conservation lemma, \(\mathrm{Tr}\, C = D\).

The interactive laboratory follows the second convention — the one the theory is written
against — and the verification harness asserts that the two spectra coincide.

## 5. Verification

The RMT core is verified against NumPy and LAPACK on every change:

```bash
python scripts/verify_lab_math.py          # summary
python scripts/verify_lab_math.py --write  # refresh the report page
```

The harness runs the *shipped* JavaScript modules through a Node bridge
(`scripts/lab_math_driver.mjs`), so the numbers on this page are produced by exactly the
code the browser executes. The current result — 463 checks, 0 failures, maximum relative
deviation \(6.2\times10^{-14}\) over the parity checks — is on the
[verification page](verification.md).

## 6. The spiked ensemble of the hero and of the showcase

The landing hero and the cinematic showcase do not run a language model: they show the
BBP transition itself, on a random matrix that is sampled and diagonalised in the
browser. Two samplers exist, and they are not the same object:

| Function | Model | Role |
|---|---|---|
| `bbpSample` | `src/rmt_llm/bbp_transition.py::bbp_sample` — the spike perturbs **one observation** of the Wishart matrix | faithful port of the repository, checked eigenvalue by eigenvalue against NumPy |
| `populationSpikeSample` | population covariance \(\Sigma = \sigma^2 I + \theta^2 v v^{\mathsf T}\), \(\|v\| = 1\) | the rank-1 spiked population model, in which the BBP transition is defined; this is what the hero and the showcase draw |

Both are verified by the harness. The spectra are compared eigenvalue by eigenvalue
against NumPy for the *same* Gaussian matrix, and two further statistical checks assert
the physics itself: a supercritical spike leaves the bulk
(\(\lambda_{\max} > 1.05\,\lambda_+\)) and a subcritical one stays pinned to the
bulk edge. Those two checks are reported separately, because their tolerance is the
finite-size fluctuation of the ensemble and not machine precision.

The repository's own `bbp_lambda_max(theta, q, sigma2) = sigma^2 (1 + theta^2/q)` is the
convention used throughout its analysis of model activations; it is ported verbatim and
applied as-is to the measured spectra. The ensemble of the hero and of the showcase
follows the population model instead, in which the population eigenvalue is
\(\sigma^2 + \theta^2\) and the outlier leaves the bulk once
\(\theta^2 > \sigma^2\sqrt{q}\). The two conventions are not interchangeable, so the
pages that draw an ensemble never overlay the repository's analytic curve on it: the
golden column is always a measured eigenvalue.

Because the ensemble is finite, the measured outlier fluctuates around its asymptotic
position; the golden column therefore moves slightly from sample to sample. That
movement is the measurement itself, not an animation curve.

## 7. Limitations

- **Quantised weights.** The browser downloads quantised ONNX builds; the residual stream
  is therefore slightly different from the fp32 model. The measurement remains a
  measurement of a real network, but it is a measurement of *this* build.
- **One sequence.** Each point of the surfaces is a spectrum of one prompt. Averaging over
  a corpus is what the offline laboratory does.
- **Projections, not the residual stream.** See section 2 — the exported graphs do not
  contain the hidden states.
- **Cost.** The Jacobi diagonalisation is \(O(n^3)\). With the Gram reduction the cost is
  driven by the number of tokens; the analysis window is kept short by default.
