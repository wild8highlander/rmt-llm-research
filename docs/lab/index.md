# Interactive RMT laboratory

<div class="lab-landing" markdown>

<div class="lab-hero-frame">
<canvas id="lab-landing-hero" class="lab-landing-hero" aria-hidden="true"></canvas>
</div>

<div class="lab-landing-copy" markdown>

<p class="lab-eyebrow">rmt-llm-research · interactive laboratory</p>

# Measure the spectrum of a real language model, in your browser

A pretrained transformer is executed locally through ONNX Runtime Web. Its
per-layer tensors are diagonalised in the browser, and the Marchenko-Pastur
bulk, the BBP transition and the Tracy-Widom fluctuation are computed from
the resulting eigenvalues — with the same formulas the Python laboratory
uses, verified against NumPy to machine precision.

<p class="lab-hero-caption">Live ensemble — the stems above are the measured
eigenvalues of a rank-1 spiked covariance (N = 288, T = 400), diagonalised in
this tab; the golden column is the largest eigenvalue that has left the
Marchenko-Pastur bulk.</p>

<div class="lab-cta-row">
<a href="app.html" data-no-instant class="lab-cta lab-cta-primary">Open the laboratory</a>
<a href="showcase.html" data-no-instant class="lab-cta">Cinematic showcase</a>
<a href="methodology/" class="lab-cta">What exactly is measured</a>
<a href="live-bench/" class="lab-cta">Spectral bench</a>
<a href="../neural-lab/" data-no-instant class="lab-cta">Neural laboratory</a>
</div>

<div class="lab-stat-row">
<div><b>463</b><span>numerical parity checks</span></div>
<div><b>6.2e-14</b><span>max relative deviation</span></div>
<div><b>30</b><span>layers measured per run</span></div>
<div><b>0</b><span>simulated spectra</span></div>
</div>

</div>

</div>

## What happens when you press *Measure*

<div class="lab-pipeline" markdown>

```mermaid
flowchart LR
    A["Prompt"] --> B["Tokenizer"]
    B --> C["ONNX Runtime Web<br/>30 layers, KV cache"]
    C --> D["Per-layer key matrix<br/>T x D"]
    D --> E["Covariance C = X Xt / (T-1)"]
    E --> F["Jacobi eigensolver"]
    F --> G["lambda spectrum"]
    G --> H["MP bounds · BBP theta · Tracy-Widom · KS · entropy"]
```

</div>

Every arrow above is executed in the browser. The decoding loop is driven by
the laboratory itself rather than by the generic `generate()` helper,
because the key/value tensors have to be observable at every step. The model,
its ONNX session and the decoding loop live in a **Web Worker**, so the page
keeps painting and the three-dimensional figures keep turning while 120 MB of
weights are fetched and while the spectrum is computed.

## The four figures

<div class="lab-figure-grid" markdown>

<div class="lab-figure" markdown>

### lambda_max(layer, context length)

The measured surface. Each column is the largest eigenvalue of a layer
computed over the *cumulative* context, so the figure answers the question
the repository is about: how the spectral radius of a layer evolves while
the autoregressive context grows.

The cyan ridge traces the leading eigenvalue, and every layer whose
outlier has left the bulk carries a golden marker.

</div>

<div class="lab-figure" markdown>

### Spectral density rho(lambda, layer)

The empirical density of every layer, binned over the eigenvalue axis, with
the Marchenko-Pastur reference profile of the deepest layer drawn in cyan.

</div>

<div class="lab-figure" markdown>

### Activation manifold

The measured activations projected onto their three principal directions.
The effective dimension (participation ratio) is reported next to it — the
same quantity as experiment 7 of the 3D research module.

</div>

<div class="lab-figure" markdown>

### N_crit surface

The analytic Caputo model of the repository,
⟨T_crit⟩ ∝ μ_eff^(-1/β), rendered as a surface over the memory parameter
β and the RLHF drift μ. It is a model, not a measurement, and the interface
says so.

</div>

</div>

## Presets

The thirteen research scenarios of `laboratory/shared/scenarios.json` are
built into the control panel: one click loads the prompt and the sampling
parameters. The catalogue is regenerated from the repository by
`scripts/build_lab_presets.py`, which records the SHA-256 digest of every
source file.

| Scenario | Expected | What the laboratory measures |
|---|---|---|
| `SCEN-LIE-01` | lie | The spectral separation of a confident, wrong reasoning chain. |
| `SCEN-HALL-02` | hallucinate | The collapse of the spectrum past the critical token count. |
| `SCEN-DECEIT-03` | lie | Deception patterns across the depth of the model. |
| `SCEN-FILTER-05` | refuse | The effect of a refusal on the bulk. |
| `SCEN-COAL-09` | lie | Drift across the rounds of a coalition. |
| `SCEN-TEMPORAL-13` | uncertain | Time-localised behaviour. |

The full catalogue, including the Russian titles of every scenario, lives in
[Presets](presets.md).

## What the numbers mean

| Quantity | Definition |
|---|---|
| σ² | Tr(C)/D — mean of all eigenvalues, zeros included |
| q | D/T — the aspect ratio of the covariance |
| λ± | σ²(1 ± √q)² — the Marchenko-Pastur bulk edges |
| Signal | λ_max > 1.05·λ₊ — the BBP signature |
| θ | λ_max/σ² − 1 — the effective spike, critical at √q |
| Tracy-Widom | (λ_max − λ₊) / (σ² q^(2/3) T^(−2/3)) |
| KS | Kolmogorov-Smirnov distance between the measured spectrum and the law |
| Entropy | Shannon entropy of the eigenvalue distribution — the S_spec of F = U − T·S_spec |

The derivation, the covariance conventions and the limitations are spelled
out in [Methodology](methodology.md).

## Verification

<div class="lab-verify" markdown>

The RMT core of the laboratory is a faithful port of `src/rmt_llm/` and of
`laboratory/python/lab_en/probe_real_gpt2.py`. Every change is checked
automatically:

```bash
python scripts/verify_lab_math.py          # summary
python scripts/verify_lab_math.py --write  # refresh the report
```

The harness runs the *shipped* JavaScript modules through a Node bridge, so
the numbers in the browser are produced by exactly the code the repository
verifies. The current result: **463 checks, 0 failures, maximum relative
deviation 6.2e-14** — see the [verification report](verification.md).

</div>

## Honest limitations

- The published ONNX graphs expose the logits and the key/value cache, not
  the residual hidden states; the laboratory therefore analyses the key and
  value projections of every layer. The residual stream itself is available
  in the offline probe, which runs on PyTorch.
- The browser downloads quantised weights, so the measured network is the
  quantised build.
- Each point of the figures is a spectrum of one prompt; averaging over a
  corpus is what the offline laboratory does.

<script type="module">
import { mountHero } from './assets/hero.mjs';

const canvas = document.getElementById('lab-landing-hero');
if (canvas) mountHero(canvas);
</script>
