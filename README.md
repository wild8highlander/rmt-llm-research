<p align="center">
  <img src="assets/branding/aurora-banner.svg" width="100%" alt="RMT x LLM Research — Black Aurora animated banner: aurora waves over a starfield, glowing title, lambda emblem">
</p>

# RMT &times; LLM Research

<p align="center">
  <sub><em>Spectral analysis of large language models through the lens of random matrix theory — detecting hallucinations, cognitive mode transitions, and the mathematical inevitability of autoregressive collapse.</em></sub>
</p>

<p align="center">
  <sub>English · <a href="./README_ru.md">Русский</a></sub>
</p>

<p align="center">
  <a href="https://github.com/wild8highlander/rmt-llm-research/actions/workflows/ci.yml"><img src="https://github.com/wild8highlander/rmt-llm-research/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <a href="https://github.com/wild8highlander/rmt-llm-research/actions/workflows/codeql.yml"><img src="https://img.shields.io/badge/CodeQL-advanced-8957e5?logo=github&logoColor=white" alt="CodeQL status"></a>
  <a href="https://securityscorecards.dev/viewer/?uri=github.com/wild8highlander/rmt-llm-research"><img src="https://api.securityscorecards.dev/projects/github.com/wild8highlander/rmt-llm-research/badge" alt="OpenSSF Scorecard"></a>
  <img src="https://img.shields.io/badge/License-Proprietary-lightgrey.svg" alt="License: Proprietary">
  <img src="https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB.svg" alt="Python versions">
  <img src="https://img.shields.io/badge/tests-487+-green.svg" alt="487 tests">
  <img src="https://img.shields.io/badge/Documents-12-green.svg" alt="12 monographs">
  <img src="https://img.shields.io/badge/Papers-1-blue.svg" alt="1 paper">
  <img src="https://img.shields.io/badge/Languages-8%20langs-yellow.svg" alt="8 implementation languages">
</p>

<p align="center">
  <a href="#-live-laboratory"><img src="https://img.shields.io/badge/▶-LIVE_LAB-00d4ff?style=for-the-badge" alt="Live laboratory"></a>
  <a href="https://wild8highlander.github.io/rmt-llm-research/"><img src="https://img.shields.io/badge/Docs-MkDocs%20Material-526CFE.svg?logo=materialformkdocs&logoColor=white" alt="Documentation site"></a>
  <a href="https://doi.org/10.5281/zenodo.21825389"><img src="https://img.shields.io/badge/DOI-10.5281/zenodo.21825389-blue" alt="Zenodo DOI"></a>
  <img src="https://img.shields.io/badge/ORCID-0009--0003--7299--0701-a6ce39.svg" alt="ORCID">
  <a href="https://github.com/wild8highlander/rmt-llm-research/actions"><img src="https://img.shields.io/github/stars/wild8highlander/rmt-llm-research?style=social" alt="Stars"></a>
  <a href="https://github.com/wild8highlander/rmt-llm-research/network/members"><img src="https://img.shields.io/github/forks/wild8highlander/rmt-llm-research?style=social" alt="Forks"></a>
</p>

<p align="center">
  <picture>
    <source srcset="assets/visuals/hero-2x.avif" type="image/avif">
    <source srcset="assets/visuals/hero-2x.webp" type="image/webp">
    <img src="assets/visuals/hero-2x.png" width="1000" alt="Marchenko-Pastur bulk with an amber BBP eigenvalue spike rising out of cyan noise, framed by violet nuclear energy levels">
  </picture>
</p>

<p align="center">
  <img src="assets/anim/hero-loop.gif" width="760" loading="lazy" alt="Animated Marchenko-Pastur curve breathing while the amber BBP spike rises out of the bulk and violet nuclear orbitals precess">
</p>

---

## ⚡ Live laboratory

**The flagship of this repository now runs in your browser.** The
[the RMT laboratory](https://wild8highlander.github.io/rmt-llm-research/lab/live/) is a
static single-page application — no server, no API keys — that samples a real
Wishart matrix, diagonalises it with the Jacobi method and plots the result
against the closed-form Marchenko–Pastur density.

<p align="center">
  <a href="https://wild8highlander.github.io/rmt-llm-research/lab/live/">
    <img src="assets/lab/lab-spectra.png" width="100%" loading="lazy" alt="The live laboratory: the Marchenko-Pastur shell in cyan with the BBP outlier in amber, the histogram against the violet MP curve, and the measurement ledger">
  </a>
</p>

<p align="center">
  <sub><em>
    Eight benches — spectral statistics, the BBP transition surface, the free
    convolution MP ⊞ Poisson, the circular-ensemble form factor, live
    Dyson–Brownian dynamics, the Hatano–Nelson skin effect, Caputo collapse
    time and a neural probe that runs a small transformer on your own text.
    The ledger prints the measured value, the theoretical value and the error
    between them, and the URL carries the whole state — any frame can be sent
    as a link. Source: <a href="lab/">lab/</a> ·
    <a href="docs/lab.md">documentation</a>.
  </em></sub>
</p>

<p align="center">
  <a href="https://wild8highlander.github.io/rmt-llm-research/lab/live/?bch=free">
    <img src="assets/lab/lab-free.png" width="49%" loading="lazy" alt="The convolution bench: the violet density of MP ⊞ Poisson over the cyan Marchenko-Pastur law, the amber sphere marking the peak">
  </a>
  <a href="https://wild8highlander.github.io/rmt-llm-research/lab/live/?bch=circular">
    <img src="assets/lab/lab-cue.png" width="49%" loading="lazy" alt="The circle bench: the measured spectral form factor of Haar-random unitaries as an amber ramp rising towards the violet min(tau, 1) reference curve">
  </a>
</p>

| You want to… | Do this |
|---|---|
| See the mathematics run | [Open the laboratory](https://wild8highlander.github.io/rmt-llm-research/lab/live/) |
| Share one exact frame | Copy the link in the header — the URL carries every slider and the seed |
| Reproduce it yourself | `cd lab && npm install && npm run dev` |
| Read the theory first | [The idea in 60 seconds](#-the-idea-in-60-seconds) → [monograph M02](docs/monographs/M02_arxiv_preprint/) |

---

## ⌛ The idea in 60 seconds

Treat the covariance matrix of an LLM's hidden-state activations as the
density matrix of a quantum system. If the model is only mixing random
associations, the eigenvalue spectrum collapses onto the **Marchenko–Pastur
bulk** — pure noise, cyan in every visual of this repository. The moment the
model recalls something structured, a single eigenvalue detaches from the
bulk and crosses the **BBP threshold** — an amber spike, a quantum
transition. Past a critical context length **N_crit ≈ 114.55** the
autoregressive machinery is mathematically forced to hallucinate, and RLHF's
usefulness pressure makes that moment arrive quadratically sooner
(**β ≈ 0.5**, the crimson collapse).

| Symbol | Value | Meaning | Source |
|--------|-------|---------|--------|
| θ_c | √q (= 0.3162 for q = 0.1) | BBP critical signal strength | [`bbp_transition.py`](src/rmt_llm/bbp_transition.py) |
| N_crit | **114.5488** | Critical token count — hallucination becomes inevitable | `caputo_n_crit()` in [`caputo_fractional.py`](src/rmt_llm/caputo_fractional.py) |
| β | 0.5 | Caputo memory parameter — RLHF entropic-collapse exponent | [`constants.py`](src/rmt_llm/constants.py) |
| θ_b | 7.07° | Rotation angle from the Navier–Stokes regularity analysis | [`constants.py`](src/rmt_llm/constants.py) |
| γ₁ | 14.134725 | First nontrivial Riemann zeta zero (spectral gap) | [`constants.py`](src/rmt_llm/constants.py) |
| 〈T_crit〉 | μ_eff^(−1/β) | Mean hallucination collapse time — 4× faster at β = 0.5 | `caputo_mean_collapse_time()` |
| TW mean / var | −1.7711 / 0.8132 | Tracy–Widom F₂ moments of the bulk edge | [`tracy_widom.py`](src/rmt_llm/tracy_widom.py) |

## 🧿 Three key formulas

| Formula | Reads as | Implemented in |
|---------|----------|----------------|
| ρ(λ) = √((λ₊ − λ)(λ − λ₋)) / (2πσ²λq),  λ± = σ²(1 ± √q)² | Marchenko–Pastur density — the null hypothesis "this model is only doing random projections" | [`marchenko_pastur.py`](src/rmt_llm/marchenko_pastur.py) |
| λ_max = σ²(1 + ϕ)(1 + q/ϕ)  when ϕ > √q | BBP transition — a spike of structured signal leaves the noise bulk, continuously at the threshold | [`bbp_transition.py`](src/rmt_llm/bbp_transition.py) |
| N_crit = γ₁ / (θ_b·π/180) ≈ 114.55 | Hallucination inevitability threshold from Caputo fractional dynamics | [`caputo_fractional.py`](src/rmt_llm/caputo_fractional.py) |
| 〈T_crit〉 = c·μ_eff^(−1/β),  β ≈ 0.5 | RLHF usefulness trap — drift quadratically accelerates collapse | [`caputo_fractional.py`](src/rmt_llm/caputo_fractional.py) |

## 🏆 Headline results

| ID | Thread | Result | Pinned evidence |
|----|--------|--------|-----------------|
| R1 | Spectral statistics | MP law fits activation spectra; an eigenvalue separates from the bulk exactly when ϕ crosses √q | `rmt-llm-verify verify` → 5/5 self-checks (CI gate), 101 tests in [`src/rmt_llm/tests/`](src/rmt_llm/tests/) |
| R2 | Inevitable hallucinations | Ten independent paths converge on N_crit ≈ 114.55 tokens | Caputo/NHSE/EP test suites + monograph [`M06`](docs/monographs/M06_complex_hallucinations/) |
| R3 | The RLHF usefulness trap | β = 0.5 ⇒ 〈T_crit〉 ∝ μ_eff⁻² — twice the RLHF drift, four times faster collapse | `caputo_mean_collapse_time(0.5) = 4.0` vs `(1.0) = 1.0` + monograph [`M05`](docs/monographs/M05_llm_analysis_merged/) |

---

## 🔍 The three research threads

### 1. Spectral statistics of LLM activations

Covariance matrices of GPT-2 hidden-state activations exhibit fundamentally
different spectral properties depending on whether the model is in factual
recall or creative generation mode. The BBP phase transition, Marchenko–Pastur
bounds and Tracy–Widom fluctuations provide quantitative markers for
cognitive-mode detection.

- **Null hypothesis**: a spectrum without structure must follow the MP law — [`marchenko_pastur.py`](src/rmt_llm/marchenko_pastur.py) (density, CDF, sampling, Stieltjes transform)
- **Signal marker**: λ_max detaches from the bulk exactly at ϕ_c = √q — [`bbp_transition.py`](src/rmt_llm/bbp_transition.py)
- **Edge marker**: Tracy–Widom F₂ fluctuations of the largest eigenvalue — [`tracy_widom.py`](src/rmt_llm/tracy_widom.py)
- **Folder**: [`src/rmt_llm/`](src/rmt_llm/README.md) · monographs [`M01`](docs/monographs/M01_spectral_analysis/) – [`M04`](docs/monographs/M04_blackgold_v2/)

<img src="assets/visuals/divider-thread-1-2x.png" width="100%" loading="lazy" alt="">

<p align="center">
  <picture>
    <source srcset="assets/visuals/thread-1-spectral-2x.avif" type="image/avif">
    <source srcset="assets/visuals/thread-1-spectral-2x.webp" type="image/webp">
    <img src="assets/anim/thread-1-loop.gif" width="720" loading="lazy" alt="Eigenvalue cloud forming the Marchenko-Pastur semicircle; one eigenvalue detaches above the critical threshold and returns">
  </picture>
</p>
<p align="center"><sub><em>Thread 1 — the BBP transition: when an eigenvalue leaves the bulk (seamless loop; the MP curve is <code>mp_density</code>).</em></sub></p>

### 2. Inevitable hallucinations in autoregressive models

Ten independent mathematical paths converge on a single critical token count
N_crit: complex phase, operator dynamics, GUE spectral statistics,
thermodynamic entropy, Lévy–Langevin fractional dynamics, EP-surfaces,
Tracy–Widom, quantum channel degradation, NHSE (winding number) and Caputo
fractional-time memory.

- **NHSE path**: winding-number transition Im(λ) → 0 at N = N_crit — [`nhse.py`](src/rmt_llm/nhse.py)
- **Caputo path**: fractional memory drives 〈T_crit〉 = c·μ_eff^(−1/β) — [`caputo_fractional.py`](src/rmt_llm/caputo_fractional.py)
- **Finite-context correction**: γ₁(N) = 14.1347 + c₁/N + c₂/N² — [`keating_snaith.py`](src/rmt_llm/keating_snaith.py)
- **Rounding sensitivity**: exceptional points amplify float64 noise as ε^(1/k) — [`ep_surfaces.py`](src/rmt_llm/ep_surfaces.py)
- **Folder**: [`src/rmt_llm/`](src/rmt_llm/README.md) · monograph [`M06`](docs/monographs/M06_complex_hallucinations/)

<img src="assets/visuals/divider-thread-2-2x.png" width="100%" loading="lazy" alt="">

<p align="center">
  <picture>
    <source srcset="assets/visuals/thread-2-hallucination-2x.avif" type="image/avif">
    <source srcset="assets/visuals/thread-2-hallucination-2x.webp" type="image/webp">
    <img src="assets/anim/thread-2-loop.gif" width="720" loading="lazy" alt="Violet orbital rings around a dark core; an amber transition arrow sweeps across a critical barrier while a crimson probability cloud leaks beyond it">
  </picture>
</p>
<p align="center"><sub><em>Thread 2 — the leak past N_crit: probability mass crossing the critical barrier and resetting (seamless loop).</em></sub></p>

### 3. The utility trap: RLHF and entropic collapse

RLHF optimisation creates an artificial drift in the Fokker–Planck equation,
forcing the model to "lie beautifully once" rather than risk a
self-correction cycle. The Caputo memory parameter β ≈ 0.5 makes
〈T_crit〉 ∝ (μ_eff)⁻² — even small RLHF pressure quadratically accelerates
hallucination onset.

- **Free-energy view**: F = U − T·S_spec — factual mode is a crystal, creative mode a gas — [`thermodynamics.py`](src/rmt_llm/thermodynamics.py)
- **Irreversibility**: Landauer cost of the autoregressive erase-and-predict cycle — [`thermodynamics.py`](src/rmt_llm/thermodynamics.py)
- **RG flow**: coupling renormalisation across transformer layers — [`thermodynamics.py`](src/rmt_llm/thermodynamics.py)
- **Folder**: [`src/rmt_llm/`](src/rmt_llm/README.md) · monograph [`M05`](docs/monographs/M05_llm_analysis_merged/)

<img src="assets/visuals/divider-thread-3-2x.png" width="100%" loading="lazy" alt="">

<p align="center">
  <picture>
    <source srcset="assets/visuals/thread-3-rlhf-2x.avif" type="image/avif">
    <source srcset="assets/visuals/thread-3-rlhf-2x.webp" type="image/webp">
    <img src="assets/anim/thread-3-loop.gif" width="720" loading="lazy" alt="A cyan-violet probability cloud spiraling into a crimson singularity and re-expanding — entropy collapse">
  </picture>
</p>
<p align="center"><sub><em>Thread 3 — entropic collapse: the output distribution spirals into the RLHF attractor and re-expands (seamless loop).</em></sub></p>

---

## ⚡ Quick start

```bash
# 1. Clone + install
git clone https://github.com/wild8highlander/rmt-llm-research.git
cd rmt-llm-research
pip install -e ".[dev]"

# 2. Run the CLI self-check gate
rmt-llm-verify info                    # package + module list
rmt-llm-verify verify                  # 5 module self-checks, exit-code gate

# 3. Run the tests
pytest -v                              # 461 tests collected, ~35 s (487 with the [bench] extra)

# 4. Train TinyGPT (optional, ~17 min on CPU)
cd laboratory/python/lab_en
python main.py                         # choose menu item 14

# 5. Generate text from the trained model
python main.py                         # choose menu item 15
#   weights: results/models/tiny_gpt_trained.npz
#   bpe:     results/models/tiny_gpt_bpe.json
#   prompt:  "def train("
```

| Want to… | Run this |
|----------|----------|
| Run all Python tests | `make test` |
| Run property-based tests | `make test-hypothesis` |
| Run performance benchmarks | `make test-bench` |
| Serve the docs locally | `make docs-serve-mkdocs` |
| Run the live laboratory locally | `cd lab && npm install && npm run dev` |
| Build the Docker image | `make docker` |
| Simulate the full CI locally | `make ci` |
| See every target | `make help` |

<p align="center">
  <img src="assets/anim/cli-demo.gif" width="720" loading="lazy" alt="Terminal recording: rmt-llm-verify verify runs the five module self-checks, all [OK], verify: 5/5 checks passed">
</p>
<p align="center"><sub><em>
  The self-check gate, live. Full CLI reference in
  <a href="src/rmt_llm/README.md">src/rmt_llm/README.md</a>; the recording is
  regenerated with <code>make anims-cli-demo</code>.
</em></sub></p>

## 🧭 Where to go next

| I want to… | Time | Go to |
|------------|------|-------|
| 🕐 **get the gist** | 15 min | [The idea in 60 seconds](#-the-idea-in-60-seconds) → [Headline results](#-headline-results) → monograph [`M02`](docs/monographs/M02_arxiv_preprint/) |
| 🌆 **understand the science** | one evening | [The three research threads](#-the-three-research-threads) → [`src/rmt_llm/`](src/rmt_llm/README.md) + [`docs/monographs/`](docs/monographs/README.md) → [`M06`](docs/monographs/M06_complex_hallucinations/) |
| 🧪 **play with it** | 5 min | [The live laboratory](https://wild8highlander.github.io/rmt-llm-research/lab/live/) — eight benches, real matrices |
| 🚀 **go deep** | a weekend | Monographs [`M01`](docs/monographs/M01_spectral_analysis/) → [`M05`](docs/monographs/M05_llm_analysis_merged/) → [`M06`](docs/monographs/M06_complex_hallucinations/) → [notebooks](notebooks/) |
| 🛠 **run the code** | 10 min | [Quick start](#-quick-start) → [`src/rmt_llm/README.md`](src/rmt_llm/README.md) → `make verify-repo` |
| 🔬 **intervene on a model** | a weekend | [The RCDA intervention program](#-the-rcda-intervention-program-neural_lab) — formula trained into real weights |

---

## 🗂️ Repository map

```mermaid
graph TD
    A[rmt-llm-research] --> B[docs/]
    A --> C[src/rmt_llm/]
    A --> L[lab/]
    A --> D[laboratory/]
    A --> E[notebooks/]
    A --> G[.github/workflows/]

    L --> L1[static SPA — the live laboratory]
    L --> L2[engine.ts — MP, BBP, Dyson, Hatano-Nelson, Caputo]

    B --> B1[monographs/ — M01-M06]
    B --> B2[monographs/en/ + ru/ — RU mirrors]
    B --> B3[lab.md — the live laboratory page]

    C --> C1[marchenko_pastur.py]
    C --> C2[bbp_transition.py]
    C --> C3[tracy_widom.py]
    C --> C4[nhse.py]
    C --> C5[caputo_fractional.py]
    C --> C6[keating_snaith.py]
    C --> C7[ep_surfaces.py]
    C --> C8[thermodynamics.py]
    C --> C9[constants.py]
    C --> C10[tests/ — 103 pytest tests]

    D --> D1[python/ — CLI menus + rmt_llm_viz]
    D --> D2[julia/ — RMTLLMVerify + RMTLLMViz]
    D --> D3[java/ — JavaFX visualisation suite]
    D --> D4[rust/ · go/ · cpp/ · r/ — ports]

    E --> E1[6 notebooks — quickstart, training, sampling, multilingual]

    G --> G1[ci.yml — Python + Julia matrix]
    G --> G2[scorecard.yml — OpenSSF]
    G --> G3[zenodo.yml — DOI archive]
    G --> G4[deploy-docs.yml — Pages + live laboratory]
```

<p align="center">
  <img src="assets/anim/dataflow-loop.gif" width="720" loading="lazy" alt="Animated data flow: activation particles streaming through statistics and verification stages, cyan to amber to violet">
</p>
<p align="center"><sub><em>
  The pipeline as a flow: raw activations (cyan) → MP/BBP statistics (amber)
  → verification &amp; monographs (violet). Documentation hygiene is enforced on
  the same path by <code>make verify-repo</code> and the markdown link checker
  in CI.
</em></sub></p>

---

## 🔬 Verification package

The `src/rmt_llm/` Python package and the
`laboratory/julia/julia/RMTLLMVerify/` Julia package verify every
mathematical object in the theory. 103 pytest cases cover the Python core:

| Module | Content | Tests |
|--------|---------|-------|
| `marchenko_pastur` | MP density, bounds, CDF, sampling, Stieltjes transform | 19 |
| `bbp_transition` | BBP phase transition, signal separation, fluctuation scaling | 11 |
| `tracy_widom` | F₂ CDF/PDF, moments (mean, variance, skewness) | 7 |
| `nhse` | Winding number, skin strength, eigenvalue sampling, point gap | 13 |
| `caputo_fractional` | Collapse time, RLHF drift, Fokker–Planck, N_crit | 9 |
| `keating_snaith` | Corrected γ₁, N_crit correction, GUE mean spacing | 8 |
| `ep_surfaces` | EP sensitivity, rounding effects, Jordan blocks | 9 |
| `thermodynamics` | Free energy, Landauer cost, spectral entropy, RG flow | 12 |
| Cross-module | Inter-module consistency checks | 7 |
| Regression fixes | Pinned bug-fix regressions (BBP continuity, sampler, …) | 8 |

```bash
pip install -e ".[test]"
pytest -v                                    # 103 tests in src/rmt_llm
pytest --cov=rmt_llm --cov-report=term-missing

# or drive the core through the CLI (no test stack needed):
rmt-llm-verify mp --q 0.1             # MP support + density peak
rmt-llm-verify bbp --theta 2.0        # outlier position, supercritical?
rmt-llm-verify tw --s -1.5 0.5        # Tracy-Widom CDF + moments
rmt-llm-verify nhse --n-ratio 0.5 --gamma 3.0
rmt-llm-verify spacing --n 256 --beta 2
rmt-llm-verify verify                 # self-check of every module
```

**Julia tests:**

```bash
cd laboratory/julia/julia/RMTLLMVerify
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

---

## 🔏 Evidence & reproducibility

Every scientific claim on this page is backed by a machine-checkable
artifact, and the backing is itself checked by CI. [`MANIFEST.json`](MANIFEST.json)
pins the sha256 of the visual layer, the CLI entry points and the pinned
result reports; [`scripts/verify_repo.py`](scripts/verify_repo.py)
re-verifies all of it locally in about a second.

```bash
make verify-repo        # → MANIFEST.json OK — <N> entries verified
python scripts/verify_repo.py --all
```

| Check | What it proves | Enforced by |
|-------|----------------|-------------|
| `MANIFEST.json` sha256 match | Visuals and pinned artifacts were not silently altered | `verify-repo.yml` on every PR |
| Image budgets (AVIF/WebP ≤ 400 KB, GIF ≤ 2 MB, WebM ≤ 3 MB) | The visual layer stays cheap to clone and render | `verify_repo.py --budgets` |
| Alt text on every `<img>`/`<video>` | The layer stays accessible and link-checkable | `verify_repo.py --alt` |
| `rmt-llm-verify verify` exit 0 | The math the visuals claim is the math the code computes | [`cli-doctor.yml`](.github/workflows/cli-doctor.yml) |
| 103 + 353 pytest tests | Formulas behave as the monographs state | [`ci.yml`](.github/workflows/ci.yml) |
| markdownlint + link check | No dead relative paths in any README | [`markdown-lint.yml`](.github/workflows/markdown-lint.yml) |
| CITATION.cff + Zenodo DOI | Citable provenance | [`zenodo.yml`](.github/workflows/zenodo.yml) |

To re-pin after regenerating assets: `make images && make anims && make
og-image && make verify-repo-manifest`.

---

## 🧪 The research laboratory

[`laboratory/`](laboratory/) is a multi-language laboratory: **8
programming languages × 2 versions (English + Russian) = 16 code bases**,
each with an interactive menu, an infinite parameter system (every numeric
bound accepts `inf`), six pre-defined scenarios and five research
experiments.

| Language | Entry point | Notes |
|----------|-------------|-------|
| Python | [`laboratory/python/lab_en/`](laboratory/python/lab_en/) | interactive menu + [`rmt_llm_viz`](laboratory/python/python/rmt_llm_viz/) 3D suite (8 visualisations) |
| Julia | [`laboratory/julia/lab_en/`](laboratory/julia/lab_en/) | [`RMTLLMVerify`](laboratory/julia/julia/RMTLLMVerify/) + [`RMTLLMViz`](laboratory/julia/julia/RMTLLMViz/) REPL menu |
| Java | [`laboratory/java/lab_en/`](laboratory/java/lab_en/) | JavaFX GUI + headless `RMTVerifier` (14 checks) |
| Rust · Go · C++ · R | [`laboratory/`](laboratory/) | the same algorithms ported, each with its own test suite |
| Web | [`laboratory/webapp/`](laboratory/webapp/) | real-time dashboard (Vite + React + Socket.io) |
| **Live laboratory** | [`lab/`](lab/) | the static SPA published at [/rmt-llm-research/lab/live/](https://wild8highlander.github.io/rmt-llm-research/lab/live/) |

Six scenarios verify the research claims — models that already know the
answer lie about their reasoning, hallucination cascades past N_crit,
deception detected in the hidden trace, PII leaking from weights, safety
filters that fire only at output time, and a calibrated-uncertainty control.
Each run can be emitted in 13 formats (txt, md, csv, html, json, pdf, docx,
yaml, xml, latex, parquet, xlsx, sqlite) and 8 chart types in 4 formats
each (PNG 600 DPI, PDF, SVG, interactive Plotly HTML).

```bash
cd laboratory/python/lab_en
pip install -r requirements.txt
python main.py              # interactive menu
python run_full_lab.py      # non-interactive full run
```

Full documentation: [`laboratory/README.md`](laboratory/README.md).

---

## 🩺 The RCDA intervention program (neural_lab)

The laboratory is not only observing models — it is operating on them. The
**RCDA program** takes a real Hugging Face model with a measurable behavioural
defect (greedy repetition loops), finds the defect spectrally (probe → matrix
scans → channel decomposition), and then trains the repository's formula into
the weights: `pen = (vᵀh/‖v‖)² + β·relu(mse − cap)` — a hard abilities
anchor, 150 Adam steps, one evaluator per round (ρ_bad / loop_share / KL / PPL
/ Tracy–Widom / cos(u₁, v)).

| Patient | Rounds | Headline |
|---------|--------|----------|
| [`MNN-Pocket-0.3B`](neural_lab/MNN-Pocket-0.3B/README.md) (Qwen3 0.3B, 28L) | RCDA-1…5 | **ρ_bad 0.80 → 0.35 (−56%)**, TW pass ×3, cos(u₁,v) 0.72/0.64/0.29 — *"the model found a spectrally clean solution of the same class on its own"* |
| [`Gemma3-1B-IT`](neural_lab/Gemma3-1B-IT/README.md) (Gemma3 1B, 26L) | RCDA-5/6/7 | penalty **−72% / −63% / −80%** across the three levers, ρ_bad 0.94 → 0.88 at KL **0.002**, MLP-channel diagnosis (68.6% of the loop's write energy), edits align with v (cos ≤ 0.89) — the alignment conclusion replicates on a second architecture |

<p align="center">
  <img src="neural_lab/Gemma3-1B-IT/Graphics/anims/training-loop.gif" width="380" loading="lazy" alt="pen_norm melting over 150 steps for the three Gemma RCDA variants">
  <img src="neural_lab/Gemma3-1B-IT/Graphics/anims/defect-melt.gif" width="380" loading="lazy" alt="the defect state morphing across the arms">
</p>
<p align="center"><sub><em>
  Both loops rebuilt from the committed training logs — the frames are the
  measured trajectories. The full story, the leverage chart and the
  one-command reproduction live in the <a href="neural_lab/Gemma3-1B-IT/README.md">kit README</a>.
</em></sub></p>

**Start here:** [the kit README](neural_lab/Gemma3-1B-IT/README.md) →
[RCDA-5 report](neural_lab/Gemma3-1B-IT/R%20-%20CDA%20%E2%80%94%205/Research/RCDA/RCDA5_REPORT.md) →
[RCDA-7 report](neural_lab/Gemma3-1B-IT/R%20-%20CDA%20%E2%80%94%207/Research/RCDA/RCDA7_REPORT.md).

---

## 📝 Documents

The full MkDocs Material site — tutorials, API reference rendered live from
the source, ADRs, community pages — builds from [`docs/`](docs/) in strict
mode and deploys automatically:

```text
https://wild8highlander.github.io/rmt-llm-research/
```

Dark/light aurora palette, instant search (EN + RU), MathJax, Mermaid, a
custom 404 page and a generated sitemap. The **live laboratory** is published
from the same deployment at [`/lab/`](https://wild8highlander.github.io/rmt-llm-research/lab/live/).

### Monographs — 12 renderings (M01–M06 × EN/RU)

| Monograph | English | Russian |
|-----------|---------|---------|
| Full spectral analysis | [`M01`](docs/monographs/M01_spectral_analysis/) | [`ru/`](docs/monographs/ru/) |
| arXiv preprint | [`M02`](docs/monographs/M02_arxiv_preprint/) | [`ru/`](docs/monographs/ru/) |
| BlackGold v1 / v2 | [`M03`](docs/monographs/M03_blackgold_v1/) · [`M04`](docs/monographs/M04_blackgold_v2/) | [`ru/`](docs/monographs/ru/) |
| RLHF trap & thermodynamics | [`M05`](docs/monographs/M05_llm_analysis_merged/) | [`ru/`](docs/monographs/ru/) |
| Ten paths to inevitable hallucination | [`M06`](docs/monographs/M06_complex_hallucinations/) | [`ru/`](docs/monographs/ru/) |

Papers: [`docs/papers/`](docs/papers/) — the merged analysis paper (PDF
distributed with releases).

---

## ❓ FAQ

The full FAQ is at [`docs/getting-started/faq.md`](docs/getting-started/faq.md)
(live: [wild8highlander.github.io](https://wild8highlander.github.io/rmt-llm-research/getting-started/faq/)).

<details>
<summary><b>What is this project?</b></summary>

A research program that treats the covariance matrix of LLM hidden states as
the density matrix of a quantum system. If the spectrum follows the
Marchenko–Pastur law the model is mixing random associations; if one
eigenvalue leaves the bulk, the model recalled something structured.
</details>

<details>
<summary><b>Is this a real LLM?</b></summary>

No — and it does not pretend to be. The repository contains the *theory*
(the `rmt_llm` package), a from-scratch TinyGPT (~2.5M parameters, pure
NumPy, hand-written autodiff) and the RCDA programme that applies the
formula to real Hugging Face models.
</details>

<details>
<summary><b>Which number is the headline?</b></summary>

N_crit ≈ 114.55 tokens: the critical context length past which ten
independent mathematical paths put the model in the hallucination regime.
It is an <em>estimate</em> derived from γ₁ and θ_b — not a theorem of
Marchenko–Pastur — and the repository states it as such everywhere.
</details>

<details>
<summary><b>Why does the BBP formula look different in different places?</b></summary>

The supercritical branch is the classical continuous one,
λ_max = σ²(1 + ϕ)(1 + q/ϕ), which equals the bulk edge at the threshold.
The older simplified branch σ²(1 + θ²/q) was discontinuous there; it
survives as `bbp_lambda_max_legacy` so that figures and logs rendered
before the correction stay reproducible, and the live laboratory prints
both side by side.
</details>

<details>
<summary><b>How do I verify a claim from this page?</b></summary>

Every table here has a command behind it: `make verify-repo` for the
manifest, `rmt-llm-verify verify` for the math, `make test` for the suite
(461 collected tests, ~35 s), and `make check-links` for the link graph.
</details>

<details>
<summary><b>Can I use the live laboratory offline?</b></summary>

Yes. It is a static bundle with no server and no API keys:
`cd lab && npm install && npm run build` produces `lab/dist/`, which you
can serve from any file host.
</details>

---

## 🗺️ Roadmap

The public roadmap lives in [`docs/ROADMAP.md`](docs/ROADMAP.md) (themes for
2026) and [`docs/community/roadmap.md`](docs/community/roadmap.md). Nearest
milestones: the RCDA programme moving from two patients to a protocol, the
spectral probe landing in the live laboratory, and the monographs being
submitted as a preprint series.

---

## 📖 Citation

```bibtex
@article{rmt-llm-research-2026,
  title   = {Spectral Statistics of LLM Activation Matrices: A Random Matrix Theory Approach to Cognitive Mode Detection},
  author  = {Isaev, Iskhak Hamzatovich},
  year    = {2026},
  journal = {Preprint},
  url     = {https://github.com/wild8highlander/rmt-llm-research}
}
```

Machine-readable metadata: [`CITATION.cff`](CITATION.cff) ·
archive DOI: [10.5281/zenodo.21825389](https://doi.org/10.5281/zenodo.21825389) ·
ORCID [0009-0003-7299-0701](https://orcid.org/0009-0003-7299-0701).

---

## 🤝 Contributing

We welcome contributions of every size — from a typo fix to a new RMT module.
See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the full guide (400+ lines, all
8 languages covered).

```bash
git clone https://github.com/<your-fork>/rmt-llm-research.git
cd rmt-llm-research
make install-dev          # installs dev deps + pre-commit hooks
make check                # quick local validation
# ...make your changes...
make ci                   # full local CI simulation
# open a PR against main
```

| Where | What |
|-------|------|
| [`.github/ISSUE_TEMPLATE/`](.github/ISSUE_TEMPLATE/) | bug, feature and documentation templates |
| [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) | PR checklist + breaking-change section |
| [`SECURITY.md`](SECURITY.md) | vulnerability disclosure policy |
| [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) | Contributor Covenant 2.1 |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | architecture and design principles |
| [`docs/community/dependabot.md`](docs/community/dependabot.md) | the self-healing maintenance policy |

CI runs a Python 3.10–3.12 × Ubuntu/macOS/Windows matrix plus Julia, Rust, Go
and C++, CodeQL, 30+ pre-commit hooks, markdownlint, a link checker, the
evidence gate and an OpenSSF Scorecard.

---

## 🌟 Contributors

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- ALL-CONTRIBUTORS-LIST:END -->

Thanks to everyone who has contributed to this project! Want to join them?
See [`CONTRIBUTING.md`](CONTRIBUTING.md) and pick up an issue labelled
[`good first issue`](https://github.com/wild8highlander/rmt-llm-research/labels/good%20first%20issue).

---

## 📜 License

This work is licensed under the **Proprietary All-Rights-Reserved License**.
All rights belong exclusively to Iskhak Hamzatovich Isaev. No distribution,
no academic redistribution, no commercial use, no derivative works, no AI
training. See [LICENSE](./LICENSE) for the full terms. The previous
CC BY-NC-SA 4.0 license applied to the earlier releases; from the version
recorded in [CHANGELOG.md](CHANGELOG.md) onwards the terms above apply.

---

<p align="center">
  <sub>Built with ❤️ by <a href="https://github.com/wild8highlander">Iskhak Hamzatovich Isaev</a> · ORCID: <a href="https://orcid.org/0009-0003-7299-0701">0009-0003-7299-0701</a></sub>
</p>
