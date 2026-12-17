<section class="home-hero" markdown>

<p class="home-eyebrow">RMT · LLM · spectral statistics of language models</p>

# The mathematics of a language model, <em>running in your browser</em>

Ten independent derivations of the same critical token count — from the
Marchenko-Pastur law and the BBP transition to the non-Hermitian skin
effect, Caputo fractional dynamics and the Keating-Snaith corrections —
plus a laboratory that measures the same quantities on real models.

<div class="home-cta-row" markdown>
<a href="lab/" class="home-cta home-cta-primary">Open the laboratory</a>
<a href="neural-lab/" class="home-cta">Neural laboratory</a>
<a href="getting-started/installation/" class="home-cta">Install the package</a>
</div>

<div class="home-stat-row" markdown>
<div><b>487</b><span>verification tests</span></div>
<div><b>8</b><span>implementation languages</span></div>
<div><b>12</b><span>monographs</span></div>
<div><b>0</b><span>simulated spectra</span></div>
</div>

</section>

<figure class="home-shot" markdown>
<img src="assets/lab/lab-spectra.png" alt="The laboratory: the Marchenko-Pastur shell in cyan with the BBP outlier in amber, the histogram against the violet MP curve and the measurement ledger">
<figcaption>Live laboratory — a Wishart matrix diagonalised with the Jacobi method in your browser, against the closed-form Marchenko-Pastur density.</figcaption>
</figure>

## What's in this project?

<div class="home-cards" markdown>

<div class="home-card" markdown>

### Interactive laboratory

A pretrained transformer is executed locally through ONNX Runtime Web; its
per-layer tensors are diagonalised in the browser and compared against the
Marchenko-Pastur bulk, the BBP transition and Tracy-Widom.

[Enter the laboratory ->](lab/index.md)

</div>

<div class="home-card" markdown>

### Field guide

How to read what the laboratory prints: the Marchenko-Pastur bulk, the BBP
outlier, the Tracy-Widom fluctuation, the spectral entropy and the
Kolmogorov-Smirnov distance — with the thresholds that separate noise from
a phase transition.

[Read the guide ->](lab/field-guide.md)

</div>

<div class="home-card" markdown>

### Theoretical core

Pure-Python implementations of every RMT formula — Marchenko-Pastur, BBP,
Tracy-Widom, NHSE, Caputo, Keating-Snaith, exceptional-point surfaces and
thermodynamics.

[src/rmt_llm/](https://github.com/wild8highlander/rmt-llm-research/tree/main/src/rmt_llm) ->

</div>

<div class="home-card" markdown>

### Neural laboratory

A pre-registered pipeline that predicts, measures, validates and — when the
evidence demands it — falsifies its own hypotheses about the spectra of
trained models.

[Published results ->](neural-lab/index.md)

</div>

<div class="home-card" markdown>

### TinyGPT

A 2.5M-parameter pure-NumPy transformer with hand-written backpropagation,
a BPE tokenizer and an Adam optimizer.

[laboratory/python/lab_en/](https://github.com/wild8highlander/rmt-llm-research/tree/main/laboratory/python/lab_en) ->

</div>

<div class="home-card" markdown>

### 8-language laboratory

The same interactive menu implemented in Python, Julia, Java, Rust, Go, C++,
R and React — every port emitting one shared JSON schema.

[laboratory/](https://github.com/wild8highlander/rmt-llm-research/tree/main/laboratory) ->

</div>

<div class="home-card" markdown>

### Documents

Six English and six Russian monographs, one arXiv preprint and the API
reference generated from the source itself.

[docs/](https://github.com/wild8highlander/rmt-llm-research/tree/main/docs) · [papers/](https://github.com/wild8highlander/rmt-llm-research/tree/main/papers) ->

</div>

</div>

## Quick start

```bash
# 1. Clone
git clone https://github.com/wild8highlander/rmt-llm-research.git
cd rmt-llm-research

# 2. Install (dev mode — includes test + lint deps)
pip install -e ".[dev]"

# 3. Run tests
pytest -v                              # 461 tests across Python (487 with the [bench] extra)
make test-all                          # all 8 languages (slow)

# 4. Train TinyGPT (30 epochs, ~17 min on CPU)
cd laboratory/python/lab_en
python main.py                         # then choose menu item 14

# 5. Generate text from the trained model
python main.py                         # then choose menu item 15
```

See [Getting Started -> Installation](getting-started/installation.md) for
detailed instructions including Julia, Java, and Docker.

---

## Why this project exists

Modern LLMs hallucinate, and the question "*why?*" has a precise mathematical
answer. This repository collects ten independent derivations of the same
critical token count $N_{\text{crit}}$ — from the Marchenko-Pastur law, the BBP
phase transition, the Tracy-Widom distribution, the non-Hermitian skin effect,
Caputo fractional dynamics, exceptional-point surfaces, and Keating-Snaith
finite-$N$ corrections.

The same mathematics also explains *why* RLHF amplifies the problem
(the "utility trap") and why autoregressive generation is thermodynamically
irreversible (Landauer principle applied to the spectral entropy $S_{\text{spec}}$).

---

## Where to go next

| If you want to… | Read this |
|------------------|-----------|
| Measure a real model in the browser | [Interactive laboratory](lab/index.md) |
| See the measured results of the neural laboratory | [Neural laboratory](neural-lab/index.md) |
| Understand the math | [The preprint](https://github.com/wild8highlander/rmt-llm-research/raw/main/docs/en/RMT_LLM_Arxiv_Preprint.docx) |
| Run the verification tests | [Getting Started -> Quick Start](getting-started/quick-start.md) |
| Train TinyGPT from scratch | [Tutorial: Training TinyGPT](tutorials/02-training-tinygpt.md) |
| Read the API | [API Reference](api/index.md) |
| Understand the architecture | [Architecture Overview](architecture/index.md) |
| Contribute | [Contributing Guide](community/contributing.md) |
| See what's planned | [Roadmap](community/roadmap.md) |

---

## Citation

If this work informs your research, please cite:

```bibtex
@article{rmt-llm-research-2026,
  title   = {Spectral Statistics of LLM Activation Matrices:
             A Random Matrix Theory Approach to Cognitive Mode Detection},
  author  = {Isaev, Iskhak Hamzatovich},
  year    = {2026},
  journal = {Preprint},
  url     = {https://github.com/wild8highlander/rmt-llm-research}
}
```

See [`CITATION.cff`](https://github.com/wild8highlander/rmt-llm-research/blob/main/CITATION.cff)
for the machine-readable version.

---

## License

Proprietary — all rights reserved by Iskhak Hamzatovich Isaev.
See [`LICENSE`](https://github.com/wild8highlander/rmt-llm-research/blob/main/LICENSE)
for full terms.
