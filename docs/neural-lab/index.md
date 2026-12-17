# Neural laboratory

<div class="nl-landing" markdown>

<div class="nl-hero-frame">
<canvas id="nl-hero" class="nl-hero" data-hero aria-hidden="true"></canvas>
</div>

<div class="nl-landing-copy" markdown>

<p class="nl-eyebrow">rmt-llm-research · neural_lab</p>

# What the spectral probes found on real models

The `neural_lab/` folder of this repository is a working laboratory: a
pre-registered pipeline that predicts, measures, validates and — when the
evidence demands it — falsifies its own hypotheses about the spectra of
trained language models. This page publishes its results.

Every number here was produced by a run whose passport (weight digest,
dataset hash, seed, environment) is stored next to the result, and every
figure is drawn from a catalogue that a script extracts from those
reports. Nothing was retyped by hand, and nothing was smoothed to look
better than it was: where a criterion came out negative, the page says so.

<p class="nl-hero-caption">The reel above is not an illustration — each
panel is a measured result: the ROC-AUCs of the H1 predictors, the
ΔAUC of the scaling ladder, the detector race, the collapse curve, the
heavy-tail exponents, and the phantom rate of the OCRia arms.</p>

<div class="nl-cta-row">
<a href="data-tables.md" class="nl-cta nl-cta-primary">Every number as a table</a>
<a href="methodology.md" class="nl-cta">How each result is measured</a>
<a href="../lab/index.md" class="nl-cta">The interactive laboratory</a>
</div>

<div class="nl-stat-row">
<div><b data-stat="h1.observations">—</b><span>observations in the H1 cohort</span></div>
<div><b data-stat="h1.bestAuc">—</b><span>best predictor ROC-AUC</span></div>
<div><b data-stat="stage3.tau">—</b><span>tokens to the collapse (τ)</span></div>
<div><b data-stat="sources.count">—</b><span>source files behind this page</span></div>
</div>

</div>

</div>

## The programme

<div class="nl-pipeline" markdown>

```mermaid
flowchart LR
    A["Hypothesis<br/>pre-registered"] --> B["Measurement<br/>spectral probe"]
    B --> C["Prediction<br/>held-out endpoint"]
    C --> D["Validation<br/>bootstrap · permutation"]
    D --> E["Falsification<br/>criterion decides"]
```

</div>

The pipeline of the science core is closed on purpose: a hypothesis is
written down with the criterion that would kill it, the measurement is
taken on a real model, and the criterion — not the story — decides the
outcome. Three of the four stages below ended with a *negative or
unresolved* verdict. They are published anyway.

## H1 — can the spectrum see the mistake?

The first hypothesis asks whether spectral features of the residual stream
carry information about a wrong answer. The cohort is a set of
observations over tasks, with a base rate of a few per cent — the
measurement is therefore hard, and the confidence intervals say so.

<div class="nl-figure" markdown>

### ROC-AUC of the H1 predictors

<div class="nl-chart" data-chart="h1-forest" data-label="ROC-AUC of the H1 predictors with bootstrap confidence intervals"></div>

</div>

The combined predictor (spectral features plus model confidence) is the
strongest of the six, and the ablation that removes the spectral part is
the weakest of the three "internal" predictors — but the interval of the
best predictor still overlaps the interval of the ablation, and the cohort
holds only a handful of positives. The honest reading is **direction, not
proof**.

<div class="nl-figure" markdown>

### Average precision against the prevalence

<div class="nl-chart" data-chart="h1-ap" data-label="Average precision of the H1 predictors against the prevalence of the positive class"></div>

</div>

Average precision is compared against the prevalence of the positive
class: a predictor that only knows the base rate lands exactly on the
dashed line, and the measured predictors sit barely above it.

## The scaling ladder

The same hypothesis was re-run on three model scales — from under half a
million parameters to four million — with the same corpus and the same
protocol.

<div class="nl-figure" markdown>

### ΔAUC of the spectral features with the scale

<div class="nl-chart" data-chart="scaling" data-label="ROC-AUC of the three predictors against the parameter count of the three model scales"></div>

</div>

The direction replicates in all three cells, and the strict criterion — a
permutation test — does not. In the largest cell the bootstrap interval
of the difference excludes zero, in the smallest it does not, and the
middle cell is flat. The report calls the hypothesis **inconclusive**,
and so does this page.

## Stage 2 — the detector race

The staged pipeline then asks a sharper question: on a real model, do the
spectral detectors beat the standard baselines at spotting a hallucination?

<div class="nl-figure" markdown>

### AUROC of every detector

<div class="nl-chart" data-chart="stage2-race" data-label="AUROC of every stage-2 detector with its confidence interval"></div>

</div>

The two spectral detectors reach a perfect AUROC — on **two** paired
units. Every other detector is measured on more units and lands much
lower. The pre-registered criterion is satisfied (the ΔAUROC interval
excludes zero against the semantic-entropy baseline), and the report
records it as supported; the sample behind it is what a reader should
weigh.

<div class="nl-verdict" markdown>
<b>Pre-registered criterion — stage 2</b><br/>
<span data-verdict="verdict.stage2">—</span>
</div>

## Stage 3 — when does the collapse arrive?

Stage 3 fits the time of the first wrong token with a Weibull survival
model and bins the error rate by token position.

<div class="nl-figure" markdown>

### Error rate per token bin

<div class="nl-chart" data-chart="stage3-curve" data-label="Measured error rate per token bin with the fitted Weibull survival function"></div>

</div>

<div class="nl-figure" markdown>

### First wrong token of every task

<div class="nl-chart" data-chart="stage3-traj" data-label="Token position of the first wrong token, one row per task family"></div>

</div>

The fitted shape parameter is far above one: the hazard is not constant,
the collapse accelerates once the context has grown. The criterion for
this stage asks for at least three models in the scaling test, and this
run has one — so the stage resolves to **not resolved** rather than to a
yes.

<div class="nl-verdict" markdown>
<b>Pre-registered criterion — stage 3</b><br/>
<span data-verdict="verdict.stage3">—</span>
</div>

## Stage 4 — the mechanism that did not show up

Stage 4 tries to tie the spectral spike to the layer that actually
commits the answer: through the logit lens and through activation
patching.

<div class="nl-figure" markdown>

### Spike–commit alignment

<div class="nl-chart" data-chart="stage4-align" data-label="Correlation of the spectral spike with the committing layer and of the patching restoration"></div>

</div>

None of the correlations is both positive and significant, so the
criterion returns **not supported**: on this run the spike is not yet a
mechanism.

<div class="nl-figure" markdown>

### Heavy-tail exponents of the probed matrices

<div class="nl-chart" data-chart="stage4-tail" data-label="Fitted power-law exponent of every probed weight matrix"></div>

</div>

The weight matrices sit in the weak band of the Martin–Mahoney
classification — heavy, but far from the power-law regime that would
support a spectral mechanism.

<div class="nl-verdict" markdown>
<b>Pre-registered criterion — stage 4</b><br/>
<span data-verdict="verdict.stage4">—</span>
</div>

## The three intervention kits

The second half of `neural_lab/` is surgery: three real Hugging Face
models were probed for their defect, cut along the leading spectral
direction, and re-measured.

<div class="nl-gallery" markdown>

![Marchenko-Pastur fit of the character-level matrices of OCRia-nano-1](assets/labs/ocria-mp-fit.png)

![The BBP spike of the MNN-Pocket-0.3B intervention kit](assets/labs/mnn-bbp-theta.png)

![The repetition defect of Gemma3-1B-IT that the intervention cures](assets/labs/gemma-headline-defect.png)

</div>

### OCRia-nano-1 — three arms of one model

<div class="nl-chart" data-chart="ocria-auc" data-label="AUC of the geometry and of the confidence for the three OCRia arms"></div>

The geometry of the generation separates the arms; the confidence of the
model separates nothing. The phantom rate of the classic arm is an order
of magnitude below the untouched arm.

### Gemma3-1B-IT — the formula arm and the data arm

<div class="nl-chart" data-chart="gemma-arms" data-label="Repetition defect of the base model and of the two Gemma intervention arms"></div>

The honest result of this round is uncomfortable and therefore published:
the arm trained with the formula as a loss has a *worse* repetition rate
than the base model, while the ordinary supervised arm is clearly
better. The repository keeps both.

### MNN-Pocket-0.3B — the RCDA rounds

<div class="nl-chart" data-chart="mnn-rounds" data-label="Repetition rate and loop share before and after the MNN spectral edit"></div>

The spectral edit reduces the repetition rate of the MNN rounds while
leaving the perplexity ratio close to one — the edit is small, and the
measurement says what it costs.

## Honest limitations

- The stage-2 race is decided on a handful of paired units; a perfect
  AUROC on two units is a promise, not a measurement.
- The H1 cohort holds a few positives, so its intervals are wide and
  the ranking of the predictors is not separated.
- The stage-3 run is a single model, so the scaling criterion cannot be
  evaluated.
- The stage-4 alignment is null on this run; the repository states that
  the spike is not yet a mechanism, and this page does not dress it up.
- The Gemma round was validated on a CPU-only box with a small protocol;
  the numbers are the ones that box produced.
- Everything on this page is a *summary* of the committed reports. The
  reports themselves — with their passports — remain the source of
  truth.

## How this page is built

<div class="nl-verify" markdown>

The catalogue behind every figure is generated from the committed reports
of `neural_lab/`:

```bash
python scripts/build_neural_lab_data.py            # rebuild
python scripts/build_neural_lab_data.py --check    # fail if stale
```

The script records the SHA-256 digest of every source file it reads, and
CI runs the `--check` mode, so a page whose numbers no longer match the
repository cannot be published. The full tables are on the
[result tables](data-tables.md) page, the measurement details on the
[methodology](methodology.md) page.

</div>

<script type="module">
import { mountNeuralLab } from './assets/neural-lab.mjs';

mountNeuralLab().catch((error) => {
    console.error('neural-lab: rendering failed', error);
});
</script>
