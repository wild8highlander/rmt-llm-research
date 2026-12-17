# Methodology

This page states what each published number of the [neural laboratory](index.md)
actually is: which file it comes from, what was measured, and how the
uncertainty was computed. The short version: nothing on this section is a
simulation, and nothing is a hand-written conclusion.

## Where the numbers come from

| Result | Source of truth |
|---|---|
| H1 predictors | `neural_lab/science/results/h1_v1/report.json` |
| H1 scaling ladder | `neural_lab/science/results/h1_scaling/aggregate.json` |
| Stage 2 — detector race | `neural_lab/stages/results/smoke_pythia70m/stage2/report.json` |
| Stage 3 — survival fit | `.../stage3/fit.json`, `.../stage3/error_curve.csv`, `.../stage3/trajectories.jsonl` |
| Stage 4 — alignment and tails | `.../stage4/report.json` |
| OCRia arms | `neural_lab/OCRia-nano-1/Results/summary_all_arms.json` |
| MNN rounds | `neural_lab/MNN-Pocket-0.3B/R CDA - 3/.../rcda2_benchmark.json`, `.../R CDA - 4/.../partA_*.json` |
| Gemma arms and digest | `neural_lab/Gemma3-1B-IT/LlamaFactory/results/summary_round8.json`, `.../rcda6_spectral_digest.json` |

The SHA-256 digest of each of these files is printed in the
[provenance table](data-tables.md), and `scripts/build_neural_lab_data.py
--check` refuses to publish a page whose numbers no longer match them.

## H1 — the hallucination endpoint

The endpoint is a wrong answer. Observations are grouped by task, so the
unit of resampling is a task and not a single answer: a bootstrap that
resampled answers independently would leak the family structure into the
interval. The report therefore uses task-level and leave-one-family-out
resampling, and the label-permutation test is reported with an explicit
caveat, because most task families contain a single class — the
randomisation space is too small to interpret.

| Quantity | Definition |
|---|---|
| ROC-AUC | Ranking quality of the predictor against the wrong-answer label; 0.5 is chance |
| Average precision | Area under the precision–recall curve; comparable with the prevalence of the positive class |
| Brier | Mean squared error of the predicted probability |
| ECE | Expected calibration error of the raw probability |
| 95% CI | Task-clustered bootstrap, 2000 resamples |
| Permutation p | Label permutation within task strata, 2000 permutations |

The page draws the bootstrap interval of the ROC-AUC and the average
precision of every predictor. Where an interval crosses the prevalence
line, the predictor is not separated from the base rate.

## The scaling ladder

Three cells of the same protocol — S, M and L — differ in parameter count,
depth and width. Every cell is evaluated on the same corpus with the same
number of observations and tasks, so the positive count changes only where
the labels change.

The reported difference is ΔAUC(D − B): the combined spectral+confidence
predictor against the confidence baseline. The strict criterion is a
permutation test at 0.05; the report states explicitly that no cell
reaches it, and that the direction nevertheless replicates in all three.

## Stage 2 — the detector race

Eight detectors — two spectral, six baselines — are scored on the same
labelled units of a real model (`EleutherAI/pythia-70m`). The
confidence intervals come from a clustered bootstrap that resamples items,
and the spectral-versus-baseline comparison is a *paired* ΔAUROC computed
only on the units that carry both detectors, which is why the paired
counts are much smaller than the per-detector counts.

The pre-registered criterion is satisfied when the ΔAUROC interval
excludes zero on at least one pair. It is — twice, against the semantic
entropy baseline. The page prints the paired counts next to every
detector so that the size of the sample is visible.

## Stage 3 — the collapse fit

The time of the first wrong token is fitted with a two-parameter Weibull
survival model:

- **τ (scale)** — the token position at which the survival function has
  fallen to 1/e;
- **γ (shape)** — γ ≈ 1 is a constant hazard, γ ≫ 1 an accelerating
  collapse;
- **mean T_crit** — τ·Γ(1 + 1/γ), the expected token of the first error.

Trajectories that never go wrong enter the likelihood as censored
observations, they are not dropped. The binned error curve is
non-parametric: the token axis is split into bins, the rate of each bin is
the number of errors divided by the number of trajectories still at risk,
and the at-risk counts are printed under the axis. The dashed curve on
the figure is the fitted survival function — a model of the measurement,
drawn next to the measurement and labelled as such.

The criterion of this stage needs at least three models in the scaling
test; a single-model run resolves to *not resolved* rather than to a
negative or a positive answer.

## Stage 4 — the mechanism

Two alignments are tested, both as a correlation `r`:

- **Logit lens** — between the layer that carries the spectral spike and
  the layer that commits the answer;
- **Activation patching** — between the gap statistic of the clean and
  the corrupted run and the restoration of the answer probability.

The heavy-tail audit fits a power law to the eigenvalues of every probed
weight matrix, reports the exponent α, the cut-off x_min and the
Kolmogorov–Smirnov distance of the fit, and classifies each matrix into
the bands of Martin & Mahoney. The criterion requires an alignment that
is both positive and significant; on this run there is none, so the
stage is *not supported*.

## The intervention kits

The surgery wing works with three real Hugging Face models. The metrics
it reports are:

| Metric | Definition |
|---|---|
| Phantom rate | Share of the non-text frames on which the model emits a phantom answer |
| CER | Character error rate on the clean, degraded and control splits |
| Exact match | Share of clean frames answered exactly |
| AUC geometry / confidence | How well the *geometry* of the generation, and the confidence of the model, separates the arms |
| ρ_bad | Share of generations trapped in the repetition defect |
| Loop share | Share of the tokens that belong to a repeated n-gram |
| Relative Frobenius | Size of the edit in the Frobenius norm, relative to the weight matrix |
| cos(u₁, v) | Cosine between the leading eigenvector of the spectrum and the surgical direction |
| σ₁ share | Share of the spectral mass carried by the leading eigenvalue |
| Tracy–Widom verdict | Whether the residual of the edited matrix is a fluctuation of the MP law |

The geometry/confidence split is the most informative column of the
table: the geometry separates the arms in every run, the confidence of the
model separates none of them. The Gemma round is published with the arm
that failed next to the arm that worked.

## What this page does not show

- No spectrum was simulated for display. The only simulated object on the
  whole site is the hero of the interactive [laboratory](../lab/index.md),
  which says so in its caption.
- No analytic curve is presented as a measurement: the Marchenko-Pastur
  profile, the Weibull fit and the Tracy-Widom thresholds are drawn in
  a different colour and are labelled.
- The page does not average, smooth, or re-weight anything. Every
  statistic is the one the report computed.
- Where the report says *inconclusive*, *not resolved* or *not supported*,
  this page says the same word.
