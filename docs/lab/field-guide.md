---
title: Reading the spectrum
description: A field guide to the numbers the laboratory prints — what the bulk, the outlier, the Tracy-Widom fluctuation and the entropy actually mean.
---

# Reading the spectrum

A spectrum is a list of numbers. This page is about what each of them means,
what a healthy model looks like, and what a deviation from the healthy shape
is actually telling you. Everything here is produced by the
[interactive laboratory](index.md) and by the
[spectral bench](live-bench.md); the algebra behind it is in the
[methodology](methodology.md).

<div class="home-stat-row" markdown>

<div><b>4</b><span>figures per run</span></div>
<div><b>30</b><span>layers measured</span></div>
<div><b>463</b><span>parity checks</span></div>
<div><b>0</b><span>simulated spectra</span></div>

</div>

---

## The one-minute version

Every layer of a transformer produces a key matrix $X$ of shape $T \times D$,
where $T$ is the number of tokens seen so far and $D$ is the width of the
residual stream. Normalise it into a covariance

$$
C = \frac{X X^{\top}}{T - 1},
$$

and take its eigenvalues $\lambda_1 \geq \lambda_2 \geq \dots \geq \lambda_D$.
Those eigenvalues are the spectrum. Everything the laboratory prints is a
question asked of that list.

---

## 1. The bulk — is the model still random?

For an untrained or a heavily trained model, the eigenvalues of $C$ obey the
**Marchenko-Pastur law**:

$$
\rho(\lambda) = \frac{\sqrt{(\lambda_+ - \lambda)(\lambda - \lambda_-)}}{2\pi q \lambda},
\qquad
\lambda_{\pm} = \sigma^2 (1 \pm \sqrt{q})^2, \qquad q = D/T.
$$

The bulk is the *body* of the spectrum — the eigenvalues that belong to the
random directions of the residual stream. Three numbers describe it:

| Symbol | Meaning | How it is computed |
|---------|---------|--------------------|
| $\sigma^2$ | mean spectral density | $\operatorname{Tr}(C)/D$, zeros included |
| $q$ | aspect ratio | $D/T$ — the width of the stream against the length of the context |
| $\lambda_{\pm}$ | bulk edges | $\sigma^2(1 \pm \sqrt{q})^2$ |

**How to read it.** The cyan curve on the first figure is the Marchenko-Pastur
density evaluated at your own $q$ and $\sigma^2$. When the measured histogram
collapses onto that curve, the layer still behaves like a random matrix with
that aspect ratio. When it does not — when the bulk is *heavier* than the law
predicts — the layer has organised: it has learned directions that are not
generic any more.

**Watch the aspect ratio.** It moves as the context grows: a layer
measured at $T = 16$ and the same layer measured at $T = 1024$ have different
bulk edges. It is the *comparison* against the law that carries the
information, not the absolute position of the edges.

---

## 2. The outlier — is there a spike, and how strong is it?

A real trained model almost always carries a small number of eigenvalues
above the bulk. The **BBP transition** says where the boundary is:

$$
\theta_c = \sqrt{q}, \qquad
\lambda_{\max} > \lambda_+ \iff \theta > \sqrt{q},
$$

where the effective spike is

$$
\theta = \frac{\lambda_{\max}}{\sigma^2} - 1.
$$

The laboratory prints $\theta$ next to every layer, and the golden column on
the second figure is the largest eigenvalue of the layer you have selected.

**How to read it.**

- $\theta < \sqrt{q}$: the largest eigenvalue still belongs to the bulk. The
  layer is *subcritical* — no outlier, no singularity.
- $\theta \approx \sqrt{q}$: the layer sits exactly on the transition. This is
  the critical regime, and it is where the Tracy-Widom fluctuations are
  largest.
- $\theta > \sqrt{q}$: the model has left the random-matrix phase. The
  outlier is a real, isolated direction — often the residual stream's
  "attention sink", sometimes a token embedding.

The transition line $\phi = \sqrt{q}$ is drawn on the $(q, \phi)$ surface of
the second figure, and the laboratory marks every layer that has crossed it.

---

## 3. Tracy-Widom — how sharp is the edge?

Near the transition the largest eigenvalue is not a smooth function of the
model: it fluctuates on the scale of $N^{-2/3}$ with the **Tracy-Widom
distribution**. The laboratory prints the normalised fluctuation

$$
W_2 = \frac{\lambda_{\max} - \lambda_+}{\sigma^2 q^{2/3} T^{-2/3}},
$$

whose reference distribution is $\mathrm{TW}_2$.

**How to read it.** The third figure draws the measured $W_2$ against the
theoretical CDF. If the measured points lie on the reference curve, the layer
behaves like a random matrix *right at the transition* — the fluctuation is
universal and carries no extra information. If they sit to the right of the
curve, the largest eigenvalue is larger than the theory allows: the layer has
structure the random-matrix ensemble does not.

---

## 4. Entropy and effective dimension — how many directions are alive?

The spectral entropy of the layer is

$$
S_{\text{spec}} = -\sum_{i=1}^{D} p_i \log p_i, \qquad p_i = \frac{\lambda_i}{\sum_j \lambda_j},
$$

and the **participation ratio** (effective dimension) is

$$
D_{\text{eff}} = \frac{\left(\sum_i \lambda_i\right)^2}{\sum_i \lambda_i^2}.
$$

Both are normalised by $D$ in the interface, so $1.0$ means "every direction
carries the same weight" and values close to $0$ mean "one direction carries
everything".

**How to read it.** A layer whose effective dimension collapses while its
outlier grows is concentrating its representation. The third figure — the
activation manifold — shows the same thing geometrically: the points of the
manifold collapse onto a few directions.

---

## 5. The Kolmogorov-Smirnov distance — the honesty check

The laboratory computes the KS distance between the empirical spectral
distribution and the Marchenko-Pastur law:

$$
D_{\text{KS}} = \sup_x \left|F_{\text{emp}}(x) - F_{\text{MP}}(x)\right|.
$$

This is the single number to watch. It is the distance between the model and
the random-matrix baseline, and it is what makes the other numbers readable:
a $\theta$ far from $\sqrt{q}$ only means something if $D_{\text{KS}}$ is
small.

| $D_{\text{KS}}$ | Reading |
|--------------|----------|
| $< 0.01$ | the layer is indistinguishable from a random matrix at this $q$ |
| $0.01 - 0.05$ | mild organisation — a weak outlier, still inside the law's error |
| $> 0.05$ | the layer has left the ensemble; the bulk parameters are no longer the whole story |

---

## 6. What to do with a deviation

A measured deviation is a hypothesis, not a conclusion. The order that has
worked for this repository:

1. **Check the aspect ratio.** A mismatch at $q \approx 1$ is often a finite-size
   effect, not a phase transition.
2. **Check the depth.** Compare the layer with its neighbours. One outlier layer
   is a feature; a monotone trend of $\theta$ with depth is a mechanism.
3. **Check the context.** Re-measure at a larger $T$. An outlier that survives
   the change of $q$ is not a finite-size artefact.
4. **Only then name it.** A surviving outlier in the upper layers is the
   candidate for the attention sink; a bulk that is heavier than the law in
   the middle layers is the candidate for an organised code.

---

## Checklist of a healthy run

- Every layer's $D_{\text{KS}} < 0.05$.
- $\theta < \sqrt{q}$ in the lower layers.
- A small number of layers with $\theta > \sqrt{q}$ in the upper third.
- $D_{\text{eff}}$ decreasing with depth — a natural consequence of
  representation concentration, not a bug.
- The measured $W_2$ lying on the Tracy-Widom curve where it matters.

Anything outside that list is a measurement worth keeping: the
[neural laboratory](../neural-lab/index.md) publishes exactly such runs, with
the reports they came from.

---

## Where to go next

| Question | Page |
|----------|-------|
| How is the covariance built, and what exactly is measured? | [Methodology](methodology.md) |
| Which prompts and sampling parameters does the laboratory use? | [Presets](presets.md) |
| Can I measure a model of my own? | [The spectral bench](live-bench.md) |
| How do I reproduce the numbers? | [Verification](verification.md) |
| What happened on real trained models? | [Neural laboratory](../neural-lab/index.md) |
