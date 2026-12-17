# Live Laboratory

The RMT laboratory is a **static** single-page application that runs entirely in
the browser: it samples a real Wishart matrix, diagonalises it with the Jacobi
method, and plots the result against the closed-form Marchenko-Pastur density.
No server, no API keys, no telemetry.

<div align="center">

[Open the laboratory ->](https://wild8highlander.github.io/rmt-llm-research/lab/)

</div>

![The laboratory: the Marchenko-Pastur shell in cyan with the BBP outlier in amber, the histogram against the MP curve, and the live measurement ledger](assets/lab/lab-spectra.png)

<p align="center">

<img src="assets/lab/lab-free.png" width="49%" loading="lazy" alt="The convolution bench: the violet density of MP ⊞ Poisson over the cyan Marchenko-Pastur law">

<img src="assets/lab/lab-cue.png" width="49%" loading="lazy" alt="The circle bench: the measured spectral form factor of Haar-random unitaries">

</p>

## What each bench does

| Bench | What it computes | What you should see |
|-------|------------------|---------------------|
| **Spectrum** | Wishart sample, Jacobi eigenvalues, MP density and CDF | The histogram collapses onto the violet MP curve; KS stays small |
| **Transition** | The gap between the largest eigenvalue and the bulk edge across the (q, phi) plane | The amber ridge is the BBP transition line phi = sqrt(q) |
| **Convolution** | The free convolution MP ⊞ free-Poisson, inverted through the R-transform | The mass stays 1, the mean stays sigma^2 + lambda, and the peak slides to the right of the MP peak |
| **Circle** | The spectral form factor of Haar-random unitaries, measured on the matrix | The measured curve is a ramp from 0 to the plateau at tau = 1 |
| **Dyson** | Dyson-Brownian-Muller dynamics, beta = 1/2/4 | Live eigenvalues repelling each other - the integrator is not a canned curve |
| **Skin** | Hatano-Nelson spectrum, periodic vs open chain | The winding number of h(k) around the origin, delta pushing 0 out of the ellipse |
| **Memory** | Caputo fractional collapse time, N_crit, Landauer cost | Mean collapse time scales as mu^(-1/beta): doubling the RLHF drift quadruples the collapse rate |
| **Neural probe** | A small transformer, run locally on your text | The activation spectrum of the network on your own input |

## The two new benches

### Convolution: MP ⊞ Poisson

The classical Marchenko-Pastur law *is* a free convolution - the law of a
Gaussian eigenvalue added to a free-Poisson (Marchenko-Poisson) variable. The
laboratory inverts it numerically:

- R-transform of the MP law: R_MP(w) = sigma^2 / (1 - q w)
- R-transform of the free Poisson law: R_P(w) = lambda / (1 - lambda w)
- The sum R_MP + R_P is inverted by the subordination equation
  G(z) = G_MP(z - R_P(G(z))), solved by fixed-point iteration
- The density is rho(x) = -Im G(x + i0) / pi

The ledger checks the two identities that must hold: the total mass is 1 and
the mean is sigma^2 + lambda, because free cumulants add.

### Circle: the form factor of the circular ensembles

Each sample is a Haar-random unitary built by modified Gram-Schmidt from a
complex Gaussian matrix, and the form factor is computed from the matrix
itself:

```text
K(k) = |Tr(H^k)|^2 / N
```

Averaged over the samples, the curve is the universal ramp-to-plateau shape
K(tau) = min(tau, 1) - linear up to tau = 1, then flat. The repository's own
beta-dependent approximation is drawn next to it for comparison: it is
discontinuous at tau = 1 and therefore falls below the measured plateau. The
unbroken reference curve now lives in the Python package as
`circular_form_factor_ramp`.

## Sharing a frame

The address bar mirrors the bench: the selected bench, every slider, the seed
and the free/circular parameters are encoded into the query string. Two
consequences:

- **Deep links.** Open a URL and the laboratory restores exactly that state.
- **Sharing.** The "Скопировать ссылку" button (or the `c` key) puts the
  current state on the clipboard, so a colleague opens the same picture.

Keys `1`…`8` switch between the benches in the order of the table above.

## Why it is on this site

The documentation pages describe the mathematics. The laboratory **runs** it:
every curve is evaluated from the same formulas that `src/rmt_llm/` implements
in Python, and the ledger under the controls prints the measured value, the
theoretical value and the relative error between them.

Three details worth knowing:

- The supercritical branch uses the **classical, continuous** BBP formula
  lambda_max = sigma^2 (1 + phi)(1 + q/phi), which equals the bulk edge at the
  threshold. The repository's `bbp_lambda_max` is reported side by side as a
  comparison ledger - it is discontinuous at phi = sqrt(q).
- The free convolution and the form factor are computed from first principles
  in TypeScript (R-transform inversion, modified Gram-Schmidt, repeated matrix
  products), not interpolated from a table.
- The engine runs a self-check on every load (Jacobi on a 2x2 matrix, the MP
  integral, BBP continuity) and prints the result under the ledger.

## How it is drawn

The viewport is a WebGL scene with a cinematic layer on top: a studio
environment built from light cards (no HDRI download), bloom on the emissive
materials, a subtle chromatic aberration, film grain, a vignette, ACES tone
mapping and SMAA. The camera flies between the benches along an eased arc
instead of cutting, and every animation is disabled when the operating system
asks for reduced motion.

## Build it locally

```bash
cd lab
npm install
npm run dev        # http://localhost:5173
npm run build      # static bundle in lab/dist
```

Source: [`lab/`](https://github.com/wild8highlander/rmt-llm-research/tree/main/lab).
