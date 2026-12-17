# The spectral bench

<div align="center">

[Open the bench ->](https://wild8highlander.github.io/rmt-llm-research/lab/live/)

</div>

The [landing page](index.md) measures a real pretrained transformer through
ONNX Runtime Web. The **spectral bench** is the other half of the
laboratory: eight RMT workbenches that run the mathematics of this
repository directly in the browser, with no model and no server.

<div align="center">

<img src="../../assets/lab/lab-spectra.png" width="100%" loading="lazy" alt="The spectral bench: the Marchenko-Pastur shell in cyan with the BBP outlier in amber, the histogram against the MP curve, and the measurement ledger">

</div>

## The eight benches

| Bench | What it computes | What you should see |
|-------|------------------|---------------------|
| **Spectrum** | Wishart sample, Jacobi eigenvalues, MP density and CDF | The histogram collapses onto the violet MP curve; KS stays small |
| **Transition** | The gap between the largest eigenvalue and the bulk edge across the (q, phi) plane | The amber ridge is the BBP transition line phi = sqrt(q) |
| **Convolution** | The free convolution MP ⊞ free-Poisson, inverted through the R-transform | The mass stays 1, the mean stays sigma^2 + lambda, and the peak slides to the right of the MP peak |
| **Circle** | The spectral form factor of Haar-random unitaries, measured on the matrix | The measured curve is a ramp from 0 to the plateau at tau = 1 |
| **Dyson** | Dyson-Brownian-Muller dynamics, beta = 1/2/4 | Live eigenvalues repelling each other - the integrator is not a canned curve |
| **Skin** | Hatano-Nelson spectrum, periodic vs open chain | The winding number of h(k) around the origin, delta pushing 0 out of the ellipse |
| **Memory** | Caputo fractional collapse time, N_crit, Landauer cost | Mean collapse time scales as mu^(-1/beta) |
| **Neural probe** | A small transformer, run locally on your text | The activation spectrum of the network on your own input |

Every bench has a measurement ledger: the observed value, the theoretical
value, and the error between them.

## Sharing a frame

The address bar mirrors the bench: the selected bench, every slider, the seed
and the free/circular parameters are encoded into the query string. Open a URL
and the bench restores exactly that state; the *Скопировать ссылку* button (or
the `c` key) puts it on the clipboard. Keys `1`…`8` switch between the
benches.

## How it is drawn

The viewport is a WebGL scene with a cinematic layer on top: a studio
environment built from light cards (no HDRI download), bloom on the emissive
materials, chromatic aberration, film grain, a vignette, ACES tone mapping and
SMAA. The camera flies between the benches along an eased arc instead of
cutting, and every animation is disabled when the operating system asks for
reduced motion.

## Build it locally

```bash
cd lab
npm ci
npm run dev        # http://localhost:5173
npm run build      # static bundle in lab/dist
```

Source: [`lab/`](https://github.com/wild8highlander/rmt-llm-research/tree/main/lab).
