# 🧪 RMT Laboratory — the live bench

The static single-page application behind
**[the live laboratory](https://wild8highlander.github.io/rmt-llm-research/lab/live/)**.

It runs entirely in the browser: a real Wishart matrix is sampled, diagonalised
with the Jacobi method and compared against the closed-form Marchenko-Pastur
density. The free convolution is inverted through the R-transform, the form
factor is measured on Haar-random unitaries, and the Dyson particles are
integrated live. No server, no API keys, no telemetry — the bundle is plain
HTML, CSS and JavaScript.

| Bench | What it computes |
|-------|------------------|
| **Spectrum** | Wishart sample, Jacobi eigenvalues, MP density and CDF |
| **Transition** | The BBP gap surface over the (q, phi) plane |
| **Convolution** | MP ⊞ free-Poisson through the R-transform and the subordination equation |
| **Circle** | The spectral form factor of Haar-random unitaries, ramp-to-plateau |
| **Dyson** | Live Dyson-Brownian-Muller dynamics, beta = 1 / 2 / 4 |
| **Skin** | Hatano-Nelson spectrum and the winding number of h(k) |
| **Memory** | Caputo collapse time, N_crit, Landauer cost |
| **Neural probe** | A small transformer run locally on your own text |

## Build

```bash
npm install
npm run dev        # http://localhost:5173
npm run build      # static bundle in dist/
npm run typecheck  # tsc --noEmit
```

The bundle is published with the documentation site: the Pages workflow builds
this app and copies dist/ to the lab/ folder of the site.

## Layout

| Path | What it is |
|------|------------|
| [`src/lib/rmt/engine.ts`](src/lib/rmt/engine.ts) | The mathematics: MP, BBP, Tracy-Widom, Dyson, Hatano-Nelson, Caputo, the neural probe |
| [`src/lib/rmt/free.ts`](src/lib/rmt/free.ts) | The free convolution: R-transforms, the subordination equation, the density |
| [`src/lib/rmt/circular.ts`](src/lib/rmt/circular.ts) | Haar-random unitaries, modified Gram-Schmidt, the spectral form factor |
| [`src/lib/rmt/presets.ts`](src/lib/rmt/presets.ts) | Saved scenarios for each bench and the shared bench registry |
| [`src/lib/rmt/palette.ts`](src/lib/rmt/palette.ts) | Brand inks shared with the 3D viewport |
| [`src/lib/share.ts`](src/lib/share.ts) | The deep-link codec: bench state in and out of the query string |
| [`src/components/lab/store.ts`](src/components/lab/store.ts) | Zustand state and the recompute cycle |
| [`src/components/lab/stage.tsx`](src/components/lab/stage.tsx) | The 3D viewport (react-three-fiber) with the cinematic layer |
| [`src/components/lab/chart.tsx`](src/components/lab/chart.tsx) | The 2D chart (recharts) |
| [`src/components/lab/panels.tsx`](src/components/lab/panels.tsx) | Controls, presets and the measurement ledger |
| [`src/App.tsx`](src/App.tsx) | Page shell, deep links, keyboard shortcuts and the dashboard grid |

## Deep links

The whole bench state lives in the query string: the bench, every slider, the
seed and the free/circular parameters. The address bar is kept in sync while
you explore, so any state can be shared as a link and restored exactly.

| Key | Action |
|-----|--------|
| `1`…`8` | Switch bench |
| `c` | Copy the link to the current state |

## Relationship to the Python package

The formulas are a TypeScript port of
[`src/rmt_llm/`](../src/rmt_llm/README.md) — the same Marchenko-Pastur
density, the same classical continuous BBP branch, the same Tracy-Widom
moments, and the same ramp-to-plateau reference curve
(`circular_form_factor_ramp`) for the circular ensembles. The ledger under
the controls prints the measured value, the theoretical value and the relative
error, so the two implementations can be compared directly.

---

<sub>Part of <a href="https://github.com/wild8highlander/rmt-llm-research">rmt-llm-research</a> · <a href="../docs/lab.md">documentation</a></sub>
