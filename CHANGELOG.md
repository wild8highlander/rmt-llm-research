# Changelog

All notable changes to this repository are documented here.
Format loosely follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions match `pyproject.toml`. Early history lives in the git log.

## [Unreleased]

### Fixed
- **BBP transition corrected to the classical, continuous branch.**
  `bbp_lambda_max(theta, q, sigma2)` now returns
  σ²(1 + φ)(1 + q/φ) with φ = θ/σ² above the threshold, which is exactly the
  MP bulk edge λ₊ at θ_c = σ²√q. The previous branch σ²(1 + θ²/q) jumped
  discontinuously at the threshold — at q = 0.5 it predicted λ_max = 2.0 while
  the bulk edge is 2.914, i.e. a "detected" spike sitting inside the bulk.
  The old branch is kept as `bbp_lambda_max_legacy` for comparison and for
  reproducing pre-fix figures. `bbp_critical_theta` and
  `bbp_is_supercritical` accept an optional `sigma2`; the unit-variance
  behaviour (θ_c = √q) is unchanged.
- `bbp_sample` now builds Σ = σ²I + θvvᵀ (spike amplitude θ), matching the
  parametrisation the formula predicts. Before the fix the sampler scaled the
  spike as θ²/T, so sample and theory disagreed by orders of magnitude.
- Docs: the quickstart tutorial imported the non-existent
  `bbp_is_spiked` and called `bbp_lambda_max(..., sigma=...)`; both are
  fixed and the printed λ_max now matches the code.
- The docstring of `rmt_llm.circular_ensembles.form_factor` announced a
  universal large-N limit that the package's own beta-dependent curve does
  not deliver - it is discontinuous at tau = 1. The docstring now describes
  the measured ramp-to-plateau curve and points to
  `circular_form_factor_ramp`.
- README: broken `Graphic/` image paths for the RCDA animations
  (`Graphics/`), and the test counts (461 collected / 487 with the
  `[bench]` extra) now match what pytest actually reports.


### Added
- **Live laboratory: two new benches.** The static SPA in `lab/` now runs
  eight benches. *Convolution* inverts the free convolution MP ⊞ free-Poisson
  through the R-transform (R_MP = sigma^2/(1 - q w), R_P = lambda/(1 - lambda w))
  and the subordination equation, so the ledger can check the two identities
  that must hold: unit mass and mean sigma^2 + lambda. *Circle* measures the
  spectral form factor of Haar-random unitaries - the matrix is built by
  modified Gram-Schmidt from a complex Gaussian and K(k) = |Tr(H^k)|^2/N is
  computed from repeated matrix products, never from a table.
- `circular_form_factor_ramp(tau)` in `rmt_llm.circular_ensembles` - the
  universal ramp-to-plateau curve K(tau) = min(tau, 1) of the circular
  ensembles, with tests that the measured Haar form factor follows it and
  that the package's own beta-dependent approximation is discontinuous at
  tau = 1.
- **Deep links for the laboratory.** The bench, every slider, the seed and the
  free/circular parameters are encoded into the query string; the address bar
  follows the session, the *Скопировать ссылку* button puts the current state
  on the clipboard, and the keys 1...8 switch benches.
- The laboratory viewport gained a cinematic layer: a studio environment built
  from light cards (no HDRI download), bloom on emissive materials, chromatic
  aberration, film grain, vignette, ACES tone mapping, SMAA, and an eased
  camera flight between benches. Everything is disabled under
  `prefers-reduced-motion`.
- `rmt-llm-verify` CLI is back and wired to the NumPy core:
  `cli.py` + `__main__.py` implement `info`, `verify`, `mp`, `bbp`, `tw`,
  `nhse`, `spacing`. `verify` is a self-check gate used by CI.
- `__version__` exported from `rmt_llm` (kept in sync with `pyproject.toml`).
- `.github/workflows/cli-doctor.yml` — the self-healing bot workflow:
  runs the CLI gate and the markdown link check on schedule, opens an issue
  with diagnostics on failure, and labels them `ci:cli` / `ci:links`.
- Root community files: `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`,
  `CHANGELOG.md`.
- Animated README banner `assets/charts/bbp_transition_live.gif` — the
  BBP phase transition rendered by the package itself
  (`mp_sample`, `mp_density`, `bbp_lambda_max`); reproducible via
  `python scripts/gen_banner_gif.py`.
- `AUDIT.md` — reference repository audit: code inventory by language,
  CLI entry points, dependency manifests, documentation map, link health,
  hygiene findings.
- `CODE.md` — code deep-read companion: three full module samples
  (Marchenko-Pastur, BBP transition, Tracy-Widom) with mathematical basis,
  verified usage outputs and the test/artifact chain; concise cards for
  the remaining core modules.

### Fixed
- 41 broken relative links across `README.md`, `assets/`, `docs/` and
  `laboratory/` after the `monographs/` and `papers/` trees moved to
  `docs/`.
- Missing READMEs added for `neural_lab/MNN-Pocket-0.3B` (Code / Docs /
  Graphic / Model ZIP), `neural_lab/stages/*`, `neural_lab/h1_weights`,
  `formal_proof/{experiments,rmt_fp,assets}`, monograph chapter folders,
  `laboratory/webapp/{src,server}`, `laboratory/results/*` and other
  directories listed in the cleanup report.

### Notes
- `CONTRIBUTING.md` and `CODE_OF_CONDUCT.md` were referenced by the root
  README before they existed in the repository; the files are now real.
