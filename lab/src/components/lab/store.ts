import { create } from "zustand";
import {
  measureProbe,
  measureWishart,
  type Ensemble,
  type ProbeMeasure,
  type WishartMeasure,
} from "@/lib/rmt/engine";
import { freeConvolutionCurve, type FreeCurve } from "@/lib/rmt/free";
import { measureFormFactor, type FormFactorResult } from "@/lib/rmt/circular";
import type { Preset, Bench } from "@/lib/rmt/presets";

export type { Bench };

type LabState = {
  bench: Bench;
  n: number;
  q: number;
  sigma2: number;
  phi: number;
  phi2: number;
  ensemble: Ensemble;
  nu: number;
  seed: number;
  measure: WishartMeasure | null;
  dysonN: number;
  beta: 1 | 2 | 4;
  dysonRun: boolean;
  hnN: number;
  gamma: number;
  delta: number;
  mu: number;
  caputoBeta: number;
  thetaB: number;
  tokens: number;
  tempK: number;
  prompt: string;
  memoryChar: string;
  memoryGain: number;
  probeSeed: number;
  probe: ProbeMeasure | null;
  probeBusy: boolean;
  /* --- free convolution --- */
  freeQ: number;
  freeSigma2: number;
  freeLambda: number;
  freeCurve: FreeCurve | null;
  /* --- circular ensemble --- */
  circN: number;
  circSamples: number;
  circBeta: 1 | 2 | 4;
  circSeed: number;
  circForm: FormFactorResult | null;
  circBusy: boolean;
  patch: (partial: Partial<LabState>) => void;
  resample: () => void;
  recompute: () => void;
  runLocalProbe: (text?: string, source?: ProbeMeasure["source"]) => void;
  applyPreset: (preset: Preset) => void;
  computeFree: () => void;
  computeCircular: () => void;
};

const SPECTRAL_KEYS = ["n", "q", "sigma2", "phi", "phi2", "ensemble", "nu", "seed"] as const;
const FREE_KEYS = ["freeQ", "freeSigma2", "freeLambda"] as const;
const CIRC_KEYS = ["circN", "circSamples", "circBeta", "circSeed"] as const;

let frame = 0;
function scheduleWishart() {
  if (typeof requestAnimationFrame !== "function") {
    useLab.getState().recompute();
    return;
  }
  cancelAnimationFrame(frame);
  frame = requestAnimationFrame(() => useLab.getState().recompute());
}

let probeTimer: ReturnType<typeof setTimeout> | undefined;
let freeTimer: ReturnType<typeof setTimeout> | undefined;
let circTimer: ReturnType<typeof setTimeout> | undefined;

export const useLab = create<LabState>((set, get) => ({
  bench: "spectrum",
  n: 36,
  q: 0.4,
  sigma2: 1,
  phi: 1.6,
  phi2: 0,
  ensemble: "gaussian",
  nu: 5,
  seed: 11,
  measure: null,
  dysonN: 18,
  beta: 2,
  dysonRun: true,
  hnN: 42,
  gamma: 0.6,
  delta: 0,
  mu: 1.4,
  caputoBeta: 0.5,
  thetaB: 7.07,
  tokens: 96,
  tempK: 300,
  prompt:
    "Скрытые состояния языковой модели собирают в матрицу. Если в ней только случайные проекции, спектр ложится на закон Марченко–Пастура.",
  memoryChar: "а",
  memoryGain: 0,
  probeSeed: 7,
  probe: null,
  probeBusy: false,
  freeQ: 0.4,
  freeSigma2: 1,
  freeLambda: 1,
  freeCurve: null,
  circN: 24,
  circSamples: 16,
  circBeta: 2,
  circSeed: 5,
  circForm: null,
  circBusy: false,
  patch: (partial) => {
    set(partial);
    if (SPECTRAL_KEYS.some((key) => key in partial)) scheduleWishart();
    if (FREE_KEYS.some((key) => key in partial)) {
      clearTimeout(freeTimer);
      freeTimer = setTimeout(() => get().computeFree(), 90);
    }
    if (CIRC_KEYS.some((key) => key in partial)) {
      clearTimeout(circTimer);
      circTimer = setTimeout(() => get().computeCircular(), 90);
    }
    if (("memoryGain" in partial || "memoryChar" in partial) && get().probe) {
      clearTimeout(probeTimer);
      probeTimer = setTimeout(() => get().runLocalProbe(), 160);
    }
  },
  resample: () => {
    set({ seed: (get().seed + 1) % 100000 });
    scheduleWishart();
  },
  recompute: () => {
    const s = get();
    const measure = measureWishart({
      n: s.n,
      q: s.q,
      sigma2: s.sigma2,
      phi: s.phi,
      phi2: s.phi2,
      ensemble: s.ensemble,
      nu: s.nu,
      seed: s.seed,
    });
    set({ measure });
  },
  runLocalProbe: (text, source) => {
    const s = get();
    const body = (text ?? s.prompt).slice(0, 480);
    const params = {
      seed: s.probeSeed,
      memoryChar: (s.memoryChar || "а").slice(0, 1),
      memoryGain: s.memoryGain,
      source: source ?? "local",
    };
    set({ probeBusy: true, prompt: body });
    setTimeout(() => {
      const probe = measureProbe({ text: body, ...params });
      set({ probe, probeBusy: false });
    }, 30);
  },
  computeFree: () => {
    const s = get();
    const curve = freeConvolutionCurve(s.freeQ, s.freeSigma2, s.freeLambda, 240, 7);
    set({ freeCurve: curve });
  },
  computeCircular: () => {
    const s = get();
    set({ circBusy: true });
    // Let the spinner paint before the synchronous Haar sampling runs.
    setTimeout(() => {
      const form = measureFormFactor(s.circN, s.circSamples, s.circSeed, s.circBeta);
      set({ circForm: form, circBusy: false });
    }, 16);
  },
  applyPreset: (preset) => {
    set({
      bench: preset.bench,
      ...(preset.n != null ? { n: preset.n } : {}),
      ...(preset.q != null ? { q: preset.q } : {}),
      ...(preset.sigma2 != null ? { sigma2: preset.sigma2 } : {}),
      ...(preset.phi != null ? { phi: preset.phi } : {}),
      ...(preset.phi2 != null ? { phi2: preset.phi2 } : {}),
      ...(preset.ensemble != null ? { ensemble: preset.ensemble } : {}),
      ...(preset.nu != null ? { nu: preset.nu } : {}),
      ...(preset.dysonN != null ? { dysonN: preset.dysonN } : {}),
      ...(preset.beta != null ? { beta: preset.beta } : {}),
      ...(preset.hnN != null ? { hnN: preset.hnN } : {}),
      ...(preset.gamma != null ? { gamma: preset.gamma } : {}),
      ...(preset.delta != null ? { delta: preset.delta } : {}),
      ...(preset.mu != null ? { mu: preset.mu } : {}),
      ...(preset.caputoBeta != null ? { caputoBeta: preset.caputoBeta } : {}),
      ...(preset.thetaB != null ? { thetaB: preset.thetaB } : {}),
      ...(preset.tokens != null ? { tokens: preset.tokens } : {}),
      ...(preset.tempK != null ? { tempK: preset.tempK } : {}),
      ...(preset.prompt != null ? { prompt: preset.prompt } : {}),
      ...(preset.memoryChar != null ? { memoryChar: preset.memoryChar } : {}),
      ...(preset.memoryGain != null ? { memoryGain: preset.memoryGain } : {}),
      ...(preset.freeQ != null ? { freeQ: preset.freeQ } : {}),
      ...(preset.freeSigma2 != null ? { freeSigma2: preset.freeSigma2 } : {}),
      ...(preset.freeLambda != null ? { freeLambda: preset.freeLambda } : {}),
      ...(preset.circN != null ? { circN: preset.circN } : {}),
      ...(preset.circSamples != null ? { circSamples: preset.circSamples } : {}),
      ...(preset.circBeta != null ? { circBeta: preset.circBeta } : {}),
      ...(preset.circSeed != null ? { circSeed: preset.circSeed } : {}),
      dysonRun: true,
    });
    scheduleWishart();
    if (preset.bench === "probe") {
      setTimeout(() => get().runLocalProbe(preset.prompt), 30);
    }
    if (preset.bench === "free") {
      setTimeout(() => get().computeFree(), 30);
    }
    if (preset.bench === "circular") {
      setTimeout(() => get().computeCircular(), 30);
    }
  },
}));

// Switching to a bench that owns its own mathematics starts the computation:
// the convolution and the form factor are never pre-baked.
useLab.subscribe((state, prev) => {
  if (state.bench === prev.bench) return;
  if (state.bench === "free") state.computeFree();
  if (state.bench === "circular") state.computeCircular();
});
