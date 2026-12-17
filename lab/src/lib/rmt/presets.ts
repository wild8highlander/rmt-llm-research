import type { Ensemble } from "@/lib/rmt/engine";

export type Bench = "spectrum" | "bbp" | "dyson" | "nhse" | "thermo" | "probe" | "free" | "circular";

export type Preset = {
  id: string;
  name: string;
  blurb: string;
  bench: Bench;
  n?: number;
  q?: number;
  sigma2?: number;
  phi?: number;
  phi2?: number;
  ensemble?: Ensemble;
  nu?: number;
  dysonN?: number;
  beta?: 1 | 2 | 4;
  hnN?: number;
  gamma?: number;
  delta?: number;
  mu?: number;
  caputoBeta?: number;
  thetaB?: number;
  tokens?: number;
  tempK?: number;
  prompt?: string;
  memoryChar?: string;
  memoryGain?: number;
  freeQ?: number;
  freeSigma2?: number;
  freeLambda?: number;
  circN?: number;
  circSamples?: number;
  circBeta?: 1 | 2 | 4;
  circSeed?: number;
};

export const PRESETS: Preset[] = [
  {
    id: "null",
    name: "Нуль МП",
    blurb: "Гауссов шум, спайка нет",
    bench: "spectrum",
    n: 36,
    q: 0.45,
    phi: 0,
    phi2: 0,
    ensemble: "gaussian",
    sigma2: 1,
  },
  {
    id: "edge",
    name: "Порог BBP",
    blurb: "ϕ = √q, выброс ещё в объёме",
    bench: "bbp",
    n: 40,
    q: 0.36,
    phi: Math.sqrt(0.36),
    phi2: 0,
    ensemble: "gaussian",
  },
  {
    id: "fact",
    name: "Факт вышел",
    blurb: "ϕ > √q, теория около 3.6",
    bench: "spectrum",
    n: 40,
    q: 0.32,
    phi: 1.7,
    phi2: 0,
    ensemble: "gaussian",
  },
  {
    id: "buried",
    name: "Сигнал спрятан",
    blurb: "Заметный ϕ, но ниже √q",
    bench: "bbp",
    q: 0.5,
    phi: 0.28,
    phi2: 0,
    n: 36,
  },
  {
    id: "two",
    name: "Два факта",
    blurb: "Ортогональные спайки ϕ и ϕ₂",
    bench: "spectrum",
    q: 0.28,
    phi: 2.1,
    phi2: 1.05,
    n: 36,
  },
  {
    id: "heavy",
    name: "Хвосты Стьюдента",
    blurb: "ν = 4, дисперсия всё ещё 1",
    bench: "spectrum",
    ensemble: "student",
    nu: 4,
    phi: 0,
    phi2: 0,
    q: 0.4,
    n: 36,
  },
  {
    id: "long",
    name: "Длинный контекст",
    blurb: "Малое q, узкий объём",
    bench: "spectrum",
    q: 0.12,
    phi: 0.9,
    phi2: 0,
    n: 28,
  },
  {
    id: "square",
    name: "Почти квадрат",
    blurb: "q → 1, объём до нуля",
    bench: "spectrum",
    q: 0.9,
    phi: 0,
    phi2: 0,
    n: 32,
  },
  {
    id: "plasma",
    name: "Плазма Дайсона",
    blurb: "β = 2, логарифмическое отталкивание",
    bench: "dyson",
    dysonN: 18,
    beta: 2,
  },
  {
    id: "goe",
    name: "GOE, β = 1",
    blurb: "Слабее отталкивание",
    bench: "dyson",
    dysonN: 16,
    beta: 1,
  },
  {
    id: "skin",
    name: "Кольцо HN",
    blurb: "Периодика — эллипс, обмотка 1",
    bench: "nhse",
    hnN: 48,
    gamma: 0.55,
    delta: 0,
  },
  {
    id: "unwind",
    name: "Обмотка 0",
    blurb: "Сдвиг δ выталкивает 0 из эллипса",
    bench: "nhse",
    hnN: 48,
    gamma: 0.35,
    delta: 3.1,
  },
  {
    id: "rlhf",
    name: "Ловушка RLHF",
    blurb: "β = 0.5, время ~ μ⁻²",
    bench: "thermo",
    mu: 2,
    caputoBeta: 0.5,
    tokens: 80,
    thetaB: 7.07,
  },
  {
    id: "ncrit",
    name: "Окно N_crit",
    blurb: "Оценка репозитория ≈ 114.5",
    bench: "thermo",
    tokens: 115,
    thetaB: 7.07,
    mu: 1,
    caputoBeta: 0.5,
  },
  {
    id: "prose",
    name: "Зонд: текст",
    blurb: "Связный абзац, память выключена",
    bench: "probe",
    prompt:
      "Скрытые состояния языковой модели собирают в матрицу. Если в ней только случайные проекции, спектр ложится на закон Марченко–Пастура. Структурный факт отрывает одно собственное число от объёма.",
    memoryChar: "а",
    memoryGain: 0,
  },
  {
    id: "echo",
    name: "Зонд: повтор",
    blurb: "Один символ. Ранг активаций падает",
    bench: "probe",
    prompt: "а".repeat(160),
    memoryChar: "а",
    memoryGain: 2.8,
  },
  {
    id: "free-classic",
    name: "Классическая свёртка",
    blurb: "МП ⊞ Пуассон(1) — опорная кривая",
    bench: "free",
    freeQ: 0.4,
    freeSigma2: 1,
    freeLambda: 1,
  },
  {
    id: "free-narrow",
    name: "Узкий объём",
    blurb: "Малый q: объём сжимается в иглу",
    bench: "free",
    freeQ: 0.14,
    freeSigma2: 1,
    freeLambda: 1,
  },
  {
    id: "free-strong",
    name: "Сильный Пуассон",
    blurb: "λ = 3: правый хвост вытягивается",
    bench: "free",
    freeQ: 0.4,
    freeSigma2: 1,
    freeLambda: 3,
  },
  {
    id: "free-pure",
    name: "Почти чистый Пуассон",
    blurb: "q → 0: остаётся закон Пуассона",
    bench: "free",
    freeQ: 0.05,
    freeSigma2: 1,
    freeLambda: 2,
  },
  {
    id: "circ-cue",
    name: "CUE: 24 × 16",
    blurb: "Унитарная матрица Хэра",
    bench: "circular",
    circN: 24,
    circSamples: 16,
    circBeta: 2,
    circSeed: 5,
  },
  {
    id: "circ-large",
    name: "CUE: 40 × 12",
    blurb: "Крупнее матрица, меньше выборок",
    bench: "circular",
    circN: 40,
    circSamples: 12,
    circBeta: 2,
    circSeed: 11,
  },
  {
    id: "circ-many",
    name: "Много выборок",
    blurb: "n = 16, 48 матриц — гладкий рамп",
    bench: "circular",
    circN: 16,
    circSamples: 48,
    circBeta: 2,
    circSeed: 23,
  },
  {
    id: "circ-goe",
    name: "GOE, β = 1",
    blurb: "Вещественный ортогональный ансамбль",
    bench: "circular",
    circN: 24,
    circSamples: 16,
    circBeta: 1,
    circSeed: 5,
  },
  {
    id: "circ-gse",
    name: "GSE, β = 4",
    blurb: "Самодвойственный кватернионный ансамбль",
    bench: "circular",
    circN: 24,
    circSamples: 16,
    circBeta: 4,
    circSeed: 5,
  },
];

export type BenchInfo = { id: Bench; name: string; hint: string };

/**
 * The bench order shared by the selector, the keyboard shortcuts and the
 * deep links — the digit keys 1…8 walk through this list.
 */
export const BENCH_LIST: BenchInfo[] = [
  { id: "spectrum", name: "Спектр", hint: "Выборка Вишарта и закон МП" },
  { id: "bbp", name: "Переход", hint: "Поверхность зазора BBP" },
  { id: "free", name: "Свёртка", hint: "МП ⊞ Пуассон" },
  { id: "circular", name: "Круг", hint: "Форма-фактор ансамбля" },
  { id: "dyson", name: "Дайсон", hint: "Живые собственные числа" },
  { id: "nhse", name: "Кожа", hint: "Цепочка Хатано–Нельсона" },
  { id: "thermo", name: "Память", hint: "Капуто, N_crit, Ландауэр" },
  { id: "probe", name: "Нейрозонд", hint: "Спектр маленькой сети" },
];
