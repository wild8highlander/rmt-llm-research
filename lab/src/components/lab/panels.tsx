import { useEffect, useRef, useState } from "react";
import {
  bbpLambda,
  caputoCollapse,
  hatanoWinding,
  landauerJoules,
  mpBounds,
  nCrit,
  repoBbpLambda,
  repoWinding,
  selfTest,
  tracyWidomF2,
} from "@/lib/rmt/engine";
import { formFactorCost } from "@/lib/rmt/circular";
import { BENCH_LIST, PRESETS } from "@/lib/rmt/presets";
import { useLab, type Bench } from "@/components/lab/store";



function fmt(n: number, digits = 3): string {
  if (!Number.isFinite(n)) return "—";
  const a = Math.abs(n);
  if (a !== 0 && (a < 0.001 || a >= 10000)) return n.toExponential(2);
  return n.toFixed(digits);
}

type Metric = {
  k: string;
  v: string;
  n?: number;
  digits?: number;
  prefix?: string;
  suffix?: string;
  tone?: "cyan" | "amber" | "violet";
};

function toneClass(tone?: Metric["tone"]): string {
  if (tone === "amber") return "text-amber";
  if (tone === "violet") return "text-violet";
  if (tone === "cyan") return "text-cyan";
  return "text-ink";
}

export function Panels() {
  const bench = useLab((s) => s.bench);
  return (
    <div className="flex flex-col gap-5">
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
        {BENCH_LIST.map((item) => (
          <button
            key={item.id}
            type="button"
            onClick={() => useLab.getState().patch({ bench: item.id })}
            className={`min-h-11 rounded-lab border px-3 py-2 text-left ${
              bench === item.id ? "border-cyan bg-panel-2 text-ink" : "border-line bg-panel text-muted"
            }`}
          >
            <span className="block text-sm font-medium">{item.name}</span>
            <span className="block text-xs leading-snug">{item.hint}</span>
          </button>
        ))}
      </div>
      <PresetRow />
      {bench === "probe" ? <ProbePanel /> : null}
      {bench === "free" ? <FreePanel /> : null}
      {bench === "circular" ? <CircularPanel /> : null}
      {bench === "dyson" ? <DysonPanel /> : null}
      {bench === "nhse" ? <NhsePanel /> : null}
      {bench === "thermo" ? <ThermoPanel /> : null}
      {bench === "spectrum" || bench === "bbp" ? <WishartPanel /> : null}
      <Ledger />
    </div>
  );
}

function PresetRow() {
  const bench = useLab((s) => s.bench);
  const items = PRESETS.filter((item) => item.bench === bench);
  if (items.length === 0) return null;
  return (
    <div className="grid grid-cols-2 gap-2">
      {items.map((item) => (
        <button
          key={item.id}
          type="button"
          onClick={() => useLab.getState().applyPreset(item)}
          className="min-h-11 rounded-lab border border-line bg-panel px-3 py-2 text-left hover:border-cyan"
        >
          <span className="block text-sm font-medium text-ink">{item.name}</span>
          <span className="mt-0.5 block text-xs leading-snug text-muted">{item.blurb}</span>
        </button>
      ))}
    </div>
  );
}

function SliderField({
  label,
  value,
  min,
  max,
  step,
  digits = 2,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  digits?: number;
  onChange: (value: number) => void;
}) {
  return (
    <label className="grid gap-1">
      <span className="flex items-baseline justify-between gap-3 text-sm">
        <span className="text-ink">{label}</span>
        <span className="font-mono text-sm text-cyan tabular-nums">{fmt(value, digits)}</span>
      </span>
      <input
        className="lab-range"
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
      />
    </label>
  );
}

function WishartPanel() {
  const s = useLab();
  const patch = useLab((st) => st.patch);
  return (
    <div className="grid gap-3">
      <SliderField label="Размер N" value={s.n} min={16} max={52} step={2} digits={0} onChange={(n) => patch({ n })} />
      <SliderField label="Аспект q = N/T" value={s.q} min={0.08} max={0.96} step={0.01} onChange={(q) => patch({ q })} />
      <SliderField label="Дисперсия σ²" value={s.sigma2} min={0.4} max={2} step={0.05} onChange={(sigma2) => patch({ sigma2 })} />
      <SliderField label="Спайк ϕ" value={s.phi} min={0} max={3.2} step={0.02} onChange={(phi) => patch({ phi })} />
      <SliderField label="Второй спайк ϕ₂" value={s.phi2} min={0} max={3.2} step={0.02} onChange={(phi2) => patch({ phi2 })} />
      {s.ensemble === "student" ? (
        <SliderField label="Степени свободы ν" value={s.nu} min={2.5} max={12} step={0.1} onChange={(nu) => patch({ nu })} />
      ) : null}
      <div className="flex flex-wrap gap-2">
        <button
          type="button"
          className={`min-h-11 rounded-full border px-3 text-sm ${s.ensemble === "gaussian" ? "border-cyan text-ink" : "border-line text-muted"}`}
          onClick={() => patch({ ensemble: "gaussian" })}
        >
          Гаусс
        </button>
        <button
          type="button"
          className={`min-h-11 rounded-full border px-3 text-sm ${s.ensemble === "student" ? "border-cyan text-ink" : "border-line text-muted"}`}
          onClick={() => patch({ ensemble: "student" })}
        >
          Стьюдент
        </button>
        <button type="button" className="min-h-11 rounded-full border border-line px-3 text-sm text-ink" onClick={() => useLab.getState().resample()}>
          Новая матрица
        </button>
      </div>
    </div>
  );
}

function FreePanel() {
  const s = useLab();
  const patch = useLab((st) => st.patch);
  return (
    <div className="grid gap-3">
      <SliderField label="Аспект q" value={s.freeQ} min={0.05} max={0.9} step={0.01} onChange={(freeQ) => patch({ freeQ })} />
      <SliderField label="Дисперсия σ²" value={s.freeSigma2} min={0.4} max={2} step={0.05} onChange={(freeSigma2) => patch({ freeSigma2 })} />
      <SliderField label="Интенсивность Пуассона λ" value={s.freeLambda} min={0.1} max={4} step={0.05} onChange={(freeLambda) => patch({ freeLambda })} />
      <p className="text-xs leading-relaxed text-muted">
        Свёртка считается через R-преобразование: R_МП = σ²/(1 − q·w), R_Пуассон = λ/(1 − λ·w),
        их сумма обращается уравнением подчинения. Плотность — ρ(x) = −Im G(x + i0)/π.
      </p>
    </div>
  );
}

function CircularPanel() {
  const n = useLab((s) => s.circN);
  const samples = useLab((s) => s.circSamples);
  const beta = useLab((s) => s.circBeta);
  const busy = useLab((s) => s.circBusy);
  const patch = useLab((s) => s.patch);
  return (
    <div className="grid gap-3">
      <SliderField label="Размер матрицы n" value={n} min={8} max={48} step={2} digits={0} onChange={(circN) => patch({ circN })} />
      <SliderField label="Число выборок" value={samples} min={4} max={64} step={2} digits={0} onChange={(circSamples) => patch({ circSamples })} />
      <div className="flex flex-wrap gap-2">
        {([1, 2, 4] as const).map((value) => (
          <button
            key={value}
            type="button"
            onClick={() => patch({ circBeta: value })}
            className={"min-h-11 rounded-full border px-3 text-sm " + (beta === value ? "border-amber text-ink" : "border-line text-muted")}
          >
            β = {value}
          </button>
        ))}
        <button
          type="button"
          onClick={() => patch({ circSeed: (useLab.getState().circSeed + 17) % 100000 })}
          className="min-h-11 rounded-full border border-line px-3 text-sm text-ink"
        >
          Другая матрица
        </button>
      </div>
      <p className="text-xs leading-relaxed text-muted">
        {busy
          ? "Считаю унитарные матрицы Хэра…"
          : "Каждая выборка — унитарная матрица, собранная методом Грама–Шмидта из комплексной гауссовой матрицы. K(k) = |Tr(Hᵏ)|²/N считается из самой матрицы."}
      </p>
    </div>
  );
}

function DysonPanel() {
  const n = useLab((s) => s.dysonN);
  const beta = useLab((s) => s.beta);
  const running = useLab((s) => s.dysonRun);
  const patch = useLab((s) => s.patch);
  return (
    <div className="grid gap-3">
      <SliderField label="Число частиц" value={n} min={8} max={28} step={1} digits={0} onChange={(dysonN) => patch({ dysonN })} />
      <div className="flex flex-wrap gap-2">
        {([1, 2, 4] as const).map((value) => (
          <button
            key={value}
            type="button"
            onClick={() => patch({ beta: value })}
            className={`min-h-11 rounded-full border px-3 text-sm ${beta === value ? "border-amber text-ink" : "border-line text-muted"}`}
          >
            β = {value}
          </button>
        ))}
        <button type="button" className="min-h-11 rounded-full border border-line px-3 text-sm text-ink" onClick={() => patch({ dysonRun: !running })}>
          {running ? "Пауза" : "Пустить"}
        </button>
      </div>
      <p className="text-xs leading-relaxed text-muted">
        β = 1, 2, 4 — индексы Дайсона для GOE, GUE и GSE. Интегратор — Эйлер–Маруяма с мягким ядром. Это тот самый физический движок стенда: частицы не нарисованы заранее.
      </p>
    </div>
  );
}

function NhsePanel() {
  const s = useLab();
  const patch = useLab((st) => st.patch);
  const w = hatanoWinding(s.gamma, s.delta);
  return (
    <div className="grid gap-3">
      <SliderField label="Узлов N" value={s.hnN} min={16} max={80} step={1} digits={0} onChange={(hnN) => patch({ hnN })} />
      <SliderField label="Неэрмитовость γ" value={s.gamma} min={0} max={1.2} step={0.01} onChange={(gamma) => patch({ gamma })} />
      <SliderField label="Сдвиг δ" value={s.delta} min={-4} max={4} step={0.05} onChange={(delta) => patch({ delta })} />
      <p className="text-sm text-ink">
        Обмотка, посчитанная по аргументу: <span className="font-mono text-violet">{w}</span>
      </p>
    </div>
  );
}

function ThermoPanel() {
  const s = useLab();
  const patch = useLab((st) => st.patch);
  return (
    <div className="grid gap-3">
      <SliderField label="Дрейф RLHF μ" value={s.mu} min={0.35} max={3.2} step={0.05} onChange={(mu) => patch({ mu })} />
      <SliderField label="Память β" value={s.caputoBeta} min={0.2} max={0.9} step={0.01} onChange={(caputoBeta) => patch({ caputoBeta })} />
      <SliderField label="Угол θ_b, градусы" value={s.thetaB} min={3} max={15} step={0.01} digits={2} onChange={(thetaB) => patch({ thetaB })} />
      <SliderField label="Токенов в окне" value={s.tokens} min={8} max={400} step={1} digits={0} onChange={(tokens) => patch({ tokens })} />
      <SliderField label="Температура, K" value={s.tempK} min={1} max={400} step={1} digits={0} onChange={(tempK) => patch({ tempK })} />
    </div>
  );
}

function ProbePanel() {
  const prompt = useLab((s) => s.prompt);
  const memoryChar = useLab((s) => s.memoryChar);
  const memoryGain = useLab((s) => s.memoryGain);
  const busy = useLab((s) => s.probeBusy);
  const probe = useLab((s) => s.probe);
  const patch = useLab((s) => s.patch);

  return (
    <div className="grid gap-3">
      <label className="grid gap-1 text-sm text-ink">
        Текст на вход сети
        <textarea
          value={prompt}
          onChange={(event) => patch({ prompt: event.target.value.slice(0, 480) })}
          rows={5}
          className="w-full resize-y rounded-lab border border-line bg-bg px-3 py-2 text-sm leading-relaxed text-ink outline-none focus:border-cyan"
        />
      </label>
      <label className="grid gap-1 text-sm text-ink">
        Символ памяти
        <input
          value={memoryChar}
          maxLength={1}
          onChange={(event) => patch({ memoryChar: event.target.value.slice(-1) || "а" })}
          className="h-11 w-16 rounded-lab border border-line bg-bg px-3 text-center font-mono text-ink outline-none focus:border-cyan"
        />
      </label>
      <SliderField label="Усиление эмбеддинга" value={memoryGain} min={0} max={4} step={0.05} onChange={(value) => patch({ memoryGain: value })} />
      <div className="flex flex-wrap gap-2">
        <button
          type="button"
          disabled={busy}
          onClick={() => useLab.getState().runLocalProbe(undefined, "local")}
          className="min-h-11 rounded-full bg-cyan px-4 text-sm font-medium text-bg disabled:opacity-60"
        >
          {busy ? "Считаю…" : "Снять спектр"}
        </button>
      </div>
      <p className="text-xs leading-relaxed text-muted">
        Сеть локальная: ширина 28, 2 слоя, 4 головы, причинный softmax, слой-норм и GELU. Веса гауссовы, семя фиксировано.
        Усиление добавляет число в одну координату эмбеддинга выбранного символа — это настоящий вес, а не приписка к графику.
        Стенд считает всё в браузере: сервера и внешних API нет, поэтому спектр снимается с этой сети на введённом тексте.
      </p>
      {probe?.source === "grok-text" ? (
        <p className="rounded-lab border border-line bg-panel px-3 py-2 text-sm leading-relaxed text-ink">{probe.text}</p>
      ) : null}
    </div>
  );
}

/**
 * The ledger numbers count up to their new value instead of jumping —
 * a measurement that arrives is easier to notice when it moves.
 */
function AnimatedNumber({
  value,
  digits = 3,
  prefix = "",
  suffix = "",
  tone,
}: {
  value: number;
  digits?: number;
  prefix?: string;
  suffix?: string;
  tone?: Metric["tone"];
}) {
  const [shown, setShown] = useState(value);
  const from = useRef(value);

  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      from.current = value;
      setShown(value);
      return;
    }
    const origin = from.current;
    if (origin === value) return;
    const start = performance.now();
    let frame = 0;
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / 420);
      const eased = 1 - Math.pow(1 - t, 3);
      const current = origin + (value - origin) * eased;
      from.current = current;
      setShown(current);
      if (t < 1) frame = requestAnimationFrame(tick);
      else from.current = value;
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [value]);

  return (
    <span className={toneClass(tone)}>
      {prefix}
      {fmt(shown, digits)}
      {suffix}
    </span>
  );
}

function Ledger() {
  const bench = useLab((s) => s.bench);
  const m = useLab((s) => s.measure);
  const probe = useLab((s) => s.probe);
  const mu = useLab((s) => s.mu);
  const beta = useLab((s) => s.caputoBeta);
  const thetaB = useLab((s) => s.thetaB);
  const tokens = useLab((s) => s.tokens);
  const tempK = useLab((s) => s.tempK);
  const gamma = useLab((s) => s.gamma);
  const delta = useLab((s) => s.delta);
  const freeCurve = useLab((s) => s.freeCurve);
  const freeQ = useLab((s) => s.freeQ);
  const freeSigma2 = useLab((s) => s.freeSigma2);
  const freeLambda = useLab((s) => s.freeLambda);
  const circForm = useLab((s) => s.circForm);
  const circN = useLab((s) => s.circN);
  const circSamples = useLab((s) => s.circSamples);
  const dysonN = useLab((s) => s.dysonN);
  const dysonBeta = useLab((s) => s.beta);
  const engine = selfTest();

  let body: Metric[] = [];
  let prose = "";

  if ((bench === "spectrum" || bench === "bbp") && m) {
    const phiC = Math.sqrt(m.q);
    const [lo, hi] = mpBounds(m.q, m.sigma2);
    const err = Math.abs(m.lambdaMax - m.lambdaTheory) / Math.max(m.lambdaTheory, 1e-8);
    body = [
      { k: "λ− / λ+", v: `${fmt(lo)} / ${fmt(hi)}`, tone: "cyan" },
      { k: "λ_max измеренная", v: fmt(m.lambdaMax), n: m.lambdaMax, digits: 3, tone: "amber" },
      { k: "λ_max теория BBP", v: fmt(m.lambdaTheory), n: m.lambdaTheory, digits: 3, tone: "violet" },
      { k: "Относительная ошибка", v: `${fmt(err * 100, 1)}%`, n: err * 100, digits: 1, suffix: "%" },
      { k: "√q порог", v: fmt(phiC), n: phiC, digits: 3 },
      { k: "Доля внутри объёма", v: fmt(m.insideBulk, 2), n: m.insideBulk, digits: 2 },
      { k: "KS до МП", v: fmt(m.ksAll, 3), n: m.ksAll, digits: 3 },
      { k: "Участие ПР", v: `${fmt(m.participation, 1)} из ${m.n}` },
      { k: "Энтропия", v: fmt(m.entropy, 2), n: m.entropy, digits: 2 },
      { k: "Время Якоби", v: `${fmt(m.elapsedMs, 0)} мс` },
    ];
    const repo = repoBbpLambda(Math.max(m.phi, m.phi2), m.q, m.sigma2);
    prose = `Режим: ${regimeLabel(m.regime)}. Матрица ${m.n}×${m.t}, семя в панели. Формула репозитория: ϕ ≤ √q → λ₊; иначе σ²(1+ϕ)(1+q/ϕ) = ${fmt(bbpLambda(Math.max(m.phi, m.phi2), m.q, m.sigma2))} — непрерывно на пороге. Старая ветка σ²(1+θ²/q) дала бы ${fmt(repo)}: она разрывна и этой выборке не соответствует.`;
    if (m.edgeS != null) {
      prose += ` Под порогом статистика Джонстона s = ${fmt(m.edgeS, 2)} (закон F₁). Таблица F₂ репозитория в этой точке: ${fmt(m.twF2 ?? 0, 3)}.`;
      body.push(
        { k: "F₂(статистика Джонстона)", v: fmt(tracyWidomF2(m.edgeS), 4), n: tracyWidomF2(m.edgeS), digits: 4, tone: "violet" },
      );
    }
  } else if (bench === "spectrum" || bench === "bbp") {
    prose = "Собираю ковариацию и диагонализую её методом Якоби.";
  } else if (bench === "free") {
    const curve = freeCurve;
    if (!curve) {
      prose = "Считаю свёртку: R-преобразование и уравнение подчинения.";
    } else {
      const expected = freeSigma2 + freeLambda;
      body = [
        { k: "Масса ∫ρ dx", v: fmt(curve.mass, 5), n: curve.mass, digits: 5, tone: "cyan" },
        { k: "Среднее", v: fmt(curve.mean, 4), n: curve.mean, digits: 4, tone: "violet" },
        { k: "Ожидаемое σ² + λ", v: fmt(expected, 4), n: expected, digits: 4 },
        { k: "Пик плотности", v: fmt(curve.peak, 4), n: curve.peak, digits: 4, tone: "amber" },
        { k: "Положение пика x", v: fmt(curve.peakX, 4), n: curve.peakX, digits: 4 },
        { k: "Левая кромка", v: fmt(curve.leftEdge, 4), n: curve.leftEdge, digits: 4 },
        { k: "Правая кромка", v: fmt(curve.rightEdge, 4), n: curve.rightEdge, digits: 4 },
        { k: "Аспект q", v: fmt(freeQ, 3), n: freeQ, digits: 3 },
      ];
      prose =
        "Свёртка MP ⊞ Пуассон(λ) посчитана через R-преобразование: R_MP = σ²/(1 − q·w), " +
        "R_Пуассон = λ/(1 − λ·w), их сумма обращается уравнением подчинения " +
        "G(z) = G_MP(z − R_Пуассон(G(z))). Среднее равно сумме свободных кумулянтов σ² + λ, " +
        "масса — единице; циановая кривая на графике — чистый МП под свёрткой.";
    }
  } else if (bench === "circular") {
    const form = circForm;
    if (!form) {
      prose = "Собираю унитарные матрицы Хэра.";
    } else {
      body = [
        { k: "Плато K(τ ≥ 1)", v: fmt(form.plateau, 4), n: form.plateau, digits: 4, tone: "amber" },
        { k: "Плато по теории", v: "1.0000" },
        { k: "Размер матрицы n", v: String(circN), n: circN, digits: 0, tone: "cyan" },
        { k: "Число выборок", v: String(circSamples), n: circSamples, digits: 0 },
        { k: "Стоимость выборки", v: formFactorCost(circN, circSamples) },
      ];
      prose =
        "Каждая выборка — унитарная матрица Хэра, собранная модифицированным Грамом–Шмидтом из " +
        "комплексной гауссовой матрицы. K(k) = |Tr(Hᵏ)|²/N усредняется по выборкам: рамп от нуля " +
        "к плато на τ = 1 — универсальный результат круговых ансамблей. Формула репозитория " +
        "приведена для сравнения: она разрывна при τ = 1 и потому проваливается ниже плато.";
    }
  } else if (bench === "thermo") {
    const crit = nCrit(thetaB);
    const tMem = caputoCollapse(mu, beta);
    const tMarkov = 1 / mu;
    body = [
      { k: "N_crit", v: fmt(crit, 2), n: crit, digits: 2, tone: "violet" },
      { k: "Токены / N_crit", v: fmt(tokens / crit, 2), n: tokens / crit, digits: 2 },
      { k: "⟨T⟩ при β", v: fmt(tMem, 2), n: tMem, digits: 2, tone: "amber" },
      { k: "⟨T⟩ при β→1", v: fmt(tMarkov, 2), n: tMarkov, digits: 2 },
      { k: "Ускорение", v: fmt(tMarkov / tMem, 2), n: tMarkov / tMem, digits: 2, tone: "cyan" },
      { k: "Ландауэр, Дж", v: landauerJoules(Math.round(tokens), tempK).toExponential(2) },
      { k: "Флаг репозитория w", v: String(repoWinding(tokens / crit)) },
    ];
    prose =
      "N_crit = γ₁ / θ_b, γ₁ = 14.134725 — оценка из репозитория, не теорема Марченко–Пастура. ⟨T⟩ = μ^(−1/β) совпадает с caputo_mean_collapse_time. Флаг w репозитория — ступенька 1{N > N_crit}, она не равна обмотке Хатано–Нельсона.";
  } else if (bench === "nhse") {
    const w = hatanoWinding(gamma, delta);
    body = [
      { k: "Обмотка", v: String(w), tone: "violet" },
      { k: "γ", v: fmt(gamma, 2), n: gamma, digits: 2 },
      { k: "δ", v: fmt(delta, 2), n: delta, digits: 2 },
    ];
    prose =
      "Периодический спектр λ(k) = 2 cosh(γ) cos k + 2i sinh(γ) sin k + δ. Открытая цепь после подобия имеет вещественный спектр 2 cos(πj/(N+1)) + δ. Обмотка — сумма приращений arg h(k), округлённая к целому.";
  } else if (bench === "probe") {
    if (!probe) {
      prose = "Спектр появится после «Снять спектр». До нажатия сеть не прогоняется.";
    } else {
      const ratio = probe.lambdaMax / Math.max(probe.lambdaPlus, 1e-8);
      body = [
        { k: "λ_max / λ₊", v: fmt(ratio, 2), n: ratio, digits: 2, tone: "amber" },
        { k: "Контроль", v: fmt(probe.controlRatio, 2), n: probe.controlRatio, digits: 2, tone: "cyan" },
        { k: "Отношение к контролю", v: fmt(probe.excess, 2), n: probe.excess, digits: 2, tone: "violet" },
        { k: "КС до МП", v: fmt(probe.ksAll, 2), n: probe.ksAll, digits: 2 },
        { k: "Участие", v: fmt(probe.participation, 1), n: probe.participation, digits: 1 },
        { k: "Попадания символа", v: String(probe.memoryHits) },
        { k: "Не из алфавита", v: String(probe.unknown) },
        { k: "Источник", v: probe.source === "grok-text" ? "текст Grok" : "локальный ввод" },
      ];
      prose = `${probeLabel(probe.regime)}. ${probe.note}`;
    }
  } else if (bench === "dyson") {
    body = [
      { k: "Частиц", v: String(dysonN), n: dysonN, digits: 0, tone: "cyan" },
      { k: "Индекс β", v: String(dysonBeta) },
      { k: "Интегратор", v: "Эйлер–Маруяза" },
      { k: "Мягкое ядро ε", v: "10⁻⁴" },
    ];
    prose =
      "Частицы Дайсона интегрируются на каждом кадре: dλᵢ = [−λᵢ + (β / 2N) Σⱼ≠ᵢ " +
      "(λᵢ−λⱼ) / ((λᵢ−λⱼ)² + ε)] dt + √(2/N) dWᵢ. Ось — единственная физическая " +
      "координата, вертикальная шкала в сцене условная.";
  } else {
    prose = "Стенд пересчитывает своё состояние.";
  }

  return (
    <div className="grid gap-3">
      {body.length > 0 ? (
        <dl className="grid grid-cols-2 gap-2">
          {body.map((item) => (
            <div key={item.k} className="rounded-lab border border-line bg-panel px-3 py-2">
              <dt className="text-xs text-muted">{item.k}</dt>
              <dd
                className={`mt-1 font-mono text-sm tabular-nums ${
                  item.tone === "amber" ? "text-amber" : item.tone === "violet" ? "text-violet" : item.tone === "cyan" ? "text-cyan" : "text-ink"
                }`}
              >
                {item.n !== undefined && Number.isFinite(item.n) ? (
                  <AnimatedNumber
                    value={item.n}
                    digits={item.digits ?? 3}
                    prefix={item.prefix}
                    suffix={item.suffix}
                    tone={item.tone}
                  />
                ) : (
                  <span className={toneClass(item.tone)}>{item.v}</span>
                )}
              </dd>
            </div>
          ))}
        </dl>
      ) : null}
      <p className="text-xs leading-relaxed text-muted">{prose}</p>
      <p className="text-xs text-muted">
        Самопроверка движка: Якоби на [[2,1],[1,2]] {engine.jacobiOk ? "дал 1 и 3" : "сломался"}, ∫ρ_МП(q=0.5) = {fmt(engine.mpIntegral, 4)}, BBP непрерывен на √q:{" "}
        {engine.bbpContinuous ? "да" : "нет"}.
      </p>
    </div>
  );
}

function regimeLabel(regime: "bulk" | "critical" | "spike"): string {
  if (regime === "spike") return "сверхкритический BBP, спайк вне объёма";
  if (regime === "critical") return "около порога √q";
  return "под порогом, краевая статистика объёма";
}

function probeLabel(regime: "bulk" | "critical" | "spike"): string {
  if (regime === "spike") return "Низкий ранг: повтор или память сильно выше случайного алфавита той же длины";
  if (regime === "critical") return "Текст структурированнее случайного алфавита, но это не диагноз галлюцинации";
  return "Обычный хвост этой необученной сети";
}

export function CanvasCaption() {
  const bench = useLab((s) => s.bench);
  const copy: Record<Bench, string> = {
    spectrum:
      "Высота точки — собственное число матрицы, которую только что диагонализовал Якоби. Угол вокруг оси выбран для чтения. Оболочка — ρ_МП, радиус нормирован на пик.",
    bbp: "Поверхность — зазор λ_BBP − λ₊. Фиолетовая сфера — текущие q и ϕ. Цвет не декорация: янтарь там, где спайк уже оторвался.",
    dyson: "Каждая сфера — частица Дайсона. Шаг схемы считается в браузере, траектории не записаны заранее.",
    nhse: "Циан — аналитический эллипс периодической цепочки, янтарь — вещественный спектр открытой. Оба сдвинуты на δ.",
    thermo: "Высота — log₁₀ времени коллапса ⟨T⟩ = μ^(−1/β). Циановая сфера — текущие μ и β. Шкала ограничена сверху для кадра, число в панели полное.",
    probe: "Те же правила, что у спектра: точки — собственные числа ковариации активаций последнего слоя, оболочка — МП с σ² по медиане.",
    free: "Фиолетовая лента — плотность свёртки МП ⊞ Пуассон, циановая — чистый МП под ней. Янтарная сфера — максимум свёртки; он сдвинут вправо от пика МП.",
    circular:
      "Кольцо — собственные числа унитарной матрицы Хэра, они равномерны по окружности. Янтарная лента — измеренный форма-фактор (сглажен для чтения), фиолетовая — опорный рамп min(τ, 1). Обе доходят до плато на τ = 1.",
  };
  return <p className="text-xs leading-relaxed text-muted">{copy[bench]}</p>;
}
