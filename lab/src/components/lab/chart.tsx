import type { ReactNode } from "react";
import {
  Bar,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { caputoCollapse, hatanoNelson, hatanoWinding, histogram } from "@/lib/rmt/engine";
import { useLab } from "@/components/lab/store";

function fmt(n: number): string {
  if (!Number.isFinite(n)) return "—";
  const a = Math.abs(n);
  if (a !== 0 && (a < 0.01 || a >= 1000)) return n.toExponential(2);
  return n.toFixed(2);
}

export function LabChart() {
  const bench = useLab((s) => s.bench);
  const measure = useLab((s) => s.measure);
  const probe = useLab((s) => s.probe);
  const mu = useLab((s) => s.mu);
  const beta = useLab((s) => s.caputoBeta);
  const hnN = useLab((s) => s.hnN);
  const gamma = useLab((s) => s.gamma);
  const delta = useLab((s) => s.delta);
  const freeCurve = useLab((s) => s.freeCurve);
  const circForm = useLab((s) => s.circForm);

  if (bench === "free") {
    if (!freeCurve) {
      return (
        <Frame title="Свёртка" note="Считаю R-преобразование и обращаю уравнение подчинения.">
          <div className="h-full" />
        </Frame>
      );
    }
    const data = freeCurve.points.map((p) => ({ x: p.x, density: p.density, mp: p.mpDensity }));
    return (
      <Frame
        title="МП ⊞ Пуассон"
        note={
          "Фиолетовая — плотность свёртки, циановая пунктирная — чистый МП под ней. " +
          "Масса " +
          fmt(freeCurve.mass) +
          ", среднее " +
          fmt(freeCurve.mean) +
          " = σ² + λ, пик " +
          fmt(freeCurve.peak) +
          " при x = " +
          fmt(freeCurve.peakX) +
          "."
        }
      >
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
            <CartesianGrid stroke="var(--color-line)" vertical={false} />
            <XAxis
              dataKey="x"
              type="number"
              domain={["dataMin", "dataMax"]}
              tickFormatter={fmt}
              stroke="var(--color-muted)"
              fontSize={11}
            />
            <YAxis tickFormatter={fmt} stroke="var(--color-muted)" fontSize={11} width={46} />
            <Tooltip
              formatter={(v) => fmt(Number(v))}
              labelFormatter={(v) => "x = " + fmt(Number(v))}
              contentStyle={tip}
            />
            <Line
              dataKey="mp"
              name="чистый МП"
              stroke="var(--color-cyan)"
              dot={false}
              strokeWidth={1.6}
              strokeDasharray="5 4"
            />
            <Line dataKey="density" name="МП ⊞ Пуассон" stroke="var(--color-violet)" dot={false} strokeWidth={2.4} />
            <ReferenceLine x={freeCurve.peakX} stroke="var(--color-amber)" strokeDasharray="4 3" />
          </ComposedChart>
        </ResponsiveContainer>
      </Frame>
    );
  }

  if (bench === "circular") {
    if (!circForm) {
      return (
        <Frame title="Форма-фактор" note="Собираю унитарные матрицы Хэра.">
          <div className="h-full" />
        </Frame>
      );
    }
    const data = circForm.tau.map((t, i) => ({
      tau: t,
      measured: circForm.measured[i],
      ramp: circForm.ramp[i],
      repo: circForm.repo[i],
    }));
    return (
      <Frame
        title="Форма-фактор ансамбля"
        note={
          "Янтарная — измерение K(k) = |Tr(Hᵏ)|²/N по выборке матриц Хэра; " +
          "фиолетовая пунктирная — универсальный рамп min(τ, 1); циановая — " +
          "β-кривая репозитория, она разрывна при τ = 1 и потому проваливается ниже плато. " +
          "Измеренное плато: " +
          fmt(circForm.plateau) +
          "."
        }
      >
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
            <CartesianGrid stroke="var(--color-line)" vertical={false} />
            <XAxis
              dataKey="tau"
              type="number"
              domain={[0, 2]}
              tickFormatter={fmt}
              stroke="var(--color-muted)"
              fontSize={11}
            />
            <YAxis
              tickFormatter={fmt}
              stroke="var(--color-muted)"
              fontSize={11}
              width={40}
              domain={[0, 1.3]}
            />
            <Tooltip
              formatter={(v) => fmt(Number(v))}
              labelFormatter={(v) => "τ = " + fmt(Number(v))}
              contentStyle={tip}
            />
            <Line
              dataKey="repo"
              name="формула репозитория"
              stroke="var(--color-cyan)"
              dot={false}
              strokeWidth={1.4}
            />
            <Line
              dataKey="ramp"
              name="min(τ, 1)"
              stroke="var(--color-violet)"
              dot={false}
              strokeWidth={1.8}
              strokeDasharray="6 4"
            />
            <Line dataKey="measured" name="измерено" stroke="var(--color-amber)" dot={false} strokeWidth={2.4} />
            <ReferenceLine x={1} stroke="var(--color-muted)" strokeDasharray="3 3" />
          </ComposedChart>
        </ResponsiveContainer>
      </Frame>
    );
  }

  if (bench === "thermo") {
    const data = Array.from({ length: 48 }, (_, i) => {
      const m = 0.35 + (2.7 * i) / 47;
      return {
        mu: m,
        memory: caputoCollapse(m, beta),
        markov: caputoCollapse(m, 0.95),
      };
    });
    return (
      <Frame title="Время коллапса" note="⟨T⟩ = μ^(−1/β). Фиолетовая кривая — выбранная β, янтарная — почти марковский предел β → 0.95.">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
            <CartesianGrid stroke="var(--color-line)" vertical={false} />
            <XAxis dataKey="mu" type="number" domain={["dataMin", "dataMax"]} tickFormatter={fmt} stroke="var(--color-muted)" fontSize={11} />
            <YAxis tickFormatter={fmt} stroke="var(--color-muted)" fontSize={11} width={46} />
            <Tooltip formatter={(v) => fmt(Number(v))} labelFormatter={(v) => "μ = " + fmt(Number(v))} contentStyle={tip} />
            <Line dataKey="memory" name="β памяти" stroke="var(--color-violet)" dot={false} strokeWidth={2} />
            <Line dataKey="markov" name="β → 1" stroke="var(--color-amber)" dot={false} strokeWidth={1.5} />
            <ReferenceLine x={mu} stroke="var(--color-cyan)" />
          </ComposedChart>
        </ResponsiveContainer>
      </Frame>
    );
  }

  if (bench === "nhse") {
    const periodic = hatanoNelson(hnN, gamma, "periodic").map((p) => ({ re: p.re + delta, im: p.im, kind: "периодика" }));
    const open = hatanoNelson(hnN, gamma, "open").map((p) => ({ re: p.re + delta, im: p.im, kind: "открытые" }));
    const w = hatanoWinding(gamma, delta);
    return (
      <Frame title="Спектр Хатано–Нельсона" note={"Обмотка символа h(k) вокруг нуля: w = " + w + ". Циан — периодические ГУ, янтарь — открытые."}>
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
            <CartesianGrid stroke="var(--color-line)" />
            <XAxis dataKey="re" type="number" stroke="var(--color-muted)" fontSize={11} tickFormatter={fmt} />
            <YAxis dataKey="im" type="number" stroke="var(--color-muted)" fontSize={11} tickFormatter={fmt} width={40} />
            <Tooltip formatter={(v) => fmt(Number(v))} contentStyle={tip} />
            <Scatter data={periodic} fill="var(--color-cyan)" />
            <Scatter data={open} fill="var(--color-amber)" />
          </ComposedChart>
        </ResponsiveContainer>
      </Frame>
    );
  }

  if (bench === "dyson") {
    return (
      <Frame
        title="Уравнение движения"
        note="dλᵢ = [−λᵢ + (β / 2N) Σⱼ≠ᵢ (λᵢ−λⱼ) / ((λᵢ−λⱼ)² + ε)] dt + √(2/N) dWᵢ. ε = 10⁻⁴ только чтобы пара не взорвалась на пересечении."
      >
        <div className="flex h-full items-center px-1 text-sm leading-relaxed text-muted">
          Высота на рисунке не используется: сферы стоят на оси собственных чисел. Цвет идёт от левого края выборки к правому. Это не гистограмма МП и не подменяется ею.
        </div>
      </Frame>
    );
  }

  const source = bench === "probe" ? probe : measure;
  if (!source) {
    return (
      <Frame title="Спектр" note="Считаю первую матрицу.">
        <div className="h-full" />
      </Frame>
    );
  }
  const hiCap = source.lambdaPlus * (bench === "probe" ? 3.2 : 1.35);
  const kept = source.evals.filter((e) => e <= Math.max(hiCap, source.lambdaPlus));
  const overflow = source.evals.length - kept.length;
  const bins = histogram(kept.length > 0 ? kept : source.evals, source.q, source.sigma2, 26);
  const data = bins;

  return (
    <Frame
      title={bench === "probe" ? "Спектр активаций" : "Гистограмма и закон МП"}
      note={
        overflow > 0
          ? overflow + " собственных чисел правее окна графика. Максимум " + fmt(source.lambdaMax) + " при крае λ₊ = " + fmt(source.lambdaPlus) + "."
          : "Столбцы — эмпирическая плотность, фиолетовая кривая — ρ_МП при тех же q и σ²."
      }
    >
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
          <CartesianGrid stroke="var(--color-line)" vertical={false} />
          <XAxis dataKey="x" type="number" domain={["dataMin", "dataMax"]} tickFormatter={fmt} stroke="var(--color-muted)" fontSize={11} />
          <YAxis tickFormatter={fmt} stroke="var(--color-muted)" fontSize={11} width={40} />
          <Tooltip formatter={(v) => fmt(Number(v))} labelFormatter={(v) => "λ = " + fmt(Number(v))} contentStyle={tip} />
          <Bar dataKey="density" name="оценка" fill="var(--color-cyan)" fillOpacity={0.85} radius={[2, 2, 0, 0]} />
          <Line dataKey="theory" name="МП" stroke="var(--color-violet)" dot={false} strokeWidth={2} />
          <ReferenceLine x={source.lambdaPlus} stroke="var(--color-amber)" strokeDasharray="4 3" />
        </ComposedChart>
      </ResponsiveContainer>
    </Frame>
  );
}

const tip = {
  background: "var(--color-panel)",
  border: "1px solid var(--color-line)",
  borderRadius: 12,
  color: "var(--color-ink)",
  fontSize: 12,
};

function Frame({ title, note, children }: { title: string; note: string; children: ReactNode }) {
  return (
    <section className="flex h-full min-h-0 flex-col gap-2">
      <div className="flex items-baseline justify-between gap-3">
        <h2 className="font-serif text-lg text-ink">{title}</h2>
      </div>
      <p className="text-xs leading-relaxed text-muted">{note}</p>
      <div className="min-h-40 flex-1">{children}</div>
    </section>
  );
}
