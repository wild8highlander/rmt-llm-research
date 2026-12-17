import { useCallback, useEffect, useState } from "react";
import { CanvasCaption, Panels } from "@/components/lab/panels";
import { useLab } from "@/components/lab/store";
import { BENCH_LIST } from "@/lib/rmt/presets";
import { decodeShare, encodeShare, shareUrl } from "@/lib/share";

type Mods = {
  Stage: typeof import("@/components/lab/stage").Stage;
  LabChart: typeof import("@/components/lab/chart").LabChart;
};

let viewCache: Mods | null = null;

const REPO_URL = "https://github.com/wild8highlander/rmt-llm-research";
const DOCS_URL = "https://wild8highlander.github.io/rmt-llm-research/";

export default function App() {
  const [mods, setMods] = useState<Mods | null>(viewCache);
  const [viewError, setViewError] = useState("");
  const [copied, setCopied] = useState(false);
  const bench = useLab((s) => s.bench);

  // A deep link restores the whole bench before the first frame is drawn.
  useEffect(() => {
    const shared = decodeShare(new URLSearchParams(window.location.search));
    if (Object.keys(shared).length > 0) useLab.getState().patch(shared);
    useLab.getState().recompute();
    if (viewCache) {
      setMods(viewCache);
      return;
    }
    let alive = true;
    Promise.all([import("@/components/lab/stage"), import("@/components/lab/chart")])
      .then(([stage, chart]) => {
        viewCache = { Stage: stage.Stage, LabChart: chart.LabChart };
        if (alive) setMods(viewCache);
      })
      .catch((error: unknown) => {
        if (alive) setViewError(error instanceof Error ? error.message : "Сцена не загрузилась");
      });
    return () => {
      alive = false;
    };
  }, []);

  // The address bar always mirrors the bench: any state can be shared as a link.
  useEffect(() => {
    let timer = 0;
    const sync = () => {
      const search = encodeShare(useLab.getState());
      const url = window.location.pathname + (search ? "?" + search : "") + window.location.hash;
      window.history.replaceState(null, "", url);
    };
    const unsubscribe = useLab.subscribe(() => {
      window.clearTimeout(timer);
      timer = window.setTimeout(sync, 240);
    });
    sync();
    return () => {
      unsubscribe();
      window.clearTimeout(timer);
    };
  }, []);

  const copyLink = useCallback(async () => {
    const url = shareUrl(useLab.getState());
    try {
      await navigator.clipboard.writeText(url);
    } catch {
      // Clipboard API needs a secure context — fall back to a hidden field.
      const field = document.createElement("textarea");
      field.value = url;
      field.setAttribute("readonly", "");
      field.style.position = "fixed";
      field.style.opacity = "0";
      document.body.appendChild(field);
      field.select();
      document.execCommand("copy");
      field.remove();
    }
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  }, []);

  // Digits 1…8 switch benches, "c" copies the link.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.isContentEditable)) return;
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      const index = Number(event.key) - 1;
      if (Number.isInteger(index) && index >= 0 && index < BENCH_LIST.length) {
        useLab.getState().patch({ bench: BENCH_LIST[index].id });
        return;
      }
      if (event.key === "c" || event.key === "с") void copyLink();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [copyLink]);

  const Stage = mods?.Stage;
  const LabChart = mods?.LabChart;

  return (
    <div className="flex min-h-dvh flex-col bg-bg text-ink lg:h-dvh lg:overflow-hidden">
      <header className="border-b border-line bg-panel/40">
        <div className="mx-auto flex w-full max-w-6xl flex-col gap-4 px-4 py-5 sm:flex-row sm:items-end sm:justify-between">
          <div className="min-w-0">
            <p className="text-xs tracking-[0.28em] text-cyan uppercase">RMT · LLM</p>
            <h1 className="font-serif text-4xl leading-none text-ink sm:text-5xl">
              Лаборатория <span className="italic text-amber">RMT</span>
            </h1>
            <p className="mt-2 max-w-xl text-sm leading-relaxed text-muted">
              Спектральный стенд по работе Искаха Хамзатовича Исаева. Собственные числа считает метод Якоби,
              свёртка — уравнение подчинения, форма-фактор — унитарные матрицы Хэра. Кривые — формулы, а не картинки.
            </p>
          </div>
          <nav className="flex shrink-0 flex-wrap items-center gap-x-5 gap-y-2 text-sm">
            <button
              type="button"
              onClick={() => void copyLink()}
              className="min-h-11 py-2 text-cyan underline decoration-line underline-offset-4 hover:decoration-cyan"
            >
              {copied ? "Ссылка скопирована" : "Скопировать ссылку"}
            </button>
            <a className="min-h-11 py-2 text-violet underline decoration-line underline-offset-4 hover:decoration-violet" href={REPO_URL} target="_blank" rel="noreferrer">
              Репозиторий
            </a>
            <a className="min-h-11 py-2 text-violet underline decoration-line underline-offset-4 hover:decoration-violet" href={DOCS_URL + "lab/"}>
              Документация
            </a>
          </nav>
        </div>
      </header>

      <main className="mx-auto grid w-full max-w-6xl min-w-0 gap-4 px-4 py-4 lg:flex-1 lg:min-h-0 lg:grid-cols-[minmax(0,1.35fr)_minmax(320px,0.85fr)] lg:grid-rows-[minmax(0,1.2fr)_minmax(0,0.8fr)] lg:overflow-hidden">
        <section className="relative min-h-72 min-w-0 overflow-hidden rounded-lab border border-line bg-bg lg:h-full lg:min-h-0">
          {Stage ? <Stage /> : <div className="grid h-full min-h-72 place-items-center px-6 text-center text-sm text-muted">{viewError || "Собираю сцену…"}</div>}
          <div className="pointer-events-none absolute top-3 left-3 flex flex-wrap gap-2 text-xs">
            <Legend swatch="bg-cyan" label="объём" />
            <Legend swatch="bg-amber" label="выброс" />
            <Legend swatch="bg-violet" label="теория" />
          </div>
        </section>

        <aside className="min-w-0 rounded-lab border border-line bg-panel-2 p-4 lg:h-full lg:min-h-0 lg:overflow-y-auto">
          <Panels />
        </aside>

        <section className="min-w-0 rounded-lab border border-line bg-panel p-4 lg:h-full lg:min-h-0">
          {LabChart ? <LabChart /> : <div className="h-48 text-sm text-muted">Готовлю график…</div>}
        </section>

        <section className="min-w-0 rounded-lab border border-line bg-panel p-4 lg:h-full lg:min-h-0 lg:overflow-y-auto">
          <h2 className="font-serif text-lg">Как читать фигуру</h2>
          <div className="mt-2">
            <CanvasCaption />
          </div>
          <p className="mt-3 text-xs leading-relaxed text-muted">
            Стенд {bench === "probe" ? "гоняет настоящий прямой проход" : "диагонализует настоящую матрицу"}.
            Документация проекта — на GitHub Pages; здесь живой эксперимент, а не повтор статичных страниц.
          </p>
          <p className="mt-2 text-xs leading-relaxed text-muted">
            Клавиши 1…8 переключают стенды, «c» копирует ссылку на текущее состояние. Адресная строка
            обновляется сама, поэтому любой кадр можно отправить коллеге одним письмом.
          </p>
        </section>
      </main>

      <footer className="border-t border-line">
        <div className="mx-auto w-full max-w-6xl px-4 py-4 text-xs leading-relaxed text-muted">
          Лаборатория RMT — часть{" "}
          <a className="text-cyan underline decoration-line underline-offset-4" href={REPO_URL} target="_blank" rel="noreferrer">
            rmt-llm-research
          </a>
          . Математика воспроизводит пакет rmt_llm (Python), интерфейс — статическая сборка без сервера.
        </div>
      </footer>
    </div>
  );
}

function Legend({ swatch, label }: { swatch: string; label: string }) {
  return (
    <span className="inline-flex items-center gap-1 rounded-full border border-line bg-panel/90 px-2 py-1 text-muted">
      <span className={"inline-block size-2 rounded-full " + swatch} />
      {label}
    </span>
  );
}
