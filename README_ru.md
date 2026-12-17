<p align="center">
  <img src="assets/branding/aurora-banner.svg" width="100%" alt="RMT x LLM Research — анимированный баннер Black Aurora: полярное сияние поверх звёздного неба, светящийся заголовок, эмблема λ">
</p>

# RMT &times; LLM Research

<p align="center">
  <sub><em>Спектральный анализ больших языковых моделей через призму теории случайных матриц — детекция галлюцинаций, когнитивных режимов и математической неизбежности авторегрессивного коллапса.</em></sub>
</p>

<p align="center">
  <sub><a href="./README.md">English</a> · Русский</sub>
</p>

<p align="center">
  <a href="https://github.com/wild8highlander/rmt-llm-research/actions/workflows/ci.yml"><img src="https://github.com/wild8highlander/rmt-llm-research/actions/workflows/ci.yml/badge.svg" alt="Статус CI"></a>
  <a href="https://github.com/wild8highlander/rmt-llm-research/actions/workflows/codeql.yml"><img src="https://img.shields.io/badge/CodeQL-advanced-8957e5?logo=github&logoColor=white" alt="Статус CodeQL"></a>
  <a href="https://securityscorecards.dev/viewer/?uri=github.com/wild8highlander/rmt-llm-research"><img src="https://api.securityscorecards.dev/projects/github.com/wild8highlander/rmt-llm-research/badge" alt="OpenSSF Scorecard"></a>
  <img src="https://img.shields.io/badge/License-Proprietary-lightgrey.svg" alt="Лицензия: Proprietary">
  <img src="https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB.svg" alt="Версии Python">
  <img src="https://img.shields.io/badge/tests-487+-green.svg" alt="487 теста">
  <img src="https://img.shields.io/badge/Documents-12-green.svg" alt="12 монографий">
  <img src="https://img.shields.io/badge/Languages-8%20langs-yellow.svg" alt="8 языков реализации">
</p>

<p align="center">
  <a href="#-живая-лаборатория"><img src="https://img.shields.io/badge/▶-LIVE_LAB-00d4ff?style=for-the-badge" alt="Живая лаборатория"></a>
  <a href="https://wild8highlander.github.io/rmt-llm-research/"><img src="https://img.shields.io/badge/Docs-MkDocs%20Material-526CFE.svg?logo=materialformkdocs&logoColor=white" alt="Сайт документации"></a>
  <a href="https://doi.org/10.5281/zenodo.21825389"><img src="https://img.shields.io/badge/DOI-10.5281/zenodo.21825389-blue" alt="DOI Zenodo"></a>
  <img src="https://img.shields.io/badge/ORCID-0009--0003--7299--0701-a6ce39.svg" alt="ORCID">
  <a href="https://github.com/wild8highlander/rmt-llm-research/actions"><img src="https://img.shields.io/github/stars/wild8highlander/rmt-llm-research?style=social" alt="Звёзды"></a>
</p>

<p align="center">
  <picture>
    <source srcset="assets/visuals/hero-2x.avif" type="image/avif">
    <source srcset="assets/visuals/hero-2x.webp" type="image/webp">
    <img src="assets/visuals/hero-2x.png" width="1000" alt="Объём Марченко–Пастура с янтарным выбросом BBP, поднимающимся из цианового шума, в обрамлении фиолетовых ядерных уровней">
  </picture>
</p>

---

## ⚡ Живая лаборатория

**Флагман репозитория теперь работает прямо в браузере.**
[Лаборатория RMT](https://wild8highlander.github.io/rmt-llm-research/lab/live/) —
это статическое одностраничное приложение без сервера и без API-ключей:
оно сэмплирует настоящую матрицу Вишарта, диагонализует её методом Якоби и
строит спектр поверх замкнутой плотности Марченко–Пастура.

<p align="center">
  <a href="https://wild8highlander.github.io/rmt-llm-research/lab/live/">
    <img src="assets/lab/lab-spectra.png" width="100%" loading="lazy" alt="Живая лаборатория: циановая оболочка Марченко–Пастура с янтарным выбросом BBP, гистограмма против фиолетовой кривой МП и журнал измерений">
  </a>
</p>

<p align="center">
  <sub><em>
    Восемь стендов — спектральная статистика, поверхность перехода BBP, свободная
    свёртка МП ⊞ Пуассон, форма-фактор круговых ансамблей, живые динамики
    Дайсона–Брауна, эффект кожи Хатано–Нельсона, время капуто-коллапса и
    нейрозонд, который прогоняет маленькую трансформерную сеть по вашему тексту.
    Журнал под панелью показывает измеренное значение, теорию и ошибку между
    ними, а адресная строка хранит всё состояние стенда — любой кадр можно
    отправить ссылкой. Исходники: <a href="lab/">lab/</a> ·
    <a href="docs/lab.md">описание</a>.
  </em></sub>
</p>

<p align="center">
  <a href="https://wild8highlander.github.io/rmt-llm-research/lab/live/?bch=free">
    <img src="assets/lab/lab-free.png" width="49%" loading="lazy" alt="Стенд свёртки: фиолетовая плотность свёртки МП ⊞ Пуассона поверх циановой кривой Марченко–Пастура, янтарная сфера отмечает пик">
  </a>
  <a href="https://wild8highlander.github.io/rmt-llm-research/lab/live/?bch=circular">
    <img src="assets/lab/lab-cue.png" width="49%" loading="lazy" alt="Стенд круга: измеренный форма-фактор унитарных матриц Хэра — янтарный рамп к фиолетовой опорной кривой min(τ, 1)">
  </a>
</p>

| Хочу… | Сделать |
|---|---|
| Увидеть математику в движении | [Открыть лабораторию](https://wild8highlander.github.io/rmt-llm-research/lab/live/) |
| Отправить ровно этот кадр | Скопировать ссылку в шапке — в URL живут все ручки и семя |
| Повторить у себя | `cd lab && npm install && npm run dev` |
| Сначала прочитать теорию | [Идея за 60 секунд](#-идея-за-60-секунд) → [монография M02](docs/monographs/M02_arxiv_preprint/) |

---

## ⌛ Идея за 60 секунд

Отнесёмтесь к ковариационной матрице скрытых состояний LLM как к матрице
плотности квантовой системы. Если модель лишь перемешивает случайные
ассоциации, спектр собственных чисел ложится на **объём Марченко–Пастура** —
чистый шум, циан на всех визуалах репозитория. Как только модель
воспроизводит что-то структурное, одно собственное число отрывается от
объёма и пересекает **порог BBP** — янтарный выброс, квантовый переход.
За критической длиной контекста **N_crit ≈ 114.55** авторегрессивная машина
математически вынуждена галлюцинировать, а давление полезности RLHF
приводит этот момент квадратично раньше (**β ≈ 0.5**, багровый коллапс).

| Символ | Значение | Смысл | Источник |
|--------|----------|-------|----------|
| θ_c | √q (= 0.3162 при q = 0.1) | Критическая сила сигнала BBP | [`bbp_transition.py`](src/rmt_llm/bbp_transition.py) |
| N_crit | **114.5488** | Критическое число токенов — галлюцинация становится неизбежной | `caputo_n_crit()` в [`caputo_fractional.py`](src/rmt_llm/caputo_fractional.py) |
| β | 0.5 | Параметр памяти Капуто — показатель коллапса при RLHF | [`constants.py`](src/rmt_llm/constants.py) |
| θ_b | 7.07° | Угол поворота из анализа регулярности Навье–Стокса | [`constants.py`](src/rmt_llm/constants.py) |
| γ₁ | 14.134725 | Первый нетривиальный нуль дзета-функции Римана | [`constants.py`](src/rmt_llm/constants.py) |
| 〈T_crit〉 | μ_eff^(−1/β) | Среднее время коллапса — в 4 раза быстрее при β = 0.5 | `caputo_mean_collapse_time()` |
| TW среднее / дисперсия | −1.7711 / 0.8132 | Моменты распределения Tracy–Widom F₂ на краю объёма | [`tracy_widom.py`](src/rmt_llm/tracy_widom.py) |

## 🧿 Три ключевые формулы

| Формула | Как читается | Реализация |
|---------|--------------|------------|
| ρ(λ) = √((λ₊ − λ)(λ − λ₋)) / (2πσ²λq),  λ± = σ²(1 ± √q)² | Плотность Марченко–Пастура — нулевая гипотеза «модель только смешивает случайные проекции» | [`marchenko_pastur.py`](src/rmt_llm/marchenko_pastur.py) |
| λ_max = σ²(1 + ϕ)(1 + q/ϕ)  при ϕ > √q | Переход BBP — спайк структурированного сигнала выходит из шумового объёма, непрерывно на пороге | [`bbp_transition.py`](src/rmt_llm/bbp_transition.py) |
| N_crit = γ₁ / (θ_b·π/180) ≈ 114.55 | Порог неизбежности галлюцинаций из дробной динамики Капуто | [`caputo_fractional.py`](src/rmt_llm/caputo_fractional.py) |
| 〈T_crit〉 = c·μ_eff^(−1/β),  β ≈ 0.5 | Ловушка полезности RLHF — дрейф квадратично ускоряет коллапс | [`caputo_fractional.py`](src/rmt_llm/caputo_fractional.py) |

## 🏆 Ключевые результаты

| ID | Направление | Результат | Закреплённое доказательство |
|----|-------------|-----------|----------------------------|
| R1 | Спектральная статистика | Спектры активаций следуют закону МП; собственное число отделяется ровно при ϕ > √q | `rmt-llm-verify verify` → 5/5 самопроверок (CI-гейт), 103 теста в [`src/rmt_llm/tests/`](src/rmt_llm/tests/) |
| R2 | Неизбежные галлюцинации | Десять независимых путей сходятся к N_crit ≈ 114.55 токенов | Наборы тестов Caputo/NHSE/EP + монография [`M06`](docs/monographs/M06_complex_hallucinations/) |
| R3 | Ловушка полезности RLHF | β = 0.5 ⇒ 〈T_crit〉 ∝ μ_eff⁻² — двойной дрейф RLHF, вчетверо быстрее коллапс | `caputo_mean_collapse_time(0.5) = 4.0` против `(1.0) = 1.0` + монография [`M05`](docs/monographs/M05_llm_analysis_merged/) |

---

## 🔍 Три исследовательских направления

1. **Спектральная статистика активаций LLM.** Ковариационные матрицы
   скрытых состояний GPT-2 ведут себя принципиально по-разному в режиме
   фактического воспроизведения и в режиме генерации. Переход BBP, границы
   Марченко–Пастура и флуктуации Tracy–Widom дают количественные маркеры
   когнитивного режима. · [`src/rmt_llm/`](src/rmt_llm/README.md) ·
   монографии [`M01`](docs/monographs/M01_spectral_analysis/) – [`M04`](docs/monographs/M04_blackgold_v2/)
2. **Неизбежные галлюцинации.** Десять независимых математических путей
   (операторная динамика, энтропия, EP-поверхности, квантовые каналы, NHSE,
   дробная память Капуто) сходятся к одному критическому числу токенов. ·
   монография [`M06`](docs/monographs/M06_complex_hallucinations/)
3. **Ловушка полезности.** RLHF создаёт искусственный дрейф в уравнении
   Фоккера–Планка: модель предпочитает «красиво соврать один раз», чем рискнуть
   циклом самокоррекции. · [`thermodynamics.py`](src/rmt_llm/thermodynamics.py) ·
   монография [`M05`](docs/monographs/M05_llm_analysis_merged/)

<p align="center">
  <picture>
    <source srcset="assets/visuals/thread-1-spectral-2x.avif" type="image/avif">
    <source srcset="assets/visuals/thread-1-spectral-2x.webp" type="image/webp">
    <img src="assets/anim/thread-1-loop.gif" width="720" loading="lazy" alt="Облако собственных чисел, принимающее форму полуокружности Марченко–Пастура; одно число отрывается за порогом и возвращается">
  </picture>
</p>
<p align="center"><sub><em>Направление 1 — переход BBP: когда собственное число покидает объём.</em></sub></p>

---

## ⚡ Быстрый старт

```bash
git clone https://github.com/wild8highlander/rmt-llm-research.git
cd rmt-llm-research
pip install -e ".[dev]"

rmt-llm-verify verify                  # гейт самопроверок: 5 модулей
pytest -v                              # 461 тест, ~35 с (487 с extras [bench])
```

| Хочу… | Команда |
|---|---|
| Прогнать все тесты Python | `make test` |
| Property-based тесты | `make test-hypothesis` |
| Бенчмарки производительности | `make test-bench` |
| Поднять документацию локально | `make docs-serve-mkdocs` |
| Запустить живую лабораторию | `cd lab && npm install && npm run dev` |
| Симулировать CI локально | `make ci` |

## 🧭 Куда идти дальше

| Хочу… | Время | Куда |
|---|---|---|
| 🕐 **понять суть** | 15 мин | [Идея за 60 секунд](#-идея-за-60-секунд) → [Ключевые результаты](#-ключевые-результаты) → монография [`M02`](docs/monographs/M02_arxiv_preprint/) |
| 🌆 **понять науку** | вечер | [Три направления](#-три-исследовательских-направления) → [`src/rmt_llm/`](src/rmt_llm/README.md) → [`M06`](docs/monographs/M06_complex_hallucinations/) |
| 🧪 **поиграть** | 5 мин | [Живая лаборатория](https://wild8highlander.github.io/rmt-llm-research/lab/live/) |
| 🛠 **запустить код** | 10 мин | [Быстрый старт](#-быстрый-старт) → `make verify-repo` |
| 🔬 **вмешаться в модель** | выходные | [Программа RCDA](#-программа-rcda-neural_lab) — формула, вшитая в веса |

---

## 🔬 Пакет верификации

`src/rmt_llm/` (Python) и `laboratory/julia/julia/RMTLLMVerify/` (Julia)
проверяют каждый математический объект теории — 103 теста в ядре на Python:

| Модуль | Содержание | Тесты |
|--------|------------|-------|
| `marchenko_pastur` | Плотность, границы, CDF, сэмплирование, преобразование Стильцеса | 19 |
| `bbp_transition` | Переход BBP, зазор сигнала, масштаб флуктуаций | 11 |
| `tracy_widom` | CDF/PDF F₂, моменты | 7 |
| `nhse` | Обмотка, сила кожи, сэмплирование, зазор | 13 |
| `caputo_fractional` | Время коллапса, дрейф RLHF, Фоккер–Планк, N_crit | 9 |
| `keating_snaith` | Скорректированная γ₁, поправка к N_crit | 8 |
| `ep_surfaces` | Чувствительность EP, эффекты округления | 9 |
| `thermodynamics` | Свободная энергия, цена Ландауэра, энтропия, RG-поток | 12 |
| Межмодульные | Согласованность между модулями | 7 |
| Регрессии | Закреплённые исправления (непрерывность BBP, сэмплер, …) | 8 |

```bash
rmt-llm-verify verify                 # самопроверка всех модулей
rmt-llm-verify bbp --theta 2.0        # положение выброса, суперкритичность?
make verify-repo                      # шлюз доказательств: MANIFEST.json
```

Каждое утверждение на этой странице проверяемо командой: `make verify-repo` —
для манифеста, `rmt-llm-verify verify` — для математики, `make test` — для
набора тестов (461 собраны, ~35 с), `make check-links` — для графа ссылок.

---

## 🧪 Исследовательская лаборатория

[`laboratory/`](laboratory/) — многоязычная лаборатория: **8 языков × 2
версии (EN + RU) = 16 кодовых баз**, интерактивное меню, бесконечная система
параметров, шесть сценариев и пять экспериментов. Подробности —
[`laboratory/README.md`](laboratory/README.md).

## 🩺 Программа RCDA (neural_lab)

Лаборатория не только наблюдает модели — она на них вмешивается. Программа
**RCDA** берёт реальную модель с измеримым дефектом (жадные петли
повторения), находит дефект спектрально и обучает формулу репозитория прямо
в весах: `pen = (vᵀh/‖v‖)² + β·relu(mse − cap)`.

| Пациент | Раунды | Итог |
|---------|---------|------|
| [`MNN-Pocket-0.3B`](neural_lab/MNN-Pocket-0.3B/README.md) (Qwen3 0.3B, 28L) | RCDA-1…5 | **ρ_bad 0.80 → 0.35 (−56%)**, TW-проход ×3 |
| [`Gemma3-1B-IT`](neural_lab/Gemma3-1B-IT/README.md) (Gemma3 1B, 26L) | RCDA-5/6/7 | штраф **−72% / −63% / −80%**, ρ_bad 0.94 → 0.88 при KL **0.002** |

**Начните отсюда:** [kit README](neural_lab/Gemma3-1B-IT/README.md) →
[отчёт RCDA-5](neural_lab/Gemma3-1B-IT/R%20-%20CDA%20%E2%80%94%205/Research/RCDA/RCDA5_REPORT.md) →
[отчёт RCDA-7](neural_lab/Gemma3-1B-IT/R%20-%20CDA%20%E2%80%94%207/Research/RCDA/RCDA7_REPORT.md).

---

## 📝 Документы

Сайт MkDocs Material собирается из [`docs/`](docs/) в строгом режиме и
деплоится автоматически: **https://wild8highlander.github.io/rmt-llm-research/**
Живая лаборатория публикуется тем же деплоем по адресу
[`/lab/`](https://wild8highlander.github.io/rmt-llm-research/lab/live/).

Монографии — 12 версий (M01–M06 × EN/RU): [`M01`](docs/monographs/M01_spectral_analysis/) ·
[`M02`](docs/monographs/M02_arxiv_preprint/) · [`M03`](docs/monographs/M03_blackgold_v1/) ·
[`M04`](docs/monographs/M04_blackgold_v2/) · [`M05`](docs/monographs/M05_llm_analysis_merged/) ·
[`M06`](docs/monographs/M06_complex_hallucinations/) · [русские версии](docs/monographs/ru/).

---

## ❓ Частые вопросы

<details>
<summary><b>Что это за проект?</b></summary>

Исследовательская программа, которая относится к ковариационной матрице
скрытых состояний LLM как к матрице плотности квантовой системы. Если спектр
следует закону Марченко–Пастура — модель смешивает случайные ассоциации;
если одно собственное число выходит из объёма — модель воспроизвела
структуру.
</details>

<details>
<summary><b>Это настоящая LLM?</b></summary>

Нет, и репозиторий не притворяется. Здесь теория (пакет `rmt_llm`),
TinyGPT (~2.5M параметров на чистом NumPy с ручным автодиффом) и программа
RCDA, применяющая формулу к настоящим моделям Hugging Face.
</details>

<details>
<summary><b>Почему формула BBP выглядит по-разному в разных местах?</b></summary>

Сверхкритическая ветка — классическая, непрерывная:
λ_max = σ²(1 + ϕ)(1 + q/ϕ), на пороге она совпадает с краем объёма.
Старая упрощённая ветка σ²(1 + θ²/q) на пороге была разрывной; она
сохранена как `bbp_lambda_max_legacy`, чтобы старые графики и логи
воспроизводились, а живая лаборатория печатает обе рядом.
</details>

<details>
<summary><b>Как проверить утверждение с этой страницы?</b></summary>

За каждой таблицей стоит команда: `make verify-repo` (манифест),
`rmt-llm-verify verify` (математика), `make test` (461 тестов, ~35 с),
`make check-links` (граф ссылок).
</details>

---

## 📖 Цитирование

```bibtex
@article{rmt-llm-research-2026,
  title   = {Spectral Statistics of LLM Activation Matrices: A Random Matrix Theory Approach to Cognitive Mode Detection},
  author  = {Isaev, Iskhak Hamzatovich},
  year    = {2026},
  journal = {Preprint},
  url     = {https://github.com/wild8highlander/rmt-llm-research}
}
```

Метаданные: [`CITATION.cff`](CITATION.cff) · DOI
[10.5281/zenodo.21825389](https://doi.org/10.5281/zenodo.21825389) · ORCID
[0009-0003-7299-0701](https://orcid.org/0009-0003-7299-0701).

## 🤝 Contributing

Мы рады вкладу любого размера — от правки опечатки до нового модуля RMT.
Подробности: [`CONTRIBUTING.md`](CONTRIBUTING.md).

```bash
make install-dev          # зависимости и pre-commit
make check                # быстрая локальная проверка
make ci                   # полная симуляция CI
```

## 📜 Лицензия

Работа лицензирована под **Proprietary All-Rights-Reserved License**: все
права принадлежат исключительно Искаху Хамзатовичу Исаеву. Полные условия —
в [LICENSE](./LICENSE). Лицензия CC BY-NC-SA 4.0 действовала для ранних
релизов; с версии, зафиксированной в [CHANGELOG.md](CHANGELOG.md), действуют
условия выше.

---

<p align="center">
  <sub>Сделано с ❤️ <a href="https://github.com/wild8highlander">Искахом Хамзатовичем Исаевым</a> · ORCID: <a href="https://orcid.org/0009-0003-7299-0701">0009-0003-7299-0701</a></sub>
</p>
