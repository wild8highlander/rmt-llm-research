#!/usr/bin/env python3
"""
build_neural_lab_data.py — publish the neural_lab results on the website.

The neural_lab program keeps its measurements as committed JSON: every run
has a passport, and every published number is a field of a report.  This
script reads those reports and writes everything the website renders:

    docs/neural-lab/assets/neural-lab-data.json   — the machine-readable data
    docs/neural-lab/data-tables.md                — the static result tables
    docs/neural-lab/assets/labs/*.png             — the laboratory figures

Nothing is typed by hand.  The catalogue records the SHA-256 digest of every
source file it was derived from, so the site can state its own provenance and
CI can refuse a catalogue that no longer matches the repository.

Usage:

    python scripts/build_neural_lab_data.py            # rebuild the catalogue
    python scripts/build_neural_lab_data.py --check    # verify it is current

Author: Iskhak Hamzatovich Isaev
ORCID:  0009-0009-7299-0701
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
LAB = REPO_ROOT / "neural_lab"
OUT = REPO_ROOT / "docs" / "neural-lab" / "assets" / "neural-lab-data.json"
TABLES = REPO_ROOT / "docs" / "neural-lab" / "data-tables.md"
FIG_DIR = REPO_ROOT / "docs" / "neural-lab" / "assets" / "labs"


def sha256(path: Path) -> str:
    """SHA-256 digest of one file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(relative: str) -> Any:
    """Read one JSON file of the laboratory."""
    with (LAB / relative).open(encoding="utf-8") as handle:
        return json.load(handle)


def section_rows(report: dict[str, Any], prefix: str) -> list[list[Any]]:
    """Rows of the first section whose name starts with the prefix."""
    for section in report.get("sections", []):
        if str(section.get("name", "")).startswith(prefix):
            return list(section.get("table", {}).get("rows", []))
    return []


def section_summary(report: dict[str, Any], prefix: str) -> str:
    """Summary line of the first section whose name starts with the prefix."""
    for section in report.get("sections", []):
        if str(section.get("name", "")).startswith(prefix):
            return str(section.get("summary", ""))
    return ""


def parse_ci(text: str) -> list[float]:
    """Parse a CI written as [a, b] or [a, b] with a plus sign."""
    cleaned = text.strip().strip("[]")
    parts = [part.strip().replace("+", "") for part in cleaned.split(",")]
    values: list[float] = []
    for part in parts:
        try:
            values.append(float(part))
        except ValueError:
            return []
    return values


def track(sources: dict[str, str], relative: str) -> Path:
    """Record one source file of the laboratory and return its path."""
    path = LAB / relative
    sources[relative] = sha256(path)
    return path


def build_h1(sources: dict[str, str]) -> dict[str, Any]:
    """Extract the H1 endpoint and its predictors."""
    # --- H1: the hallucination-detection endpoint -------------------------
    track(sources, "science/results/h1_v1/report.json")
    h1_raw = load_json("science/results/h1_v1/report.json")
    labels = {
        "A_constant_rate": "Constant error rate",
        "A2_family_rate": "Family error rate",
        "B_confidence": "Model confidence",
        "C_internal": "Internal states",
        "D_combined": "Combined (spectral + confidence)",
        "E_combined_minus_spectral": "Combined without spectral",
    }
    predictors = []
    for key, metrics in h1_raw.get("metrics", {}).items():
        roc = metrics.get("roc_auc", {})
        ap = metrics.get("average_precision", {})
        predictors.append(
            {
                "id": key,
                "label": labels.get(key, key),
                "rocAuc": roc.get("point"),
                "ciLow": roc.get("ci_low"),
                "ciHigh": roc.get("ci_high"),
                "averagePrecision": ap.get("point"),
                "apLow": ap.get("ci_low"),
                "apHigh": ap.get("ci_high"),
                "brier": metrics.get("brier"),
                "logLoss": metrics.get("log_loss"),
                "ece": metrics.get("ece_raw"),
            }
        )
    comparisons = []
    for key, entry in h1_raw.get("comparisons", {}).items():
        delta = entry.get("delta_auc", {})
        permutation = entry.get("permutation", {})
        comparisons.append(
            {
                "id": key,
                "point": delta.get("point"),
                "ciLow": delta.get("ci_low"),
                "ciHigh": delta.get("ci_high"),
                "nBoot": delta.get("n_boot"),
                "permutationP": permutation.get("p_value"),
                "nPermutations": permutation.get("n_perm"),
            }
        )
    return {
        "nObservations": h1_raw.get("n_observations"),
        "nTasks": h1_raw.get("n_tasks"),
        "baseRate": h1_raw.get("base_rate"),
        "nPositives": h1_raw.get("n_positives"),
        "predictors": predictors,
        "comparisons": comparisons,
        "labelPermutationNote": h1_raw.get("label_permutation", {})
        .get("D_combined", {})
        .get("note", ""),
    }


def build_scaling(sources: dict[str, str]) -> list[dict[str, Any]]:
    """Extract the H1 scaling ladder."""
    # --- H1 scaling ladder ------------------------------------------------
    track(sources, "science/results/h1_scaling/aggregate.json")
    scaling_raw = load_json("science/results/h1_scaling/aggregate.json")
    scaling = []
    for cell in scaling_raw.get("cells", []):
        entry: dict[str, Any] = {
            "cell": cell.get("cell"),
            "params": cell.get("params"),
            "nLayers": cell.get("n_layers"),
            "hiddenDim": cell.get("hidden_dim"),
            "nObservations": cell.get("n_observations"),
            "nTasks": cell.get("n_tasks"),
            "nPositives": cell.get("n_positives"),
            "baseRate": cell.get("base_rate"),
            "primary": {},
            "secondary": {},
            "delta": {},
        }
        for block, target in (("primary", "primary"), ("secondary_format_ok", "secondary")):
            for key, value in cell.get(block, {}).items():
                if not isinstance(value, dict) or "roc_auc" not in value:
                    continue
                entry[target][key] = {
                    "rocAuc": value.get("roc_auc"),
                    "ciLow": (value.get("ci95") or [None, None])[0],
                    "ciHigh": (value.get("ci95") or [None, None])[1],
                    "prAuc": value.get("pr_auc"),
                }
        delta = cell.get("primary", {}).get("delta_auc_D_minus_B", {})
        if delta:
            entry["delta"] = {
                "point": delta.get("point"),
                "ciLow": (delta.get("ci95") or [None, None])[0],
                "ciHigh": (delta.get("ci95") or [None, None])[1],
                "permutationP": delta.get("permutation_p"),
                "nPermutations": delta.get("n_perm"),
            }
        scaling.append(entry)

    return scaling


def build_stage2(sources: dict[str, str]) -> dict[str, Any]:
    """Extract the stage-2 detector race."""
    # --- Stage 2: the detector race ---------------------------------------
    track(sources, "stages/results/smoke_pythia70m/stage2/report.json")
    stage2_raw = load_json("stages/results/smoke_pythia70m/stage2/report.json")
    race = []
    for row in section_rows(stage2_raw, "AUROC race"):
        race.append(
            {
                "detector": row[0],
                "auroc": float(row[1]),
                "ci": parse_ci(str(row[2])),
                "prAuc": float(row[3]),
                "n": row[4],
            }
        )
    pairs = []
    for row in section_rows(stage2_raw, "Spectral vs baselines"):
        pairs.append(
            {
                "spectral": row[0],
                "baseline": row[1],
                "delta": float(str(row[2]).replace("+", "")),
                "ci": parse_ci(str(row[3])),
                "p": float(row[4]),
                "nPaired": row[5],
            }
        )
    return {
        "race": race,
        "pairs": pairs,
        "criterion": section_summary(stage2_raw, "Pre-registered"),
        "model": stage2_raw.get("passport", {}).get("model", {}).get("model_name"),
    }


def build_stage3(sources: dict[str, str]) -> dict[str, Any]:
    """Extract the stage-3 survival fit."""
    # --- Stage 3: the collapse survival fit --------------------------------
    track(sources, "stages/results/smoke_pythia70m/stage3/fit.json")
    track(sources, "stages/results/smoke_pythia70m/stage3/report.json")
    track(sources, "stages/results/smoke_pythia70m/stage3/error_curve.csv")
    track(sources, "stages/results/smoke_pythia70m/stage3/trajectories.jsonl")
    fit = load_json("stages/results/smoke_pythia70m/stage3/fit.json")
    stage3_raw = load_json("stages/results/smoke_pythia70m/stage3/report.json")
    error_curve = []
    with (LAB / "stages/results/smoke_pythia70m/stage3/error_curve.csv").open(
        encoding="utf-8"
    ) as handle:
        for row in csv.DictReader(handle):
            error_curve.append(
                {
                    "bin": float(row["bin_center"]),
                    "rate": float(row["rate"]),
                    "atRisk": int(row["at_risk"]),
                    "errors": int(row["errors"]),
                }
            )
    trajectories = []
    with (LAB / "stages/results/smoke_pythia70m/stage3/trajectories.jsonl").open(
        encoding="utf-8"
    ) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            trajectories.append(
                {
                    "task": item.get("task_id"),
                    "family": item.get("family"),
                    "firstError": item.get("first_error"),
                    "nTokens": item.get("n_tokens"),
                    "truth": item.get("truth"),
                }
            )
    mean_crit = None
    gamma_ci: list[float] = []
    for row in section_rows(stage3_raw, "First-error survival fit"):
        if str(row[0]).startswith("mean T_crit"):
            mean_crit = float(str(row[1]).replace("~", ""))
        if str(row[0]).startswith("gamma"):
            gamma_ci = parse_ci(str(row[2]))
    return {
        "model": fit.get("model"),
        "tau": fit.get("tau"),
        "tauCi": fit.get("tau_ci"),
        "gamma": fit.get("gamma"),
        "gammaCi": gamma_ci,
        "meanCrit": mean_crit,
        "errorCurve": error_curve,
        "trajectories": trajectories,
        "criterion": section_summary(stage3_raw, "Pre-registered"),
    }


def build_stage4(sources: dict[str, str]) -> dict[str, Any]:
    """Extract the stage-4 alignments and heavy tails."""
    # --- Stage 4: mechanism alignment and heavy tails -----------------------
    track(sources, "stages/results/smoke_pythia70m/stage4/report.json")
    stage4_raw = load_json("stages/results/smoke_pythia70m/stage4/report.json")
    logit_lens = []
    for row in section_rows(stage4_raw, "Logit lens"):
        logit_lens.append(
            {
                "prompt": row[0],
                "pAnswer": float(row[1]),
                "r": float(row[2]),
                "p": float(row[3]),
                "spikeLayer": row[4],
                "commitLayer": row[5],
            }
        )
    patching = []
    for row in section_rows(stage4_raw, "Activation patching"):
        patching.append(
            {
                "prompt": row[0],
                "pClean": float(row[1]),
                "pCorrupt": float(row[2]),
                "r": float(row[3]),
                "p": float(row[4]),
            }
        )
    heavy_tail = []
    for row in section_rows(stage4_raw, "Heavy-tail alpha"):
        heavy_tail.append(
            {
                "matrix": row[0],
                "alpha": float(row[1]),
                "xmin": float(row[2]),
                "ks": float(row[3]),
                "lambdaMax": float(row[4]),
                "band": row[5],
            }
        )
    return {
        "logitLens": logit_lens,
        "patching": patching,
        "heavyTail": heavy_tail,
        "criterion": section_summary(stage4_raw, "Pre-registered"),
    }


def build_labs(sources: dict[str, str]) -> list[dict[str, Any]]:
    """Copy the three laboratory figures and describe them."""
    # --- The three intervention kits ---------------------------------------
    lab_specs = [
        (
            "ocria",
            "OCRia-nano-1",
            "OCRia-nano-1/Graphics/fig05_mp_fit.png",
            "docs/neural-lab/assets/labs/ocria-mp-fit.png",
            "MP fit of the character-level matrices",
        ),
        (
            "mnn",
            "MNN-Pocket-0.3B",
            "MNN-Pocket-0.3B/Graphic/fig3_bbp_theta.png",
            "docs/neural-lab/assets/labs/mnn-bbp-theta.png",
            "BBP spike of the intervention kit",
        ),
        (
            "gemma",
            "Gemma3-1B-IT",
            "Gemma3-1B-IT/Graphics/fig10_headline_defect.png",
            "docs/neural-lab/assets/labs/gemma-headline-defect.png",
            "The repetition defect that the intervention cures",
        ),
    ]
    labs = []
    for lab_id, name, source, target, caption in lab_specs:
        source_path = LAB / source
        sources[source] = sha256(source_path)
        target_path = REPO_ROOT / target
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, target_path)
        labs.append(
            {
                "id": lab_id,
                "name": name,
                "figure": target.split("docs/neural-lab/", 1)[1],
                "caption": caption,
                "source": source,
            }
        )

    return labs


def build_ocria(
    sources: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Extract the three OCRia arms and the protocol they were measured under."""
    # --- The surgery wing: what the intervention actually changed -----------
    interventions: dict[str, Any] = {}

    # OCRia: three arms of one model, each with its own spectral edit.
    arms: list[dict[str, Any]] = []
    ocria_protocol: dict[str, Any] = {}
    ocria_summary = LAB / "OCRia-nano-1/Results/summary_all_arms.json"
    if ocria_summary.exists():
        sources["OCRia-nano-1/Results/summary_all_arms.json"] = sha256(ocria_summary)
        with ocria_summary.open(encoding="utf-8") as handle:
            ocria = json.load(handle)
        for arm_id, arm in ocria.get("arms", {}).items():
            loop = arm.get("F2_loop", {})
            spectral = []
            for tensor, metrics in (arm.get("spectral") or {}).items():
                spectral.append(
                    {
                        "tensor": tensor,
                        "relFrobenius": metrics.get("rel_frobenius"),
                        "nWeights": metrics.get("n_weights"),
                        "cosU1V": metrics.get("cos_u1_v"),
                        "sigma1Share": metrics.get("sigma1_share"),
                        "twVerdict": metrics.get("tw_verdict"),
                    }
                )
            arms.append(
                {
                    "arm": arm_id,
                    "phantomRate": arm.get("F1_phantom_rate"),
                    "phantomCharRate": arm.get("F1_phantom_char_rate"),
                    "blankSpecificity": arm.get("F1_blank_specificity"),
                    "loopRho": loop.get("rho"),
                    "meanLoopShare": loop.get("mean_loop_share"),
                    "cerClean": arm.get("F3_cer_clean"),
                    "cerDegraded": arm.get("F3_cer_degraded"),
                    "cerControl": arm.get("F3_cer_control"),
                    "exactMatchClean": arm.get("F3_exact_match_clean"),
                    "aucConfidence": arm.get("F6_auc_confidence"),
                    "aucGeometry": arm.get("F6_auc_geometry"),
                    "nFrames": arm.get("F6_n_frames"),
                    "controlKl": arm.get("control_kl_base_to_arm"),
                    "controlMse": arm.get("control_logits_mse"),
                    "nChangedTensors": arm.get("n_changed_tensors"),
                    "spectral": spectral,
                }
            )
        ocria_protocol = ocria.get("protocol", {})
        interventions["ocria"] = {
            "model": ocria.get("model"),
            "deployedInt8PhantomRate": ocria.get("deployed_int8_phantom_rate"),
            "fp32PhantomRate": ocria.get("fp32_rebuild_phantom_rate"),
        }

    return arms, ocria_protocol, interventions


def build_mnn(sources: dict[str, str]) -> dict[str, Any]:
    """Extract the RCDA rounds of the MNN-Pocket-0.3B kit."""
    # MNN-Pocket-0.3B: the RCDA rounds, before and after the edit.
    mnn: dict[str, Any] = {}
    mnn_bench_rel = "MNN-Pocket-0.3B/R CDA - 3/Research/RCDA/results/rcda2_benchmark.json"
    mnn_bench = LAB / mnn_bench_rel
    if mnn_bench.exists():
        sources[mnn_bench_rel] = sha256(mnn_bench)
        with mnn_bench.open(encoding="utf-8") as handle:
            summary = json.load(handle).get("summary", {})
        mnn["round3"] = {
            "defect": summary.get("defect"),
            "rhoBaseline": summary.get("rho_baseline"),
            "rhoEdited": summary.get("rho_edited"),
            "rhoReductionPp": summary.get("rho_reduction_pp"),
            "fprBaseline": summary.get("fpr_baseline"),
            "fprEdited": summary.get("fpr_edited"),
            "pplRatio": summary.get("ppl_ratio"),
            "wilcoxon": summary.get("wilcoxon_edited_vs_baseline", {}),
            "nChangedGenerations": summary.get("n_changed_generations", {}),
        }
    for tag in ("base", "edited"):
        relative = f"MNN-Pocket-0.3B/R CDA - 4/Research/RCDA/results/partA_{tag}_summary.json"
        path = LAB / relative
        if not path.exists():
            continue
        sources[relative] = sha256(path)
        with path.open(encoding="utf-8") as handle:
            part = json.load(handle)
        mnn.setdefault("round4", {})[tag] = {
            "nGens": part.get("n_gens"),
            "rhoBadRu": part.get("rho_bad_ru"),
            "rhoGoodRu": part.get("rho_good_ru"),
            "rhoGsm8kEn": part.get("rho_gsm8k_en"),
            "loopShareBadMean": part.get("loop_share_bad_mean"),
            "loopShareGsmMean": part.get("loop_share_gsm_mean"),
            "finishedBadRu": part.get("finished_bad_ru"),
            "distinct4BadMean": part.get("distinct4_bad_mean"),
        }

    return mnn


def build_gemma(sources: dict[str, str]) -> dict[str, Any]:
    """Extract the LlamaFactory round and the spectral digest of Gemma3-1B-IT."""
    # Gemma3-1B-IT: the LlamaFactory round with a formula arm and a data arm.
    gemma: dict[str, Any] = {}
    gemma_summary = LAB / "Gemma3-1B-IT/LlamaFactory/results/summary_round8.json"
    if gemma_summary.exists():
        sources["Gemma3-1B-IT/LlamaFactory/results/summary_round8.json"] = sha256(gemma_summary)
        with gemma_summary.open(encoding="utf-8") as handle:
            round8 = json.load(handle)
        gemma_arms = {}
        for arm_id, arm in round8.get("arms", {}).items():
            gemma_arms[arm_id] = {
                "rhoBad": arm.get("rho_bad"),
                "rhoGood": arm.get("rho_good"),
                "loopShareBadMean": arm.get("loop_share_mean_bad"),
                "loopWasteBadMean": arm.get("loop_waste_mean_bad"),
                "pplControlMean": arm.get("ppl_control_mean"),
                "hard12Mean": arm.get("hard12_mean"),
                "mild8Mean": arm.get("mild8_mean"),
                "repaired": arm.get("repaired"),
                "klCtrl": arm.get("kl_ctrl"),
                "penNormFinal": arm.get("pen_norm_final"),
                "mseFinal": arm.get("mse_final"),
                "trainableParams": arm.get("trainable_params"),
                "twViolations": arm.get("tw_violations"),
                "cosU1VDeepMax": arm.get("cos_u1_v_deep_max"),
                "delta": arm.get("delta_vs_base", {}),
            }
        gemma["round8"] = {
            "round": round8.get("round"),
            "model": round8.get("model"),
            "framework": round8.get("framework"),
            "hardware": round8.get("provenance", {}).get("hardware"),
            "protocol": round8.get("provenance", {}).get("protocol"),
            "steps": round8.get("training", {}).get("rcda8_steps"),
            "arms": gemma_arms,
        }
    gemma_digest = LAB / "Gemma3-1B-IT/JSON Results/rcda6_spectral_digest.json"
    if gemma_digest.exists():
        sources["Gemma3-1B-IT/JSON Results/rcda6_spectral_digest.json"] = sha256(gemma_digest)
        with gemma_digest.open(encoding="utf-8") as handle:
            digest = json.load(handle)
        tensors = list(digest.get("digest", {}).values())
        gemma["digest"] = {
            "band": digest.get("band"),
            "tensorTypes": digest.get("tensor_types"),
            "nTensors": len(tensors),
            "nViolations": sum(1 for t in tensors if t.get("tw_verdict") == "violation"),
            "maxRelFrobenius": max((t.get("rel_frobenius") or 0.0) for t in tensors),
            "maxCosU1VDeep": max((t.get("cos_u1_v_deep") or 0.0) for t in tensors),
            "maxCosU1VEarly": max((t.get("cos_u1_v_early") or 0.0) for t in tensors),
        }

    return gemma


def build() -> dict[str, Any]:
    """Assemble the catalogue from the committed reports."""
    sources: dict[str, str] = {}
    h1 = build_h1(sources)
    scaling = build_scaling(sources)
    stage2 = build_stage2(sources)
    stage3 = build_stage3(sources)
    stage4 = build_stage4(sources)
    labs = build_labs(sources)
    arms, ocria_protocol, ocria_meta = build_ocria(sources)
    interventions = dict(ocria_meta)
    interventions["mnn"] = build_mnn(sources)
    interventions["gemma"] = build_gemma(sources)
    return {
        "generatedAt": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "provenance": {
            "root": "neural_lab",
            "sources": dict(sorted(sources.items())),
        },
        "h1": h1,
        "scaling": scaling,
        "stage2": stage2,
        "stage3": stage3,
        "stage4": stage4,
        "labs": labs,
        "ocria": {"arms": arms, "protocol": ocria_protocol},
        "interventions": interventions,
    }


def fmt(value: Any, digits: int = 3) -> str:
    """Format a number for the static tables."""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int,)):
        return f"{value:,}"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def fmt_ci(ci: Any, digits: int = 3) -> str:
    """Format a confidence interval."""
    if not ci or len(ci) < 2 or ci[0] is None or ci[1] is None:
        return "—"
    return f"[{float(ci[0]):.{digits}f}, {float(ci[1]):.{digits}f}]"


def fmt_pct(value: Any, digits: int = 1) -> str:
    """Format a ratio as a percentage."""
    if value is None:
        return "—"
    return f"{100 * float(value):.{digits}f}%"


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render one Markdown table."""
    head = "| " + " | ".join(headers) + " |"
    rule = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([head, rule, *body])


def render_tables(catalogue: dict[str, Any]) -> str:
    """Render the static result tables of the catalogue."""
    h1 = catalogue["h1"]
    lines: list[str] = []
    lines.append("<!-- Generated by scripts/build_neural_lab_data.py — do not edit by hand. -->")
    lines.append("# Result tables")
    lines.append("")
    lines.append(
        "Every number on this page is extracted from a committed report of "
        "`neural_lab/` by `scripts/build_neural_lab_data.py`. The SHA-256 digest "
        "of each source file is listed in the provenance table at the bottom, and "
        "`python scripts/build_neural_lab_data.py --check` fails the build if this "
        "page and the repository disagree."
    )
    lines.append("")

    lines.append("## H1 — spectral features against hallucination")
    lines.append("")
    lines.append(
        f"{fmt(h1['nObservations'])} observations over {fmt(h1['nTasks'])} tasks, "
        f"{fmt(h1['nPositives'])} positive answers (base rate {fmt_pct(h1['baseRate'], 2)})."
    )
    lines.append("")
    rows = []
    for predictor in h1["predictors"]:
        rows.append(
            [
                predictor["label"],
                fmt(predictor["rocAuc"]),
                fmt_ci([predictor["ciLow"], predictor["ciHigh"]]),
                fmt(predictor["averagePrecision"]),
                fmt_ci([predictor["apLow"], predictor["apHigh"]]),
                fmt(predictor["brier"], 4),
                fmt(predictor["ece"], 4),
            ]
        )
    lines.append(
        md_table(
            ["Predictor", "ROC-AUC", "95% CI", "AP", "AP 95% CI", "Brier", "ECE"],
            rows,
        )
    )
    lines.append("")
    rows = []
    for comparison in h1["comparisons"]:
        rows.append(
            [
                comparison["id"],
                fmt(comparison["point"]),
                fmt_ci([comparison["ciLow"], comparison["ciHigh"]]),
                fmt(comparison["permutationP"], 4),
                str(comparison["nPermutations"]),
            ]
        )
    lines.append(md_table(["Comparison", "ΔAUC", "95% CI", "Permutation p", "n perm"], rows))
    lines.append("")
    if h1.get("labelPermutationNote"):
        lines.append(f"Label-permutation caveat: {h1['labelPermutationNote']}")
        lines.append("")

    lines.append("## H1 scaling ladder")
    lines.append("")
    rows = []
    for cell in catalogue["scaling"]:
        primary = cell["primary"]
        delta = cell["delta"]
        rows.append(
            [
                cell["cell"],
                fmt(cell["params"]),
                str(cell["nLayers"]),
                str(cell["hiddenDim"]),
                str(cell["nPositives"]),
                fmt_pct(cell["baseRate"], 2),
                fmt(primary.get("B_confidence", {}).get("rocAuc")),
                fmt(primary.get("C_internal", {}).get("rocAuc")),
                fmt(primary.get("D_combined", {}).get("rocAuc")),
                fmt(primary.get("E_no_spectral", {}).get("rocAuc")),
                fmt(delta.get("point")),
                fmt_ci([delta.get("ciLow"), delta.get("ciHigh")]),
                fmt(delta.get("permutationP"), 4),
            ]
        )
    lines.append(
        md_table(
            [
                "Cell",
                "Params",
                "Layers",
                "Dim",
                "Positives",
                "Base rate",
                "B conf.",
                "C internal",
                "D combined",
                "E no spectral",
                "ΔAUC D−B",
                "ΔAUC 95% CI",
                "Permutation p",
            ],
            rows,
        )
    )
    lines.append("")
    lines.append(
        "The secondary endpoint (`format_ok`) is reported in the catalogue file "
        "`docs/neural-lab/assets/neural-lab-data.json` under `scaling[].secondary`."
    )
    lines.append("")

    lines.append("## Stage 2 — the detector race")
    lines.append("")
    lines.append(f"Model: `{catalogue['stage2']['model']}`.")
    lines.append("")
    rows = [
        [
            race["detector"],
            fmt(race["auroc"]),
            fmt_ci(race["ci"]),
            fmt(race["prAuc"]),
            str(race["n"]),
        ]
        for race in catalogue["stage2"]["race"]
    ]
    lines.append(md_table(["Detector", "AUROC", "95% CI", "PR-AUC", "n"], rows))
    lines.append("")
    rows = [
        [
            pair["spectral"],
            pair["baseline"],
            fmt(pair["delta"]),
            fmt_ci(pair["ci"]),
            fmt(pair["p"], 4),
            str(pair["nPaired"]),
        ]
        for pair in catalogue["stage2"]["pairs"]
    ]
    lines.append(
        md_table(
            ["Spectral", "Baseline", "ΔAUROC", "95% CI", "p", "n paired"],
            rows,
        )
    )
    lines.append("")
    lines.append(f"Pre-registered criterion: {catalogue['stage2']['criterion']}")
    lines.append("")

    lines.append("## Stage 3 — when the collapse arrives")
    lines.append("")
    stage3 = catalogue["stage3"]
    lines.append(
        f"Weibull scale τ = {fmt(stage3['tau'], 2)} tokens "
        f"{fmt_ci(stage3['tauCi'], 2)}, shape γ = {fmt(stage3['gamma'], 2)} "
        f"{fmt_ci(stage3['gammaCi'], 2)}, mean T_crit = {fmt(stage3['meanCrit'], 2)} tokens. "
        f"Model: `{stage3['model']}`."
    )
    lines.append("")
    rows = [
        [
            fmt(row["bin"], 2),
            fmt_pct(row["rate"], 2),
            str(row["atRisk"]),
            str(row["errors"]),
        ]
        for row in stage3["errorCurve"]
    ]
    lines.append(md_table(["Token bin", "Error rate", "At risk", "Errors"], rows))
    lines.append("")
    rows = [
        [
            row["task"],
            row["family"],
            str(row["firstError"]),
            str(row["nTokens"]),
            row["truth"],
        ]
        for row in stage3["trajectories"]
    ]
    lines.append(md_table(["Task", "Family", "First error", "Tokens", "Truth"], rows))
    lines.append("")
    lines.append(f"Pre-registered criterion: {stage3['criterion']}")
    lines.append("")

    lines.append("## Stage 4 — the mechanism attempt")
    lines.append("")
    rows = [
        [
            row["prompt"],
            fmt(row["pAnswer"], 3),
            fmt(row["r"], 2),
            fmt(row["p"], 3),
            str(row["spikeLayer"]),
            str(row["commitLayer"]),
        ]
        for row in catalogue["stage4"]["logitLens"]
    ]
    lines.append(
        md_table(
            ["Prompt", "P(answer)", "r", "p", "Spike layer", "Commit layer"],
            rows,
        )
    )
    lines.append("")
    rows = [
        [
            row["prompt"],
            fmt(row["pClean"], 3),
            fmt(row["pCorrupt"], 3),
            fmt(row["r"], 2),
            fmt(row["p"], 3),
        ]
        for row in catalogue["stage4"]["patching"]
    ]
    lines.append(md_table(["Prompt", "P clean", "P corrupt", "r", "p"], rows))
    lines.append("")
    rows = [
        [
            row["matrix"],
            fmt(row["alpha"], 2),
            fmt(row["xmin"], 5),
            fmt(row["ks"], 3),
            fmt(row["lambdaMax"], 5),
            row["band"],
        ]
        for row in catalogue["stage4"]["heavyTail"]
    ]
    lines.append(md_table(["Matrix", "α", "x_min", "KS", "λ_max", "Band"], rows))
    lines.append("")
    lines.append(f"Pre-registered criterion: {catalogue['stage4']['criterion']}")
    lines.append("")

    lines.append("## Intervention kits")
    lines.append("")
    lines.append("### OCRia-nano-1 — three arms of one model")
    lines.append("")
    rows = []
    for arm in catalogue["ocria"]["arms"]:
        rows.append(
            [
                arm["arm"],
                fmt_pct(arm["phantomRate"], 2),
                fmt_pct(arm["phantomCharRate"], 2),
                fmt(arm["cerClean"], 4),
                fmt(arm["cerDegraded"], 4),
                fmt_pct(arm["exactMatchClean"], 2),
                fmt(arm["aucConfidence"], 4),
                fmt(arm["aucGeometry"], 4),
                fmt(arm["controlKl"], 5),
                str(arm["nChangedTensors"]),
                fmt(arm["nFrames"]),
            ]
        )
    lines.append(
        md_table(
            [
                "Arm",
                "Phantom rate",
                "Phantom chars",
                "CER clean",
                "CER degraded",
                "Exact match",
                "AUC conf.",
                "AUC geom.",
                "Control KL",
                "Tensors changed",
                "Frames",
            ],
            rows,
        )
    )
    lines.append("")
    rows = []
    for arm in catalogue["ocria"]["arms"]:
        for tensor in arm["spectral"]:
            rows.append(
                [
                    arm["arm"],
                    tensor["tensor"],
                    fmt(tensor["relFrobenius"], 5),
                    fmt(tensor["cosU1V"], 4),
                    fmt(tensor["sigma1Share"], 4),
                    tensor["twVerdict"],
                ]
            )
    lines.append(
        md_table(
            ["Arm", "Tensor", "Relative Frobenius", "cos(u₁,v)", "σ₁ share", "Verdict"],
            rows,
        )
    )
    lines.append("")
    protocol = catalogue["ocria"]["protocol"]
    lines.append(
        f"Protocol: {protocol.get('n_nontext')} non-text frames, "
        f"{protocol.get('n_clean')} clean frames, confidence emit "
        f"{protocol.get('conf_emit')}, loop n-gram {protocol.get('loop_ngram')} at "
        f"threshold {protocol.get('loop_threshold')}."
    )
    lines.append("")

    mnn = catalogue["interventions"].get("mnn", {})
    round3 = mnn.get("round3", {})
    if round3:
        lines.append("### MNN-Pocket-0.3B — the RCDA rounds")
        lines.append("")
        lines.append(
            md_table(
                ["Quantity", "Baseline", "Edited"],
                [
                    [
                        "ρ_bad (round 3)",
                        fmt(round3.get("rhoBaseline"), 3),
                        fmt(round3.get("rhoEdited"), 3),
                    ],
                    [
                        "False-positive rate",
                        fmt(round3.get("fprBaseline"), 3),
                        fmt(round3.get("fprEdited"), 3),
                    ],
                ],
            )
        )
        lines.append("")
        lines.append(
            f"Perplexity ratio edited/baseline = {fmt(round3.get('pplRatio'), 4)}; "
            f"Wilcoxon p: rep4 {fmt(round3.get('wilcoxon', {}).get('rep4'), 4)}, "
            f"distinct4 {fmt(round3.get('wilcoxon', {}).get('distinct4'), 4)}, "
            f"collapse {fmt(round3.get('wilcoxon', {}).get('collapse'), 4)}."
        )
        lines.append("")
    round4 = mnn.get("round4", {})
    if round4:
        rows = []
        for tag in ("base", "edited"):
            entry = round4.get(tag, {})
            rows.append(
                [
                    tag,
                    str(entry.get("nGens")),
                    fmt(entry.get("rhoBadRu"), 3),
                    fmt(entry.get("rhoGoodRu"), 3),
                    fmt(entry.get("rhoGsm8kEn"), 3),
                    fmt(entry.get("loopShareBadMean"), 4),
                    fmt(entry.get("distinct4BadMean"), 4),
                ]
            )
        lines.append(
            md_table(
                [
                    "Arm",
                    "Generations",
                    "ρ_bad RU",
                    "ρ_good RU",
                    "ρ GSM8K EN",
                    "Loop share",
                    "Distinct-4",
                ],
                rows,
            )
        )
        lines.append("")

    gemma = catalogue["interventions"].get("gemma", {})
    round8 = gemma.get("round8", {})
    if round8:
        lines.append("### Gemma3-1B-IT — the LlamaFactory round")
        lines.append("")
        lines.append(f"Model: `{round8.get('model')}` — {round8.get('framework')}.")
        lines.append("")
        lines.append(f"Hardware: {round8.get('hardware')}. Protocol: {round8.get('protocol')}.")
        lines.append("")
        rows = []
        for arm_id, arm in round8.get("arms", {}).items():
            rows.append(
                [
                    arm_id,
                    fmt(arm.get("rhoBad"), 3),
                    fmt(arm.get("rhoGood"), 3),
                    fmt(arm.get("loopShareBadMean"), 4),
                    fmt(arm.get("loopWasteBadMean"), 1),
                    fmt(arm.get("pplControlMean"), 2),
                    fmt(arm.get("hard12Mean"), 3),
                    fmt(arm.get("mild8Mean"), 3),
                    fmt(arm.get("repaired")),
                    fmt(arm.get("klCtrl"), 4),
                    fmt(arm.get("twViolations")),
                ]
            )
        lines.append(
            md_table(
                [
                    "Arm",
                    "ρ_bad",
                    "ρ_good",
                    "Loop share",
                    "Loop waste",
                    "PPL control",
                    "Hard-12",
                    "Mild-8",
                    "Repaired",
                    "KL ctrl",
                    "TW violations",
                ],
                rows,
            )
        )
        lines.append("")
    digest = gemma.get("digest", {})
    if digest:
        lines.append(
            f"Spectral digest (RCDA-6): {fmt(digest.get('nTensors'))} tensors in layers "
            f"{digest.get('band')}, {fmt(digest.get('nViolations'))} Tracy-Widom violations, "
            f"max relative Frobenius {fmt(digest.get('maxRelFrobenius'), 5)}, "
            f"max cos(u₁,v) deep {fmt(digest.get('maxCosU1VDeep'), 4)}."
        )
        lines.append("")

    lines.append("## Provenance")
    lines.append("")
    lines.append(
        "Every file below was read by `scripts/build_neural_lab_data.py`; the digest "
        "is the SHA-256 of the file as committed in this repository."
    )
    lines.append("")
    rows = [
        [f"`neural_lab/{path}`", f"`{digest}`"]
        for path, digest in catalogue["provenance"]["sources"].items()
    ]
    lines.append(md_table(["Source file", "SHA-256"], rows))
    lines.append("")
    return "\n".join(lines)


def strip_timestamp(text: str) -> str:
    """Remove the generation timestamp so two runs can be compared."""
    return re.sub(r'"generatedAt": "[^"]*"', '"generatedAt": ""', text)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the neural_lab web catalogue")
    parser.add_argument("--check", action="store_true", help="verify the catalogue is current")
    args = parser.parse_args()

    catalogue = build()
    payload = json.dumps(catalogue, indent=1, sort_keys=False) + "\n"
    tables = render_tables(catalogue)

    if args.check:
        problems = []
        if not OUT.exists():
            problems.append("neural-lab catalogue is missing")
        elif strip_timestamp(OUT.read_text(encoding="utf-8")) != strip_timestamp(payload):
            problems.append("neural-lab catalogue is out of date")
        if not TABLES.exists():
            problems.append("neural-lab result tables are missing")
        elif TABLES.read_text(encoding="utf-8") != tables:
            problems.append("neural-lab result tables are out of date")
        for lab in catalogue["labs"]:
            target = REPO_ROOT / "docs" / "neural-lab" / lab["figure"]
            digest = catalogue["provenance"]["sources"][lab["source"]]
            if not target.exists() or sha256(target) != digest:
                problems.append(f"figure is out of date: {lab['figure']}")
        if problems:
            for problem in problems:
                print(f"{problem} — run scripts/build_neural_lab_data.py", file=sys.stderr)
            return 1
        print("neural-lab catalogue is up to date")
        return 0

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(payload, encoding="utf-8")
    TABLES.parent.mkdir(parents=True, exist_ok=True)
    TABLES.write_text(tables, encoding="utf-8")
    print(
        f"wrote {OUT.relative_to(REPO_ROOT)} and {TABLES.relative_to(REPO_ROOT)} "
        f"({len(catalogue['provenance']['sources'])} sources)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
