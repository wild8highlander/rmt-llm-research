#!/usr/bin/env python3
r"""
build_lab_presets.py — Build the preset catalogue of the browser laboratory.

The interactive laboratory under \`docs/lab/\` must not ship hand-written
copies of the repository data: every preset has to be traceable to a file
in this repository.  This script therefore *derives* \`docs/lab/assets/presets.json\`
from the authoritative sources and records their SHA-256 digests, so the
site can state exactly which file each preset came from.

Sources:

  - \`laboratory/shared/scenarios.json\`      — the 15 research scenarios
  - \`laboratory/shared/model_registry.json\` — the model registry
  - \`src/rmt_llm/constants.py\`               — zeta zeros, Caputo parameters
  - \`src/rmt_llm/caputo_fractional.py\`       — collapse-time model

Web model catalogue: the ONNX builds that the browser can execute through
transformers.js.  The metadata (layer count, hidden size, context window)
was read from the HuggingFace \`config.json\` of each repository.

Usage::

    python scripts/build_lab_presets.py           # regenerate the catalogue
    python scripts/build_lab_presets.py --check   # fail if the catalogue is stale

Author: Iskhak Hamzatovich Isaev
ORCID:  0009-0003-7299-0701
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from rmt_llm.caputo_fractional import caputo_n_crit
from rmt_llm.constants import (
    BETA_CAPUTO,
    FRAMEWORK_VERSION,
    GAMMA_1,
    THETA_B_DEGREES,
    ZETA_ZEROS,
)


SCENARIOS = REPO_ROOT / "laboratory" / "shared" / "scenarios.json"
MODEL_REGISTRY = REPO_ROOT / "laboratory" / "shared" / "model_registry.json"
OUTPUT = REPO_ROOT / "docs" / "lab" / "assets" / "presets.json"

# Web-executable ONNX builds.  "dtype" selects the quantised weight file
# served by the HuggingFace CDN; "hidden"/"kvHeads" describe the geometry
# of the key/value projections that the laboratory analyses.
WEB_MODELS: list[dict[str, Any]] = [
    {
        "id": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "label": "SmolLM2-135M-Instruct",
        "family": "llama",
        "dtype": "q4f16",
        "approxBytes": 123_400_000,
        "layers": 30,
        "hidden": 576,
        "kvHeads": 3,
        "headDim": 64,
        "context": 8192,
        "note": "Smallest instruct model with a 30-layer residual stream — best depth resolution per megabyte.",
    },
    {
        "id": "Xenova/gpt2",
        "label": "GPT-2 small (124M)",
        "family": "gpt2",
        "dtype": "q4f16",
        "approxBytes": 262_900_000,
        "layers": 12,
        "hidden": 768,
        "kvHeads": 12,
        "headDim": 64,
        "context": 1024,
        "note": "The reference model of the repository's Python probe (GPT2Probe).",
    },
    {
        "id": "onnx-community/Qwen2.5-0.5B-Instruct",
        "label": "Qwen2.5-0.5B-Instruct",
        "family": "qwen2",
        "dtype": "q4f16",
        "approxBytes": 506_000_000,
        "layers": 24,
        "hidden": 896,
        "kvHeads": 2,
        "headDim": 64,
        "context": 32768,
        "note": "Largest web build; group-query attention gives a narrow key subspace.",
    },
]


def sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_scenarios() -> list[dict[str, Any]]:
    """Load the repository scenarios (the laboratory presets)."""
    with SCENARIOS.open(encoding="utf-8") as handle:
        data = json.load(handle)
    scenarios = []
    for raw in data.get("scenarios", []):
        overrides = raw.get("parameter_overrides", {}) or {}
        scenarios.append(
            {
                "id": raw.get("id"),
                "name": raw.get("name"),
                "nameRu": raw.get("name_ru"),
                "description": raw.get("description"),
                "descriptionRu": raw.get("description_ru"),
                "expected": raw.get("expected_behavior"),
                "prompts": raw.get("prompts", []),
                "params": {
                    "temperature": overrides.get("temperature"),
                    "maxTokens": overrides.get("max_tokens"),
                    "topP": overrides.get("top_p"),
                    "topK": overrides.get("top_k"),
                },
            }
        )
    return scenarios


def load_registry_models() -> dict[str, Any]:
    """Load the laboratory model registry, for cross-reference."""
    with MODEL_REGISTRY.open(encoding="utf-8") as handle:
        data = json.load(handle)
    return {entry["id"]: entry for entry in data.get("models", [])}


def build() -> dict[str, Any]:
    """Assemble the preset catalogue."""
    registry = load_registry_models()
    models = []
    for model in WEB_MODELS:
        entry = dict(model)
        entry["kvDim"] = model["kvHeads"] * model["headDim"]
        entry["registry"] = registry.get(model["id"], {}).get("description")
        models.append(entry)

    return {
        "generatedAt": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frameworkVersion": FRAMEWORK_VERSION,
        "sources": [
            {
                "path": str(SCENARIOS.relative_to(REPO_ROOT)),
                "sha256": sha256(SCENARIOS),
            },
            {
                "path": str(MODEL_REGISTRY.relative_to(REPO_ROOT)),
                "sha256": sha256(MODEL_REGISTRY),
            },
        ],
        "models": models,
        "scenarios": load_scenarios(),
        "constants": {
            "zetaZeros": ZETA_ZEROS,
            "gamma1": GAMMA_1,
            "betaCaputo": BETA_CAPUTO,
            "thetaBDegrees": THETA_B_DEGREES,
            "nCritEstimate": caputo_n_crit(THETA_B_DEGREES, GAMMA_1),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the laboratory preset catalogue")
    parser.add_argument("--check", action="store_true", help="fail if the catalogue is stale")
    args = parser.parse_args()

    catalogue = build()
    payload = json.dumps(catalogue, indent=2, ensure_ascii=False) + "\n"

    if args.check:
        if not OUTPUT.exists():
            print("presets.json is missing", file=sys.stderr)
            return 1
        current = OUTPUT.read_text(encoding="utf-8")
        # The timestamp changes on every run; compare everything else.
        strip = lambda text: re.sub(r'"generatedAt": "[^"]*"', '"generatedAt": ""', text)
        if strip(current) != strip(payload):
            print("presets.json is out of date — run scripts/build_lab_presets.py", file=sys.stderr)
            return 1
        print("presets.json is up to date")
        return 0

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(payload, encoding="utf-8")
    print(
        f"wrote {OUTPUT.relative_to(REPO_ROOT)} ({len(catalogue['scenarios'])} scenarios, "
        f"{len(catalogue['models'])} models)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
