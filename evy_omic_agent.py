"""
omic_agent.py  —  OmicAgent Main Orchestrator
Author : Evy Simanjuntak (Member B)
Project: OmicAgent / DCS Cloud

Responsibilities:
    Classify user intent and route to the correct module:
        retrieve  →  OmicRetriever  (data search + download)
        analyze   →  OmicEnv        (QC + cluster + DE)
        annotate  →  OmicMeta       (cell-type standardisation)
        integrate →  OmicCross      (cross-species, handled by head team)
        env       →  OmicEnv        (package install only)

3 invocation modes (from PPT slide 5):
    1. Genpilot Chat  — skill loaded, natural-language input
    2. CLI            — python3 omic_agent.py --task "..."
    3. Offline        — dcs task run -i omic_agent.py -- --task "..."

Key improvements vs reference:
    - Intent classifier uses weighted scoring (avoids mis-routing)
    - Each intent handler is a clean private method
    - Report writer saves JSON + Markdown side by side
    - Graceful import: missing modules print a clear error instead of crashing
"""

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

WORK_DIR   = "/work/evysimanjuntak/omicagent_plan"
OUTPUT_DIR = f"{WORK_DIR}/output"
SCRIPTS_DIR = f"{WORK_DIR}/scripts"


# ---------------------------------------------------------------------------
# Intent classification
# ---------------------------------------------------------------------------

INTENT_KEYWORDS: dict[str, list[str]] = {
    "retrieve": [
        "find", "search", "retrieve", "get data", "download", "fetch",
        "look for", "locate", "where can i", "geo", "cngb", "stomics",
        "dataset", "paper", "publication",
    ],
    "analyze": [
        "analyze", "analyse", "cluster", "umap", "qc", "quality control",
        "normalize", "differential", " de ", "deg", "marker",
        "seurat", "scanpy", "pca", "dimension", "leiden",
    ],
    "annotate": [
        "annotate", "cell type", "celltype", "metadata", "label", "ontology",
        "standard", "unify", "map cell", "obs field", "po_id",
    ],
    "integrate": [
        "integrate", "cross-species", "cross species", "merge dataset",
        "saturn", "samap", "harmony", "arabidopsis.*rice", "rice.*arabidopsis",
        "ortholog", "multi.*species",
    ],
    "env": [
        "install", "setup env", "set up environment", "dependency",
        "package", "pip install", "conda install",
    ],
}


def classify_intent(task: str) -> str:
    """
    Score each intent by keyword hits and return the highest-scoring one.
    Ties broken by list order (retrieve > analyze > annotate > integrate > env).
    """
    task_lower = task.lower()
    scores: dict[str, int] = {intent: 0 for intent in INTENT_KEYWORDS}

    for intent, keywords in INTENT_KEYWORDS.items():
        for kw in keywords:
            if re.search(kw, task_lower):
                scores[intent] += 1

    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "retrieve"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_paths(text: str) -> list[str]:
    """Extract all absolute .h5ad file paths from a string."""
    return re.findall(r"(/[\w/.\-_]+\.h5ad)", text)


def _load_module(name: str):
    """Import a module from SCRIPTS_DIR. Returns None on failure."""
    sys.path.insert(0, SCRIPTS_DIR)
    try:
        import importlib
        return importlib.import_module(name)
    except ImportError as e:
        print(f"[OmicAgent] ⚠ Cannot import {name}: {e}")
        return None


# ---------------------------------------------------------------------------
# TaskOrchestrator
# ---------------------------------------------------------------------------

class TaskOrchestrator:
    """
    Routes a natural-language task to the appropriate module and
    collects results into a structured report.
    """

    def __init__(self):
        Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    # -- public ---------------------------------------------------------------

    def run(self, task: str) -> dict:
        intent = classify_intent(task)
        ts     = datetime.now().isoformat()

        print(f"\n[OmicAgent] ═══════════════════════════════════")
        print(f"[OmicAgent] Task   : {task}")
        print(f"[OmicAgent] Intent : {intent}")
        print(f"[OmicAgent] ═══════════════════════════════════")

        record = {"task": task, "intent": intent, "timestamp": ts, "steps": []}

        handler = {
            "retrieve":  self._handle_retrieve,
            "analyze":   self._handle_analyze,
            "annotate":  self._handle_annotate,
            "integrate": self._handle_integrate,
            "env":       self._handle_env,
        }.get(intent, self._handle_retrieve)

        handler(task, record)
        record["report"] = self._write_report(record)
        return record

    # -- intent handlers ------------------------------------------------------

    def _handle_retrieve(self, task: str, record: dict) -> None:
        mod = _load_module("omic_retriever")
        if not mod:
            record["steps"].append({"step": "retrieve", "status": "module_missing"})
            return

        api_key  = os.environ.get("LLM_API_KEY", "")
        api_base = os.environ.get("LLM_API_BASE", "https://api.genpilot.dcs.cloud")

        retriever = mod.OmicRetriever(api_key, api_base)
        result    = retriever.retrieve(task)
        record["steps"].append({"step": "retrieve", "status": "ok", **result})

        print(f"\n[OmicAgent] Found {result['total']} datasets")
        for r in result["results"][:5]:
            print(f"  • [{r['source']}] {r.get('accession','')} — {r.get('title','')[:60]}")

    def _handle_analyze(self, task: str, record: dict) -> None:
        paths = _extract_paths(task)
        if not paths:
            msg = "Please include an h5ad file path in your task, e.g. 'analyze /data/Os.h5ad'"
            print(f"[OmicAgent] ✗ {msg}")
            record["steps"].append({"step": "analyze", "status": "error", "message": msg})
            return

        mod = _load_module("omic_env")
        if not mod:
            record["steps"].append({"step": "analyze", "status": "module_missing"})
            return

        api_key  = os.environ.get("LLM_API_KEY", "")
        api_base = os.environ.get("LLM_API_BASE", "https://api.genpilot.dcs.cloud")

        env    = mod.OmicEnv(api_key, api_base)
        result = env.run(paths[0], task)
        record["steps"].append({"step": "analyze", **result})

    def _handle_annotate(self, task: str, record: dict) -> None:
        paths = _extract_paths(task)
        if not paths:
            msg = "Please include an h5ad path to annotate."
            print(f"[OmicAgent] ✗ {msg}")
            record["steps"].append({"step": "annotate", "status": "error", "message": msg})
            return

        mod = _load_module("omic_meta")
        if not mod:
            record["steps"].append({"step": "annotate", "status": "module_missing"})
            return

        api_key  = os.environ.get("LLM_API_KEY", "")
        api_base = os.environ.get("LLM_API_BASE", "https://api.genpilot.dcs.cloud")

        meta    = mod.OmicMeta(api_key, api_base)
        summary = meta.annotate(paths[0])
        record["steps"].append({
            "step":          "annotate",
            "status":        "ok",
            "source_column": summary.source_column,
            "n_unique":      summary.n_unique,
            "n_mapped":      summary.n_mapped,
            "n_unmapped":    summary.n_unmapped,
            "output_path":   summary.output_path,
        })

    def _handle_integrate(self, task: str, record: dict) -> None:
        """Cross-species integration — delegates to OmicCross (head team module)."""
        paths = _extract_paths(task)
        if len(paths) < 2:
            msg = "Please provide two h5ad paths for cross-species integration."
            print(f"[OmicAgent] ✗ {msg}")
            record["steps"].append({"step": "integrate", "status": "error", "message": msg})
            return

        mod = _load_module("omic_cross")
        if not mod:
            record["steps"].append({"step": "integrate", "status": "module_missing",
                                     "note": "omic_cross.py is maintained by the head team."})
            return

        from dataclasses import asdict
        datasets = [
            mod.DatasetSpec(name="dataset_A", file_path=paths[0]),
            mod.DatasetSpec(name="dataset_B", file_path=paths[1]),
        ]
        cross  = mod.OmicCross()
        result = cross.integrate_datasets(datasets, integration_method="harmony",
                                          cross_species=True)
        record["steps"].append({"step": "integrate", "status": "ok", **result})

    def _handle_env(self, task: str, record: dict) -> None:
        mod = _load_module("omic_env")
        if not mod:
            record["steps"].append({"step": "env", "status": "module_missing"})
            return
        ok = mod.ensure_core_packages()
        record["steps"].append({"step": "env", "status": "ok" if ok else "partial"})

    # -- report ---------------------------------------------------------------

    def _write_report(self, record: dict) -> str:
        ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
        base    = Path(OUTPUT_DIR) / f"omic_report_{ts}"

        # JSON
        json_path = f"{base}.json"
        with open(json_path, "w") as f:
            json.dump(record, f, indent=2, ensure_ascii=False, default=str)

        # Markdown
        md_path = f"{base}.md"
        lines = [
            "# OmicAgent Report",
            f"**Task:** {record['task']}",
            f"**Intent:** {record['intent']}",
            f"**Time:** {record['timestamp']}",
            "",
        ]
        for step in record.get("steps", []):
            step_name = step.get("step", "step").replace("_", " ").title()
            lines.append(f"## {step_name}")
            for k, v in step.items():
                if k == "step":
                    continue
                if isinstance(v, (dict, list)):
                    lines.append(f"**{k}:**\n```json\n{json.dumps(v, indent=2, default=str)}\n```")
                else:
                    lines.append(f"**{k}:** {v}")
            lines.append("")

        Path(md_path).write_text("\n".join(lines))
        print(f"\n[OmicAgent] Report saved: {md_path}")
        return md_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="OmicAgent — AI Scientist Agent for Plant Single-Cell Omics"
    )
    parser.add_argument(
        "--task", "-t", required=True,
        help=(
            'Natural-language task, e.g.:\n'
            '  "Find Arabidopsis leaf scRNA-seq with guard cells"\n'
            '  "Analyze /data/Os_1000cells.h5ad, run QC and clustering"\n'
            '  "Annotate /data/At.h5ad cell types"\n'
            '  "Integrate /data/At.h5ad and /data/Os.h5ad"'
        ),
    )
    args = parser.parse_args()

    agent  = TaskOrchestrator()
    result = agent.run(args.task)
    print(f"\n[OmicAgent] ✓ Done — report: {result.get('report', '')}")


if __name__ == "__main__":
    main()
