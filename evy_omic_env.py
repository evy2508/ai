"""
omic_env.py  —  OmicAgent Environment Setup & Execution Engine
Author : Evy Simanjuntak (Member B)
Project: OmicAgent / DCS Cloud

Responsibilities:
    1. Read dataset metadata from h5ad / rds / gef files
    2. Recommend and install required analysis packages
    3. Generate QC + clustering + DE analysis scripts via LLM or templates
    4. Execute scripts online (Pod) or dispatch offline (dcs task run)

Key fixes vs reference implementation:
    - DataMetaReader falls back to direct anndata read when dcs preview is unavailable
    - EnvManager installs into the system Python (no isolated venv needed on DCS Cloud)
    - ExecutionEngine uses correct Python binary path
    - All boolean var columns converted to str before h5ad write
"""

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SOFTWARE_BASE   = "/home/evysimanjuntak/software"
WORK_BASE       = "/work/evysimanjuntak/omicagent_plan"
OUTPUT_BASE     = f"{WORK_BASE}/output"
R_BINARY        = "/home/evysimanjuntak/software/bin/R"   # installed via conda-forge

# Packages confirmed working on this pod (Python 3.12.3)
CORE_PACKAGES = [
    "scanpy",
    "anndata",
    "pandas",
    "numpy",
    "matplotlib",
    "seaborn",
    "umap-learn",
    "leidenalg",
    "scipy",
    "scikit-learn",
    "scikit-misc",     # required by scanpy HVG (seurat flavor)
    "python-igraph",
    "harmonypy",
    "python-pptx",
]

OPTIONAL_PACKAGES = {
    "saturn":   "saturn-sc",          # cross-species (SATURN)
    "samap":    "samap==1.0.16",      # cross-species (SAMap)
    "scvi":     "scvi-tools",         # variational integration
    "bbknn":    "bbknn",              # batch correction alternative
    "GEOparse": "GEOparse",           # GEO data download
}


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass
class DataMetaInfo:
    """Metadata extracted from a single-cell dataset file."""
    file_path:   str
    file_type:   str  = ""       # h5ad | rds | gef | h5
    n_obs:       int  = 0        # number of cells
    n_vars:      int  = 0        # number of genes/features
    obs_columns: list = field(default_factory=list)
    assay_type:  str  = ""       # scRNA-seq | snRNA-seq | spatial | …
    species:     str  = ""       # inferred species


@dataclass
class ToolSpec:
    """A single Python package to install."""
    name:           str
    pip_name:       str  = ""    # pip install target (may differ from import name)
    version:        str  = ""    # pin version if needed
    install_method: str  = "pip" # pip | conda


@dataclass
class AnalysisPlan:
    """Everything needed to run one analysis task."""
    task_id:        str
    tools:          list
    script_path:    str
    output_dir:     str
    execution_mode: str = "online"   # online | offline


# ---------------------------------------------------------------------------
# 1. DataMetaReader
# ---------------------------------------------------------------------------

class DataMetaReader:
    """
    Reads file metadata to inform tool selection and script generation.

    Strategy (in order):
      1. Detect file type from extension
      2. Try `dcs preview info` for structured output
      3. Fall back to reading h5ad directly with anndata (most reliable)
      4. Optionally ask LLM to infer species / assay from obs column names
    """

    def __init__(self, llm_api_key: str = "", llm_api_base: str = ""):
        self.llm_api_key  = llm_api_key
        self.llm_api_base = llm_api_base

    # -- public ---------------------------------------------------------------

    def read(self, file_path: str) -> DataMetaInfo:
        meta = DataMetaInfo(file_path=file_path)
        meta.file_type = self._detect_type(file_path)

        # Try dcs preview first (may not be available in all pods)
        dcs_out = self._dcs_preview(file_path)
        if dcs_out:
            self._parse_dcs_output(dcs_out, meta)

        # If dcs preview gave no useful data, read h5ad directly
        if meta.n_obs == 0 and meta.file_type == "h5ad":
            self._read_h5ad_direct(file_path, meta)

        # LLM species inference from obs columns (only if API key is set)
        if meta.obs_columns and self.llm_api_key:
            self._llm_infer_species(meta)
        elif meta.obs_columns and not self.llm_api_key:
            meta.species = self._heuristic_species(meta.obs_columns)

        print(f"[DataMetaReader] {meta.file_type} | {meta.n_obs} cells | "
              f"{meta.n_vars} genes | species: {meta.species or 'unknown'}")
        return meta

    # -- private helpers ------------------------------------------------------

    def _detect_type(self, path: str) -> str:
        p = path.lower()
        if p.endswith(".h5ad"):    return "h5ad"
        if p.endswith(".rds"):     return "rds"
        if p.endswith(".gef"):     return "gef"
        if p.endswith(".h5"):      return "h5"
        return "unknown"

    def _dcs_preview(self, file_path: str) -> str:
        try:
            result = subprocess.run(
                ["dcs", "preview", "info", "-p", file_path],
                capture_output=True, text=True, timeout=30
            )
            return result.stdout if result.returncode == 0 else ""
        except Exception:
            return ""

    def _parse_dcs_output(self, output: str, meta: DataMetaInfo) -> None:
        """Extract n_obs, n_vars, obs columns from dcs preview text."""
        for line in output.splitlines():
            line = line.strip()
            low  = line.lower()
            if "n_obs" in low:
                try:
                    meta.n_obs = int(line.split(":")[-1].strip())
                except ValueError:
                    pass
            elif "n_vars" in low:
                try:
                    meta.n_vars = int(line.split(":")[-1].strip())
                except ValueError:
                    pass
            elif "obs" in low and ("column" in low or "/" in line):
                # Column names sometimes listed after "obs:"
                col = line.split()[-1].strip("/").strip()
                if col and col not in meta.obs_columns:
                    meta.obs_columns.append(col)

    def _read_h5ad_direct(self, file_path: str, meta: DataMetaInfo) -> None:
        """Directly read h5ad with anndata (backed mode = low memory)."""
        try:
            import anndata as ad
            adata = ad.read_h5ad(file_path, backed="r")
            meta.n_obs       = adata.n_obs
            meta.n_vars      = adata.n_vars
            meta.obs_columns = list(adata.obs.columns)
            adata.file.close()
        except Exception as e:
            print(f"[DataMetaReader] Direct h5ad read failed: {e}")

    def _heuristic_species(self, obs_columns: list) -> str:
        """Guess species from column names without LLM."""
        cols_joined = " ".join(obs_columns).upper()
        if "AT" in cols_joined or "ARABIDOPSIS" in cols_joined:
            return "Arabidopsis thaliana"
        if "OS" in cols_joined or "RICE" in cols_joined or "ORYZA" in cols_joined:
            return "Oryza sativa"
        if "ZM" in cols_joined or "MAIZE" in cols_joined or "ZEA" in cols_joined:
            return "Zea mays"
        return ""

    def _llm_infer_species(self, meta: DataMetaInfo) -> None:
        """Ask LLM to infer species + assay type from obs column names."""
        try:
            import requests
            prompt = (
                f"Given these obs column names from a single-cell dataset, "
                f"infer the species and assay type.\n\n"
                f"Columns: {', '.join(meta.obs_columns[:20])}\n"
                f"File type: {meta.file_type}\n\n"
                f'Return JSON only: {{"species": "...", "assay_type": "..."}}'
            )
            resp = requests.post(
                f"{self.llm_api_base}/v1/chat/completions",
                json={
                    "model": "claude-sonnet-4-6",
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 200,
                    "temperature": 0.1,
                },
                headers={"Authorization": f"Bearer {self.llm_api_key}"},
                timeout=20,
            )
            if resp.status_code == 200:
                text = resp.json()["choices"][0]["message"]["content"]
                text = text.strip().lstrip("```json").rstrip("```").strip()
                data = json.loads(text)
                meta.species    = data.get("species", "")
                meta.assay_type = data.get("assay_type", "")
        except Exception as e:
            print(f"[DataMetaReader] LLM inference failed: {e}")


# ---------------------------------------------------------------------------
# 2. ToolRecommender
# ---------------------------------------------------------------------------

class ToolRecommender:
    """
    Recommends Python packages based on dataset size and task keywords.
    Always includes core packages; adds optional ones based on task description.
    """

    def recommend(self, meta: DataMetaInfo, task: str = "") -> list[ToolSpec]:
        tools = [ToolSpec(name=p, pip_name=p) for p in CORE_PACKAGES]

        task_lower = task.lower()

        if any(kw in task_lower for kw in ["harmony", "integrat", "merge", "batch"]):
            tools.append(ToolSpec("harmonypy", "harmonypy"))

        if any(kw in task_lower for kw in ["bbknn"]):
            tools.append(ToolSpec("bbknn", "bbknn"))

        if any(kw in task_lower for kw in ["saturn", "cross-species", "cross species"]):
            tools.append(ToolSpec("saturn", OPTIONAL_PACKAGES["saturn"]))

        if any(kw in task_lower for kw in ["samap", "homolog"]):
            tools.append(ToolSpec("samap", OPTIONAL_PACKAGES["samap"]))

        if any(kw in task_lower for kw in ["scvi", "variational"]):
            tools.append(ToolSpec("scvi-tools", OPTIONAL_PACKAGES["scvi"]))

        # Large datasets benefit from scVI speed
        if meta.n_obs > 50_000:
            tools.append(ToolSpec("scvi-tools", OPTIONAL_PACKAGES["scvi"]))

        # Deduplicate by pip_name
        seen = set()
        unique = []
        for t in tools:
            if t.pip_name not in seen:
                seen.add(t.pip_name)
                unique.append(t)

        return unique


# ---------------------------------------------------------------------------
# 3. PackageInstaller
# ---------------------------------------------------------------------------

class PackageInstaller:
    """
    Installs Python packages via pip into the current environment.
    DCS Cloud pods share one Python environment per user, so we install
    system-wide (no venv needed) using the active Python binary.
    """

    def install(self, tools: list[ToolSpec]) -> dict:
        """Install all tools. Returns {package_name: status} dict."""
        results = {}
        pip_targets = []

        for tool in tools:
            target = tool.pip_name
            if tool.version:
                target = f"{target}=={tool.version}"
            pip_targets.append((tool.name, target))

        for name, target in pip_targets:
            print(f"[PackageInstaller] Installing {target} ...")
            status = self._pip_install(target)
            results[name] = status
            icon = "✓" if status == "ok" else "✗"
            print(f"  {icon} {name}: {status}")

        return results

    def verify(self, package_name: str) -> bool:
        """Check whether a package can be imported."""
        result = subprocess.run(
            [sys.executable, "-c", f"import {package_name}"],
            capture_output=True, timeout=10
        )
        return result.returncode == 0

    def _pip_install(self, target: str) -> str:
        try:
            result = subprocess.run(
                [sys.executable, "-m", "pip", "install", target, "-q",
                 "--exists-action", "i"],
                capture_output=True, text=True, timeout=300
            )
            return "ok" if result.returncode == 0 else f"failed: {result.stderr[-120:]}"
        except subprocess.TimeoutExpired:
            return "timeout"
        except Exception as e:
            return f"error: {e}"


# ---------------------------------------------------------------------------
# 4. ScriptGenerator
# ---------------------------------------------------------------------------

class ScriptGenerator:
    """
    Generates a complete scanpy analysis script (QC → normalize → HVG →
    PCA → UMAP → Leiden → DE markers) for a given h5ad file.

    Uses LLM when API key is available; otherwise falls back to a
    well-tested template that handles Arabidopsis and Rice data correctly.
    """

    def __init__(self, llm_api_key: str = "", llm_api_base: str = ""):
        self.llm_api_key  = llm_api_key
        self.llm_api_base = llm_api_base

    def generate(self, meta: DataMetaInfo, task: str, output_dir: str) -> str:
        """Return Python script content as a string."""
        if self.llm_api_key:
            script = self._llm_generate(meta, task, output_dir)
            if script and "import scanpy" in script:
                return script
        return self._template_generate(meta, output_dir)

    # -- LLM path -------------------------------------------------------------

    def _llm_generate(self, meta: DataMetaInfo, task: str, output_dir: str) -> str:
        try:
            import requests
            system = (
                "You are a plant single-cell omics expert. "
                "Generate a complete, runnable Python script using scanpy. "
                "Return only Python code — no markdown fences, no explanations."
            )
            user = (
                f"Dataset: {meta.file_path}\n"
                f"File type: {meta.file_type}\n"
                f"Cells: {meta.n_obs}, Genes: {meta.n_vars}\n"
                f"obs columns: {', '.join(meta.obs_columns[:20])}\n"
                f"Species: {meta.species}\n"
                f"Task: {task}\n"
                f"Output dir: {output_dir}\n\n"
                "Write a standard pipeline: QC → normalize → HVG → PCA → "
                "neighbors → UMAP → Leiden → rank_genes_groups. "
                "Save UMAP PNG and result.h5ad to output_dir."
            )
            resp = requests.post(
                f"{self.llm_api_base}/v1/chat/completions",
                json={
                    "model": "claude-sonnet-4-6",
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user",   "content": user},
                    ],
                    "max_tokens": 4000,
                    "temperature": 0.2,
                },
                headers={"Authorization": f"Bearer {self.llm_api_key}"},
                timeout=60,
            )
            resp.raise_for_status()
            code = resp.json()["choices"][0]["message"]["content"].strip()
            # Strip accidental markdown fences
            if code.startswith("```"):
                code = code.split("\n", 1)[1].rsplit("```", 1)[0]
            return code
        except Exception as e:
            print(f"[ScriptGenerator] LLM generation failed: {e}")
            return ""

    # -- Template path --------------------------------------------------------

    def _template_generate(self, meta: DataMetaInfo, output_dir: str) -> str:
        """
        Hardened template that works with Arabidopsis and Rice h5ad files.
        Mitochondrial prefixes: ATMG / ATCG (Arabidopsis), OsMG (Rice), MT- (general).
        """
        species    = meta.species or "unknown"
        file_path  = meta.file_path

        return f'''\
"""
OmicAgent — Auto-generated analysis script
Species   : {species}
Input     : {file_path}
Generated : {datetime.now().isoformat()}
Author    : omic_env.py (Evy Simanjuntak)
"""
import warnings
warnings.filterwarnings("ignore")

import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

# ── Config ────────────────────────────────────────────────────────────────────
INPUT_PATH  = "{file_path}"
OUTPUT_DIR  = "{output_dir}"
RANDOM_SEED = 42
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 1. Load ───────────────────────────────────────────────────────────────────
print("Step 1/8 — Loading data...")
adata = sc.read_h5ad(INPUT_PATH)
print(f"  Loaded: {{adata.n_obs}} cells × {{adata.n_vars}} genes")
print(f"  obs columns: {{list(adata.obs.columns)}}")

# ── 2. QC ─────────────────────────────────────────────────────────────────────
print("Step 2/8 — Quality control...")
# Mark mitochondrial genes (handles Arabidopsis ATMG/ATCG and Rice OsMG)
adata.var["mito"] = adata.var_names.str.upper().str.startswith(
    ("MT-", "ATMG", "ATCG", "OSMG")
)
sc.pp.calculate_qc_metrics(
    adata, qc_vars=["mito"], percent_top=None, log1p=False, inplace=True
)

# QC plots
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
adata.obs["n_genes_by_counts"].hist(bins=50, ax=axes[0])
axes[0].set_title("Genes per cell")
adata.obs["total_counts"].hist(bins=50, ax=axes[1])
axes[1].set_title("UMI counts per cell")
adata.obs["pct_counts_mito"].hist(bins=50, ax=axes[2])
axes[2].set_title("% Mitochondrial")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "qc_metrics.png"), dpi=120, bbox_inches="tight")
plt.close()
print("  QC plot saved: qc_metrics.png")

# Filter cells
before = adata.n_obs
sc.pp.filter_cells(adata, min_genes=200)
sc.pp.filter_genes(adata, min_cells=3)
adata = adata[adata.obs["n_genes_by_counts"] < 5000].copy()
adata = adata[adata.obs["pct_counts_mito"] < 20].copy()
print(f"  Cells after QC: {{adata.n_obs}} (removed {{before - adata.n_obs}})")

# ── 3. Normalize ──────────────────────────────────────────────────────────────
print("Step 3/8 — Normalizing...")
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.raw = adata.copy()

# ── 4. Highly variable genes ──────────────────────────────────────────────────
print("Step 4/8 — Selecting HVGs...")
sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="seurat")
adata = adata[:, adata.var.highly_variable].copy()
print(f"  HVGs selected: {{adata.n_vars}}")

# ── 5. PCA ────────────────────────────────────────────────────────────────────
print("Step 5/8 — PCA...")
sc.pp.scale(adata, max_value=10)
sc.tl.pca(adata, n_comps=30, svd_solver="arpack", random_state=RANDOM_SEED)

# ── 6. Neighbors + UMAP ───────────────────────────────────────────────────────
print("Step 6/8 — Neighbors + UMAP...")
sc.pp.neighbors(adata, n_neighbors=15, n_pcs=30, random_state=RANDOM_SEED)
sc.tl.umap(adata, random_state=RANDOM_SEED)
sc.tl.leiden(adata, resolution=0.5, random_state=RANDOM_SEED, key_added="leiden")
print(f"  Clusters: {{adata.obs['leiden'].nunique()}}")

# ── 7. Visualize ──────────────────────────────────────────────────────────────
print("Step 7/8 — Plotting UMAPs...")
sc.set_figure_params(dpi=120, facecolor="white")

sc.pl.umap(adata, color="leiden", legend_loc="on data",
           title=f"UMAP — Leiden clusters ({species})", show=False)
plt.savefig(os.path.join(OUTPUT_DIR, "umap_leiden.png"), bbox_inches="tight")
plt.close()

# Plot cell type column if it exists
for col in ["cell_type_standard", "cell_type", "CellType", "celltype", "cluster_names"]:
    if col in adata.obs.columns:
        sc.pl.umap(adata, color=col, title=f"UMAP — {{col}}", show=False)
        plt.savefig(
            os.path.join(OUTPUT_DIR, f"umap_{{col}}.png"), bbox_inches="tight"
        )
        plt.close()
        print(f"  Cell-type UMAP saved: umap_{{col}}.png")
        break

# ── 8. DE markers + save ──────────────────────────────────────────────────────
print("Step 8/8 — Differential expression + saving...")
sc.tl.rank_genes_groups(adata, "leiden", method="wilcoxon", key_added="de_leiden")

markers_df = sc.get.rank_genes_groups_df(adata, group=None, key="de_leiden")
markers_df.to_csv(os.path.join(OUTPUT_DIR, "DE_markers.csv"), index=False)

# Fix: convert any boolean var columns to string before writing h5ad
for col in adata.var.columns:
    if adata.var[col].dtype == bool:
        adata.var[col] = adata.var[col].astype(str)

out_h5ad = os.path.join(OUTPUT_DIR, "result.h5ad")
adata.write_h5ad(out_h5ad)

print(f"\\n✓ Analysis complete!")
print(f"  Cells : {{adata.n_obs}}")
print(f"  Genes : {{adata.n_vars}}")
print(f"  Clusters: {{adata.obs['leiden'].nunique()}}")
print(f"  Output: {{OUTPUT_DIR}}")
'''


# ---------------------------------------------------------------------------
# 5. ExecutionEngine
# ---------------------------------------------------------------------------

class ExecutionEngine:
    """
    Runs an analysis script either online (direct subprocess) or
    dispatches it to DCS Cloud offline queue for large/GPU workloads.

    Threshold: files > 5 GB are automatically dispatched offline.
    """

    LARGE_FILE_GB = 5.0

    def run(self, plan: AnalysisPlan) -> dict:
        """Execute the plan. Returns a result dict with status and logs."""
        if plan.execution_mode == "offline" or self._is_large(plan.script_path):
            return self._dispatch_offline(plan)
        return self._run_online(plan)

    # -- online ---------------------------------------------------------------

    def _run_online(self, plan: AnalysisPlan) -> dict:
        print(f"[ExecutionEngine] Running online: {Path(plan.script_path).name}")
        try:
            result = subprocess.run(
                [sys.executable, "-u", plan.script_path],
                capture_output=True, text=True, timeout=3600,
                cwd=WORK_BASE
            )
            status = "ok" if result.returncode == 0 else "failed"
            return {
                "mode":       "online",
                "status":     status,
                "task_id":    plan.task_id,
                "script":     plan.script_path,
                "output_dir": plan.output_dir,
                "stdout":     result.stdout[-2000:],
                "stderr":     result.stderr[-800:],
            }
        except subprocess.TimeoutExpired:
            return {"mode": "online", "status": "timeout", "task_id": plan.task_id}
        except Exception as e:
            return {"mode": "online", "status": "error", "error": str(e)}

    # -- offline --------------------------------------------------------------

    def _dispatch_offline(self, plan: AnalysisPlan) -> dict:
        print(f"[ExecutionEngine] Dispatching offline (large data): {plan.task_id}")
        cmd = f'dcs task run -i "{plan.script_path}"'

        # Save dispatch command for reference
        dispatch_file = Path(plan.output_dir) / "dcs_dispatch.sh"
        dispatch_file.write_text(f"#!/bin/bash\n{cmd}\n")

        result = subprocess.run(
            cmd, shell=True, capture_output=True, text=True, timeout=30
        )
        return {
            "mode":         "offline",
            "status":       "dispatched",
            "task_id":      plan.task_id,
            "script":       plan.script_path,
            "dispatch_cmd": cmd,
            "dcs_output":   result.stdout,
        }

    def _is_large(self, script_path: str) -> bool:
        """Heuristic: check if the h5ad referenced in the script is large."""
        try:
            text = Path(script_path).read_text()
            for line in text.splitlines():
                if "INPUT_PATH" in line and "=" in line:
                    h5ad_path = line.split("=")[-1].strip().strip('"')
                    size_gb = Path(h5ad_path).stat().st_size / 1e9
                    return size_gb > self.LARGE_FILE_GB
        except Exception:
            pass
        return False


# ---------------------------------------------------------------------------
# 6. OmicEnv  (main entry point)
# ---------------------------------------------------------------------------

class OmicEnv:
    """
    Top-level coordinator for environment setup and script execution.

    Full pipeline:
        read metadata  →  recommend tools  →  install packages
        →  generate script  →  execute (online or offline)
    """

    def __init__(self, llm_api_key: str = "", llm_api_base: str = ""):
        self.meta_reader  = DataMetaReader(llm_api_key, llm_api_base)
        self.recommender  = ToolRecommender()
        self.installer    = PackageInstaller()
        self.script_gen   = ScriptGenerator(llm_api_key, llm_api_base)
        self.executor     = ExecutionEngine()

    def run(self, data_path: str, task: str, output_dir: str = "") -> dict:
        """
        One-call entry point.

        Args:
            data_path:  absolute path to h5ad / rds / gef file
            task:       natural-language description of what to do
            output_dir: where to save results (auto-created if empty)

        Returns:
            dict with status, output paths, stdout/stderr logs
        """
        task_id    = f"env_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        output_dir = output_dir or f"{OUTPUT_BASE}/{task_id}"
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        print(f"\n[OmicEnv] ═══ Task {task_id} ═══")
        print(f"[OmicEnv] Data : {data_path}")
        print(f"[OmicEnv] Task : {task}")

        # Step 1 — metadata
        print(f"\n[OmicEnv] Step 1/4 — Reading metadata...")
        meta = self.meta_reader.read(data_path)

        # Step 2 — recommend + install tools
        print(f"\n[OmicEnv] Step 2/4 — Installing packages...")
        tools    = self.recommender.recommend(meta, task)
        pkg_log  = self.installer.install(tools)
        failed   = [k for k, v in pkg_log.items() if v != "ok"]
        if failed:
            print(f"[OmicEnv] ⚠ Some packages failed: {failed}")

        # Step 3 — generate script
        print(f"\n[OmicEnv] Step 3/4 — Generating analysis script...")
        script_content = self.script_gen.generate(meta, task, output_dir)
        script_path    = f"{output_dir}/analysis_{task_id}.py"
        Path(script_path).write_text(script_content)
        print(f"[OmicEnv] Script saved: {script_path}")

        # Step 4 — execute
        print(f"\n[OmicEnv] Step 4/4 — Executing script...")
        plan   = AnalysisPlan(
            task_id        = task_id,
            tools          = tools,
            script_path    = script_path,
            output_dir     = output_dir,
            execution_mode = "online",
        )
        result = self.executor.run(plan)

        result["meta"]      = {"n_obs": meta.n_obs, "n_vars": meta.n_vars,
                                "species": meta.species, "file_type": meta.file_type}
        result["pkg_log"]   = pkg_log
        result["output_dir"] = output_dir

        icon = "✓" if result.get("status") == "ok" else "✗"
        print(f"\n[OmicEnv] {icon} Done — {result.get('status', 'unknown')}")
        return result


# ---------------------------------------------------------------------------
# Quick-install helper (called by omic_agent.py on first run)
# ---------------------------------------------------------------------------

def ensure_core_packages() -> bool:
    """Install all CORE_PACKAGES. Returns True if all succeed."""
    installer = PackageInstaller()
    tools     = [ToolSpec(name=p, pip_name=p) for p in CORE_PACKAGES]
    results   = installer.install(tools)
    failed    = [k for k, v in results.items() if v != "ok"]
    if failed:
        print(f"[ensure_core_packages] Failed: {failed}")
        return False
    print("[ensure_core_packages] All core packages OK.")
    return True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="OmicEnv — environment setup & execution")
    parser.add_argument("data_path", help="Path to h5ad / rds / gef file")
    parser.add_argument("task",      help='Analysis task, e.g. "QC, cluster, UMAP"')
    parser.add_argument("--output",  default="", help="Output directory")
    parser.add_argument("--install-core", action="store_true",
                        help="Install core packages and exit")
    args = parser.parse_args()

    api_key  = os.environ.get("LLM_API_KEY", "")
    api_base = os.environ.get("LLM_API_BASE", "https://api.genpilot.dcs.cloud")

    if args.install_core:
        ensure_core_packages()
        sys.exit(0)

    env    = OmicEnv(api_key, api_base)
    result = env.run(args.data_path, args.task, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))
