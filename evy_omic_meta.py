"""
omic_meta.py  —  OmicAgent Cell-Type Metadata Standardisation
Author : Evy Simanjuntak (Member B)
Project: OmicAgent / DCS Cloud

Responsibilities:
    1. Detect cell-type annotation column in h5ad obs
    2. Map messy / non-standard labels → Plant Cell Ontology standard names
    3. Write cell_type_standard + po_id columns back into h5ad
    4. Export label-mapping CSV for review

Key fixes vs reference:
    - annotate() actually WRITES columns to h5ad (reference only printed a report)
    - Direct anndata read instead of dcs preview (more reliable)
    - Fuzzy matching improved: handles Rice cluster_names like "Guard_cell", "Vascular_cylinder"
    - Added Fiber and Parenchyma_cell (found in our Rice data)
    - G2M / dividing cell → "cycling_cell" (not unknown)
"""

import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Plant Cell Ontology — canonical names + known aliases
# Based on PO / CL ontologies + manual curation from our Arabidopsis & Rice data
# ---------------------------------------------------------------------------

PLANT_CELL_ONTOLOGY: dict[str, dict] = {

    # ── Stomatal / Epidermal ─────────────────────────────────────────────────
    "guard_cell": {
        "po_id":   "PO:0000293",
        "aliases": [
            "guard cell", "guard cells", "guard_cell", "guard_cells",
            "gc", "GC", "Guard_cell", "Guard_Cell", "GUARD_CELL",
            "stomatal guard cell", "stomatal guard", "stomata guard",
            "closure cell", "guard-cell",
        ],
    },
    "guard_mother_cell": {
        "po_id":   "PO:0000347",
        "aliases": [
            "guard mother cell", "guard_mother_cell", "GMC", "gmc",
            "pre-guard cell", "pregc",
        ],
    },
    "meristemoid": {
        "po_id":   "PO:0006327",
        "aliases": [
            "meristemoid", "meristemoid cell", "MMC", "mmc",
            "meristemoid mother cell", "stomatal lineage",
        ],
    },
    "pavement_cell": {
        "po_id":   "PO:0004011",
        "aliases": [
            "pavement cell", "pavement cells", "pavement_cell",
            "jigsaw cell", "epidermal pavement", "puzzle cell", "PC",
        ],
    },
    "epidermal_cell": {
        "po_id":   "PO:0004007",
        "aliases": [
            "epidermis", "epidermal", "epidermal cell", "epidermal cells",
            "Epidermis", "Epidermal", "epi", "EP", "epi_cell",
            "leaf epidermal", "surface cell",
        ],
    },
    "trichome": {
        "po_id":   "PO:0000282",
        "aliases": [
            "trichome", "trichomes", "hair cell", "trichome cell",
            "leaf hair", "TC",
        ],
    },

    # ── Mesophyll ─────────────────────────────────────────────────────────────
    "mesophyll_cell": {
        "po_id":   "PO:0005645",
        "aliases": [
            "mesophyll", "mesophyll cell", "mesophyll cells",
            "Mesophyll", "MESOPHYLL", "mes", "MC",
            "palisade", "palisade mesophyll", "spongy", "spongy mesophyll",
            "chloroplast-rich cell",
        ],
    },
    "bundle_sheath_cell": {
        "po_id":   "PO:0005541",
        "aliases": [
            "bundle sheath", "bundle_sheath", "BS", "bundle sheath cell",
        ],
    },

    # ── Vascular ──────────────────────────────────────────────────────────────
    "vascular_cell": {
        "po_id":   "PO:0009015",
        "aliases": [
            "vascular", "vascular cell", "vascular cells", "vasculature",
            "VC", "vasc", "vascular bundle", "Vascular_cylinder",
            "vascular_cell", "Vascular", "VASCULAR",
        ],
    },
    "xylem_cell": {
        "po_id":   "PO:0005352",
        "aliases": [
            "xylem", "xylem cell", "xylem_cell", "vessel",
            "tracheary", "tracheid",
        ],
    },
    "phloem_cell": {
        "po_id":   "PO:0005041",
        "aliases": [
            "phloem", "phloem cell", "phloem_cell", "sieve element",
        ],
    },
    "companion_cell": {
        "po_id":   "PO:0000352",
        "aliases": [
            "companion cell", "companion cells", "companion_cell",
            "CC", "companion", "phloem companion",
        ],
    },

    # ── Root ──────────────────────────────────────────────────────────────────
    "endodermal_cell": {
        "po_id":   "PO:0000252",
        "aliases": [
            "endodermis", "endodermal", "endodermal cell", "endodermis cell",
            "END", "endo", "Endodermis",
        ],
    },
    "cortex_cell": {
        "po_id":   "PO:0005708",
        "aliases": [
            "cortex", "cortex cell", "cortical cell", "cortical",
            "COR", "root cortex",
        ],
    },
    "quiescent_centre": {
        "po_id":   "PO:0020148",
        "aliases": [
            "quiescent centre", "quiescent center", "QC", "qc",
            "stem cell niche",
        ],
    },
    "columella": {
        "po_id":   "PO:0000370",
        "aliases": [
            "columella", "columella cell", "root cap columella", "cap cell",
        ],
    },
    "pericycle_cell": {
        "po_id":   "PO:0000253",
        "aliases": ["pericycle", "pericycle cell"],
    },

    # ── Meristem ──────────────────────────────────────────────────────────────
    "meristematic_cell": {
        "po_id":   "PO:0009010",
        "aliases": [
            "meristem", "meristematic", "stem cell", "SAM", "RAM",
            "apical meristem", "dividing", "dividing cell", "proliferating",
        ],
    },

    # ── Rice-specific ─────────────────────────────────────────────────────────
    "fiber_cell": {
        "po_id":   "PO:0025407",
        "aliases": [
            "fiber", "Fiber", "fiber cell", "fibre", "sclerenchyma fiber",
            "sclerenchyma",
        ],
    },
    "parenchyma_cell": {
        "po_id":   "PO:0000074",
        "aliases": [
            "parenchyma", "Parenchyma_cell", "parenchyma cell",
            "parenchyma_cell", "storage parenchyma",
        ],
    },

    # ── Cell cycle states (not a cell type, but label as cycling_cell) ────────
    "cycling_cell": {
        "po_id":   "",
        "aliases": [
            "G2M stage", "G2M", "S phase", "G1 phase",
            "dividing cell", "dividing cells", "proliferating cell",
            "cell cycle", "cycling",
        ],
    },

    # ── Fallback ──────────────────────────────────────────────────────────────
    "unknown": {
        "po_id":   "",
        "aliases": [
            "unknown", "unassigned", "unclassified", "NA", "nan",
            "none", "-", "", "other", "ambiguous", "doublet",
            "low quality", "mixed",
        ],
    },
}


# ---------------------------------------------------------------------------
# Build lookup index: alias_lower → canonical name
# ---------------------------------------------------------------------------

def _build_index(ontology: dict) -> dict[str, str]:
    index: dict[str, str] = {}
    for canonical, info in ontology.items():
        index[canonical.lower()] = canonical
        for alias in info["aliases"]:
            key = alias.lower().strip()
            index[key] = canonical
            # Also index underscore / space normalised version
            index[key.replace(" ", "_")] = canonical
            index[key.replace("_", " ")] = canonical
    return index


ALIAS_INDEX: dict[str, str] = _build_index(PLANT_CELL_ONTOLOGY)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class LabelMapping:
    original:   str
    standard:   str
    po_id:      str
    confidence: float    # 1.0 = exact, 0.8 = fuzzy, 0.6 = LLM
    method:     str      # exact | fuzzy | llm | fallback


@dataclass
class AnnotationSummary:
    file_path:      str
    source_column:  str
    n_labels_total: int
    n_unique:       int
    n_mapped:       int
    n_unmapped:     int
    mappings:       list[LabelMapping]
    output_path:    str = ""
    csv_path:       str = ""


# ---------------------------------------------------------------------------
# RuleMatcher
# ---------------------------------------------------------------------------

class RuleMatcher:
    """
    Fast rule-based label matcher using a pre-built alias index.

    Match priority:
        1. Exact match (case-insensitive)
        2. Space↔underscore normalised match
        3. Substring match (alias appears inside label or vice versa)
    """

    def match(self, label: str) -> Optional[LabelMapping]:
        if not label or str(label).lower() in ("nan", "none", ""):
            return LabelMapping(label, "unknown", "", 0.9, "exact")

        clean = str(label).strip()
        lower = clean.lower()

        # 1. Exact
        if lower in ALIAS_INDEX:
            canonical = ALIAS_INDEX[lower]
            return LabelMapping(clean, canonical,
                                PLANT_CELL_ONTOLOGY[canonical]["po_id"], 1.0, "exact")

        # 2. Normalised (space ↔ underscore)
        normalised = lower.replace("_", " ")
        if normalised in ALIAS_INDEX:
            canonical = ALIAS_INDEX[normalised]
            return LabelMapping(clean, canonical,
                                PLANT_CELL_ONTOLOGY[canonical]["po_id"], 1.0, "exact")

        normalised2 = lower.replace(" ", "_")
        if normalised2 in ALIAS_INDEX:
            canonical = ALIAS_INDEX[normalised2]
            return LabelMapping(clean, canonical,
                                PLANT_CELL_ONTOLOGY[canonical]["po_id"], 1.0, "exact")

        # 3. Substring (alias ⊂ label  or  label ⊂ alias)
        for alias, canonical in ALIAS_INDEX.items():
            if len(alias) >= 4 and (alias in lower or lower in alias):
                return LabelMapping(clean, canonical,
                                    PLANT_CELL_ONTOLOGY[canonical]["po_id"], 0.8, "fuzzy")

        return None


# ---------------------------------------------------------------------------
# LLM fallback for unmatched labels
# ---------------------------------------------------------------------------

class LLMAnnotator:
    """Asks the LLM to map labels that the rule matcher could not handle."""

    SYSTEM = (
        "You are a plant cell-type annotation expert. "
        "Map each label to one of these standard names:\n"
        "guard_cell, pavement_cell, epidermal_cell, trichome, mesophyll_cell, "
        "bundle_sheath_cell, vascular_cell, xylem_cell, phloem_cell, companion_cell, "
        "endodermal_cell, cortex_cell, quiescent_centre, columella, meristematic_cell, "
        "fiber_cell, parenchyma_cell, cycling_cell, unknown.\n"
        "Return a JSON array: "
        '[{"original":"...", "standard":"...", "confidence":0.0-1.0}]'
    )

    def __init__(self, api_key: str, api_base: str):
        self.api_key  = api_key
        self.api_base = api_base

    def annotate(self, labels: list[str]) -> list[LabelMapping]:
        if not labels or not self.api_key:
            return [LabelMapping(l, "unknown", "", 0.0, "fallback") for l in labels]

        try:
            import requests
            prompt = "Map these labels:\n" + "\n".join(f'- "{l}"' for l in labels)
            resp = requests.post(
                f"{self.api_base}/v1/chat/completions",
                json={
                    "model": "claude-sonnet-4-6",
                    "messages": [
                        {"role": "system", "content": self.SYSTEM},
                        {"role": "user",   "content": prompt},
                    ],
                    "max_tokens": 1000,
                    "temperature": 0.1,
                },
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=30,
            )
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"].strip()
            text = text.lstrip("```json").rstrip("```").strip()
            items = json.loads(text)
            results = []
            for item in items:
                canonical = item.get("standard", "unknown")
                po_id = PLANT_CELL_ONTOLOGY.get(canonical, {}).get("po_id", "")
                results.append(LabelMapping(
                    original   = item["original"],
                    standard   = canonical,
                    po_id      = po_id,
                    confidence = float(item.get("confidence", 0.7)),
                    method     = "llm",
                ))
            return results
        except Exception as e:
            print(f"[LLMAnnotator] Failed: {e}")
            return [LabelMapping(l, "unknown", "", 0.0, "fallback") for l in labels]


# ---------------------------------------------------------------------------
# OmicMeta  (main entry point)
# ---------------------------------------------------------------------------

class OmicMeta:
    """
    Maps cell-type labels in an h5ad file to Plant Cell Ontology standards
    and writes the result back into the file.

    Usage:
        meta = OmicMeta()
        summary = meta.annotate("/path/to/data.h5ad")
        print(summary.n_mapped, "labels mapped")
    """

    # Ordered list of column names to try when auto-detecting cell-type column
    CELL_TYPE_COLUMN_CANDIDATES = [
        "cell_type", "celltype", "CellType", "cell.type", "cell_type_original",
        "cluster_names", "cluster_annotation", "annotation", "Annotation",
        "cell_identity", "identity", "predicted", "cell_type_predicted",
        "major_type", "minor_type", "cell_class", "cell_label", "label",
        "cluster", "leiden", "louvain", "seurat_clusters",
    ]

    def __init__(self, llm_api_key: str = "", llm_api_base: str = ""):
        self.matcher = RuleMatcher()
        self.llm     = LLMAnnotator(llm_api_key, llm_api_base)

    # -- public ---------------------------------------------------------------

    def annotate(
        self,
        file_path:          str,
        cell_type_column:   str = "",
        output_path:        str = "",
        export_csv:         bool = True,
    ) -> AnnotationSummary:
        """
        Main entry: load h5ad, map labels, write cell_type_standard + po_id,
        save annotated h5ad, optionally export mapping CSV.

        Args:
            file_path:        input h5ad path
            cell_type_column: obs column to annotate (auto-detected if empty)
            output_path:      where to save annotated h5ad (default: _annotated.h5ad)
            export_csv:       whether to save *_mapping.csv alongside output

        Returns:
            AnnotationSummary with mapping details
        """
        print(f"\n[OmicMeta] Annotating: {file_path}")

        import anndata as ad
        adata = ad.read_h5ad(file_path)
        print(f"  Loaded: {adata.n_obs} cells × {adata.n_vars} genes")
        print(f"  obs columns: {list(adata.obs.columns)}")

        # Detect column
        if not cell_type_column:
            cell_type_column = self._detect_column(list(adata.obs.columns))
        if not cell_type_column:
            print("[OmicMeta] ✗ No cell-type column found. Pass cell_type_column manually.")
            return AnnotationSummary(file_path, "", adata.n_obs, 0, 0, 0, [])

        print(f"  Using column: '{cell_type_column}'")

        # Get unique labels
        raw_series   = adata.obs[cell_type_column].astype(str)
        unique_labels = raw_series.unique().tolist()
        print(f"  Unique labels: {unique_labels}")

        # Map labels
        mappings      = self._map_all(unique_labels)
        label_to_std  = {m.original: m.standard for m in mappings}
        label_to_po   = {m.original: m.po_id    for m in mappings}

        # Write new columns back into adata
        adata.obs["cell_type_standard"] = raw_series.map(
            lambda x: label_to_std.get(x, "unknown")
        )
        adata.obs["po_id"] = raw_series.map(
            lambda x: label_to_po.get(x, "")
        )

        # Determine output path
        if not output_path:
            stem = Path(file_path).stem.replace("_mock", "")
            output_path = str(Path(file_path).parent / f"{stem}_annotated.h5ad")

        # Fix boolean var columns before saving
        for col in adata.var.columns:
            if adata.var[col].dtype == bool:
                adata.var[col] = adata.var[col].astype(str)

        adata.write_h5ad(output_path)
        print(f"  Saved: {output_path}")

        # Export mapping CSV
        csv_path = ""
        if export_csv:
            import pandas as pd
            csv_path = output_path.replace(".h5ad", "_mapping.csv")
            pd.DataFrame([
                {
                    "original":   m.original,
                    "standard":   m.standard,
                    "po_id":      m.po_id,
                    "confidence": m.confidence,
                    "method":     m.method,
                }
                for m in mappings
            ]).to_csv(csv_path, index=False)
            print(f"  Mapping CSV: {csv_path}")

        # Build summary
        n_mapped   = sum(1 for m in mappings if m.standard not in ("unknown", ""))
        n_unmapped = len(mappings) - n_mapped
        summary    = AnnotationSummary(
            file_path      = file_path,
            source_column  = cell_type_column,
            n_labels_total = adata.n_obs,
            n_unique       = len(unique_labels),
            n_mapped       = n_mapped,
            n_unmapped     = n_unmapped,
            mappings       = mappings,
            output_path    = output_path,
            csv_path       = csv_path,
        )
        self._print_summary(summary)
        return summary

    def map_single(self, label: str) -> LabelMapping:
        """Map a single label string — useful for quick lookups."""
        result = self.matcher.match(label)
        return result or LabelMapping(label, "unknown", "", 0.0, "fallback")

    def show_ontology(self) -> None:
        """Print all canonical names and their PO IDs."""
        for canonical, info in PLANT_CELL_ONTOLOGY.items():
            print(f"  {canonical:30s} {info['po_id']}")

    # -- private helpers ------------------------------------------------------

    def _detect_column(self, columns: list[str]) -> str:
        """Find the most likely cell-type annotation column."""
        # Exact match first
        for candidate in self.CELL_TYPE_COLUMN_CANDIDATES:
            if candidate in columns:
                return candidate
        # Case-insensitive match
        cols_lower = {c.lower(): c for c in columns}
        for candidate in self.CELL_TYPE_COLUMN_CANDIDATES:
            if candidate.lower() in cols_lower:
                return cols_lower[candidate.lower()]
        # Substring match: any column whose name contains "type" or "cluster"
        for col in columns:
            if any(kw in col.lower() for kw in ["type", "cluster", "annot", "ident"]):
                # Prefer columns with limited unique values (likely categorical)
                return col
        return ""

    def _map_all(self, labels: list[str]) -> list[LabelMapping]:
        """Map every unique label; route unmatched ones to LLM."""
        mapped   = []
        unmapped = []

        for label in labels:
            result = self.matcher.match(label)
            if result and result.confidence >= 0.8:
                mapped.append(result)
            else:
                unmapped.append(label)

        if unmapped:
            print(f"  {len(unmapped)} labels unmatched by rules → LLM fallback")
            llm_results = self.llm.annotate(unmapped)
            mapped.extend(llm_results)

        return mapped

    def _print_summary(self, summary: AnnotationSummary) -> None:
        print(f"\n[OmicMeta] ── Annotation Summary ──")
        print(f"  Column   : {summary.source_column}")
        print(f"  Unique   : {summary.n_unique}")
        print(f"  Mapped   : {summary.n_mapped} / {summary.n_unique} "
              f"({summary.n_mapped/max(summary.n_unique,1)*100:.0f}%)")
        print(f"  Unmapped : {summary.n_unmapped}")
        print(f"\n  {'Original':<25} {'Standard':<25} {'Conf':>6}  {'Method'}")
        print(f"  {'─'*25} {'─'*25} {'─'*6}  {'─'*10}")
        for m in summary.mappings:
            print(f"  {m.original:<25} {m.standard:<25} {m.confidence:>6.2f}  {m.method}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="OmicMeta — cell-type annotation standardisation")
    parser.add_argument("file_path",          help="Path to h5ad file")
    parser.add_argument("--column", default="", help="Cell-type column name (auto-detected if empty)")
    parser.add_argument("--output", default="", help="Output h5ad path")
    parser.add_argument("--no-csv", action="store_true", help="Skip CSV export")
    args = parser.parse_args()

    api_key  = os.environ.get("LLM_API_KEY", "")
    api_base = os.environ.get("LLM_API_BASE", "https://api.genpilot.dcs.cloud")

    meta    = OmicMeta(api_key, api_base)
    summary = meta.annotate(
        args.file_path,
        cell_type_column = args.column,
        output_path      = args.output,
        export_csv       = not args.no_csv,
    )
    print(f"\nDone. Mapped {summary.n_mapped}/{summary.n_unique} labels.")
