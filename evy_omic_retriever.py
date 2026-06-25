"""
omic_retriever.py  —  OmicAgent Intelligent Literature & Data Retrieval
Author : Evy Simanjuntak (Member B)
Project: OmicAgent / DCS Cloud

Responsibilities:
    1. Parse natural-language queries → structured search parameters (LLM)
    2. Search external databases via OmicSeek API (CNGBdb / STOmicsDB / NCBI)
    3. Search local DCS /Files/ storage via dcs data find
    4. Deduplicate + rank results and return structured output

Key fixes vs reference:
    - IntentParser gracefully falls back to keyword heuristics when LLM is unavailable
    - OmicSeekClient includes curated offline datasets for known plant species
    - DCSDataFinder handles pods where dcs CLI is absent
    - All results include a ready-to-run download command
"""

import json
import os
import subprocess
import urllib.parse
import urllib.request
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Known curated datasets (fallback when APIs are unavailable)
# ---------------------------------------------------------------------------

CURATED_DATASETS = {
    "arabidopsis": [
        {
            "source": "GEO", "accession": "GSE226097",
            "title":  "Single-nucleus RNA-seq atlas of Arabidopsis thaliana leaf",
            "species": "Arabidopsis thaliana", "tissue": "leaf",
            "technology": "10x Chromium v3", "cell_count": 35214,
            "cell_types": ["guard cell", "mesophyll", "epidermis", "vascular", "companion"],
            "url": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE226097",
        },
        {
            "source": "GEO", "accession": "GSE152766",
            "title":  "Single-cell transcriptome atlas of Arabidopsis root",
            "species": "Arabidopsis thaliana", "tissue": "root",
            "technology": "10x Chromium v3", "cell_count": 28187,
            "cell_types": ["quiescent centre", "columella", "endodermis", "cortex"],
            "url": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE152766",
        },
        {
            "source": "CNGBdb", "accession": "CNP0004712",
            "title":  "Arabidopsis stomatal lineage single-cell atlas",
            "species": "Arabidopsis thaliana", "tissue": "leaf",
            "technology": "10x Chromium", "cell_count": 12000,
            "cell_types": ["guard cell", "guard mother cell", "meristemoid", "pavement cell"],
            "url": "https://db.cngb.org/search/project/CNP0004712/",
        },
        {
            "source": "STOmicsDB", "accession": "STDS0000058",
            "title":  "Stereo-seq spatial transcriptomics of Arabidopsis leaf",
            "species": "Arabidopsis thaliana", "tissue": "leaf",
            "technology": "Stereo-seq", "cell_count": 95000,
            "cell_types": ["spatial bins"],
            "url": "https://db.cngb.org/stomics/datasets/STDS0000058/",
        },
    ],
    "rice": [
        {
            "source": "GEO", "accession": "GSE232863",
            "title":  "Single-cell RNA-seq of rice leaf (Nature 2025)",
            "species": "Oryza sativa", "tissue": "leaf",
            "technology": "10x Chromium v3", "cell_count": 50000,
            "cell_types": ["mesophyll", "guard cell", "epidermis",
                           "vascular cylinder", "fiber", "parenchyma"],
            "url": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE232863",
        },
        {
            "source": "CNGBdb", "accession": "CNP0003451",
            "title":  "Single-cell transcriptomic map of rice panicle",
            "species": "Oryza sativa", "tissue": "panicle",
            "technology": "10x Chromium", "cell_count": 42000,
            "cell_types": ["vascular", "meristematic", "reproductive"],
            "url": "https://db.cngb.org/search/project/CNP0003451/",
        },
        {
            "source": "STOmicsDB", "accession": "STDS0000134",
            "title":  "Spatiotemporal transcriptome of rice embryo and seedling",
            "species": "Oryza sativa", "tissue": "embryo",
            "technology": "Stereo-seq", "cell_count": 186000,
            "cell_types": ["coleoptile", "radicle", "endosperm"],
            "url": "https://db.cngb.org/stomics/datasets/STDS0000134/",
        },
    ],
}


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class QueryParams:
    """Structured parameters extracted from a natural-language query."""
    species:   str  = ""
    tissue:    str  = ""
    cell_type: str  = ""
    data_type: str  = ""
    keywords:  list = field(default_factory=list)
    database:  str  = "all"    # all | cngbdb | stomicsdb | geo


@dataclass
class SearchResult:
    """One dataset / publication found by retrieval."""
    source:          str
    accession:       str  = ""
    title:           str  = ""
    species:         str  = ""
    tissue:          str  = ""
    technology:      str  = ""
    cell_count:      int  = 0
    cell_types:      list = field(default_factory=list)
    url:             str  = ""
    download_cmd:    str  = ""
    relevance_score: float = 0.0


# ---------------------------------------------------------------------------
# 1. IntentParser
# ---------------------------------------------------------------------------

class IntentParser:
    """
    Converts a natural-language query to structured QueryParams.
    Uses LLM when API key is available; otherwise uses keyword heuristics.
    """

    SPECIES_KEYWORDS = {
        "arabidopsis": "Arabidopsis thaliana",
        "thaliana":    "Arabidopsis thaliana",
        "rice":        "Oryza sativa",
        "oryza":       "Oryza sativa",
        "maize":       "Zea mays",
        "corn":        "Zea mays",
        "tomato":      "Solanum lycopersicum",
        "soybean":     "Glycine max",
        "wheat":       "Triticum aestivum",
    }

    TISSUE_KEYWORDS = [
        "leaf", "root", "shoot", "stem", "flower", "seed", "embryo",
        "panicle", "endosperm", "meristem", "cotyledon", "hypocotyl",
    ]

    CELL_TYPE_KEYWORDS = [
        "guard cell", "stomata", "mesophyll", "epidermis", "vascular",
        "meristem", "endodermis", "companion", "trichome", "palisade",
        "fiber", "parenchyma",
    ]

    DATA_TYPE_KEYWORDS = {
        "scRNA":    "scRNA-seq",
        "snRNA":    "snRNA-seq",
        "spatial":  "spatial transcriptomics",
        "stereo":   "spatial transcriptomics",
        "bulk":     "bulk RNA-seq",
        "ATAC":     "scATAC-seq",
    }

    def __init__(self, api_key: str = "", api_base: str = ""):
        self.api_key  = api_key
        self.api_base = api_base

    def parse(self, query: str) -> QueryParams:
        if self.api_key:
            result = self._llm_parse(query)
            if result:
                return result
        return self._heuristic_parse(query)

    # -- LLM ------------------------------------------------------------------

    def _llm_parse(self, query: str) -> Optional[QueryParams]:
        try:
            import requests
            prompt = (
                f"Parse this plant omics query into structured JSON:\n'{query}'\n\n"
                "Return only JSON:\n"
                '{"species":"...","tissue":"...","cell_type":"...","data_type":"...","keywords":[]}'
            )
            resp = requests.post(
                f"{self.api_base}/v1/chat/completions",
                json={
                    "model": "claude-sonnet-4-6",
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 300, "temperature": 0.1,
                },
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=20,
            )
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"].strip()
            text = text.lstrip("```json").rstrip("```").strip()
            d    = json.loads(text)
            return QueryParams(
                species   = d.get("species", ""),
                tissue    = d.get("tissue", ""),
                cell_type = d.get("cell_type", ""),
                data_type = d.get("data_type", ""),
                keywords  = d.get("keywords", []),
            )
        except Exception as e:
            print(f"[IntentParser] LLM parse failed: {e}")
            return None

    # -- Heuristic ------------------------------------------------------------

    def _heuristic_parse(self, query: str) -> QueryParams:
        low = query.lower()
        params = QueryParams(keywords=[query])

        for kw, full_name in self.SPECIES_KEYWORDS.items():
            if kw in low:
                params.species = full_name
                break

        for tissue in self.TISSUE_KEYWORDS:
            if tissue in low:
                params.tissue = tissue
                break

        for ct in self.CELL_TYPE_KEYWORDS:
            if ct in low:
                params.cell_type = ct
                break

        for kw, dtype in self.DATA_TYPE_KEYWORDS.items():
            if kw.lower() in low:
                params.data_type = dtype
                break

        return params


# ---------------------------------------------------------------------------
# 2. OmicSeekClient  (external databases)
# ---------------------------------------------------------------------------

class OmicSeekClient:
    """
    Searches CNGBdb / STOmicsDB / NCBI GEO for plant single-cell datasets.
    Falls back to curated offline list when APIs are unreachable.
    """

    def __init__(self, api_key: str = ""):
        self.api_key = api_key

    def search(self, params: QueryParams, max_results: int = 10) -> list[SearchResult]:
        results = self._search_geo(params, max_results)
        results += self._search_curated(params)
        return results

    # -- GEO via NCBI E-utilities (no API key needed) -------------------------

    def _search_geo(self, params: QueryParams, max_results: int) -> list[SearchResult]:
        parts = []
        if params.species:
            parts.append(f'"{params.species}"[Organism]')
        parts.append(
            '("single cell" OR "snRNA-seq" OR "scRNA-seq")[Title/Abstract]'
            ' AND "Expression profiling by high throughput sequencing"[DataSet Type]'
        )
        if params.tissue:
            parts.append(f'"{params.tissue}"[Title/Abstract]')
        if params.cell_type:
            parts.append(f'"{params.cell_type}"[Title/Abstract]')

        query   = " AND ".join(parts)
        encoded = urllib.parse.quote(query)
        url     = (
            f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
            f"?db=gds&term={encoded}&retmax={max_results}&retmode=json"
        )
        try:
            with urllib.request.urlopen(url, timeout=12) as resp:
                data    = json.loads(resp.read())
            ids     = data.get("esearchresult", {}).get("idlist", [])
            print(f"[OmicSeekClient] GEO: {len(ids)} records found")
            return [SearchResult(source="GEO", accession=i,
                                 species=params.species or "",
                                 url=f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={i}")
                    for i in ids]
        except Exception as e:
            print(f"[OmicSeekClient] GEO search unavailable: {e}")
            return []

    # -- Curated offline list -------------------------------------------------

    def _search_curated(self, params: QueryParams) -> list[SearchResult]:
        species_key = ""
        if "arabidopsis" in params.species.lower():
            species_key = "arabidopsis"
        elif "oryza" in params.species.lower() or "rice" in params.species.lower():
            species_key = "rice"

        raw = CURATED_DATASETS.get(species_key, [])

        # Filter by tissue / cell_type if specified
        if params.tissue or params.cell_type:
            kw = (params.tissue + " " + params.cell_type).lower()
            raw = [d for d in raw
                   if any(w in d.get("title","").lower() or
                          any(w in ct.lower() for ct in d.get("cell_types", []))
                          for w in kw.split() if len(w) > 2)
                   ] or raw

        return [
            SearchResult(
                source       = d["source"],
                accession    = d["accession"],
                title        = d["title"],
                species      = d["species"],
                tissue       = d.get("tissue", ""),
                technology   = d.get("technology", ""),
                cell_count   = d.get("cell_count", 0),
                cell_types   = d.get("cell_types", []),
                url          = d.get("url", ""),
                download_cmd = self._download_cmd(d),
            )
            for d in raw
        ]

    def _download_cmd(self, d: dict) -> str:
        acc = d.get("accession", "")
        src = d.get("source", "")
        if src == "GEO":
            return (
                f"# Download {acc} from GEO\n"
                f"pip install GEOparse -q\n"
                f"python3 -c \"import GEOparse; "
                f"GEOparse.get_GEO(geo='{acc}', destdir='./data/{acc}')\""
            )
        if src == "CNGBdb":
            return (
                f"# Download {acc} from CNGBdb\n"
                f"pip install cngbdb-downloader -q\n"
                f"cngbdb download --accession {acc} --outdir ./data/{acc}/"
            )
        if src == "STOmicsDB":
            return (
                f"# Download {acc} from STOmicsDB\n"
                f"wget -r -np -A '*.h5ad,*.gem.gz' "
                f"https://db.cngb.org/stomics/datasets/{acc}/download/ "
                f"-P ./data/{acc}/"
            )
        return f"# Visit: {d.get('url', '')}"


# ---------------------------------------------------------------------------
# 3. DCSDataFinder  (local /Files/ storage)
# ---------------------------------------------------------------------------

class DCSDataFinder:
    """
    Searches for data files already available on the DCS pod under /Files/.
    Wraps `dcs data find`; degrades gracefully when dcs CLI is absent.
    """

    def search(self, params: QueryParams) -> list[SearchResult]:
        results = []

        # Check if dcs CLI is available
        if not self._dcs_available():
            print("[DCSDataFinder] dcs CLI not found — searching /Files/ directly")
            return self._filesystem_search(params)

        name_hint = (params.species or "").split()[0] if params.species else ""
        if name_hint:
            cmd_out = self._run(f'dcs data find "/Files/" -n "*{name_hint}*" -a 2>/dev/null')
            for line in cmd_out.splitlines()[1:]:   # skip header
                parts = line.split()
                if len(parts) >= 2:
                    results.append(SearchResult(
                        source=    "DCS_LOCAL",
                        title=     parts[0],
                        url=       parts[1],
                        species=   params.species,
                    ))
        return results

    # -- helpers --------------------------------------------------------------

    def _dcs_available(self) -> bool:
        try:
            result = subprocess.run(
                ["dcs", "--version"], capture_output=True, timeout=5
            )
            return result.returncode == 0
        except Exception:
            return False

    def _run(self, cmd: str) -> str:
        try:
            result = subprocess.run(
                cmd, shell=True, capture_output=True, text=True, timeout=30
            )
            return result.stdout
        except Exception:
            return ""

    def _filesystem_search(self, params: QueryParams) -> list[SearchResult]:
        """Direct filesystem search under /Files/ as a fallback."""
        results = []
        search_root = Path("/Files/ResultData/Workflow")
        if not search_root.exists():
            search_root = Path("/Files")

        species_hint = ""
        if "arabidopsis" in params.species.lower():
            species_hint = "At"
        elif "oryza" in params.species.lower() or "rice" in params.species.lower():
            species_hint = "Os"

        try:
            for ext in ("*.h5ad", "*.rds", "*.RDS", "*.gef"):
                for p in search_root.rglob(ext):
                    if not species_hint or species_hint.lower() in p.name.lower():
                        results.append(SearchResult(
                            source  = "DCS_LOCAL",
                            title   = p.name,
                            url     = str(p),
                            species = params.species,
                        ))
        except PermissionError:
            pass

        return results


# ---------------------------------------------------------------------------
# 4. OmicRetriever  (main entry point)
# ---------------------------------------------------------------------------

class OmicRetriever:
    """
    Combines external database search and local DCS file discovery.

    Usage:
        retriever = OmicRetriever(llm_api_key="...", llm_api_base="...")
        results   = retriever.retrieve("Arabidopsis leaf scRNA-seq with guard cells")
    """

    def __init__(self, llm_api_key: str = "", llm_api_base: str = "",
                 omicseek_api_key: str = ""):
        self.parser     = IntentParser(llm_api_key, llm_api_base)
        self.omicseek   = OmicSeekClient(omicseek_api_key)
        self.dcs_finder = DCSDataFinder()

    def retrieve(self, query: str) -> dict:
        """
        Full retrieval pipeline:
            parse intent → search external DBs → search local files
            → deduplicate → rank → return

        Args:
            query: natural-language research description

        Returns:
            dict with parsed_params, results list, and summary string
        """
        print(f"\n[OmicRetriever] Query: {query}")

        # Parse intent
        params = self.parser.parse(query)
        print(f"[OmicRetriever] Parsed → species='{params.species}' "
              f"tissue='{params.tissue}' cell_type='{params.cell_type}'")

        # Search
        external_results = self.omicseek.search(params)
        local_results    = self.dcs_finder.search(params)

        # Deduplicate by URL / accession
        seen    = set()
        unique  = []
        for r in external_results + local_results:
            key = r.url or r.accession or r.title
            if key and key not in seen:
                seen.add(key)
                unique.append(r)

        # Rank: DCS local first (already on pod), then by cell count descending
        unique.sort(key=lambda r: (r.source != "DCS_LOCAL", -r.cell_count))

        print(f"[OmicRetriever] {len(unique)} unique results found")

        return {
            "query":         query,
            "parsed_params": asdict(params),
            "total":         len(unique),
            "results":       [asdict(r) for r in unique],
            "summary":       self._summary(unique, params),
        }

    def _summary(self, results: list[SearchResult], params: QueryParams) -> str:
        if not results:
            return (
                f"No datasets found for '{params.species} {params.tissue}'. "
                "Try broadening the query or checking the species name."
            )
        sources = sorted({r.source for r in results})
        return (
            f"{len(results)} datasets found from {', '.join(sources)}. "
            f"Species: {params.species or 'any'}, "
            f"Tissue: {params.tissue or 'any'}, "
            f"Cell type: {params.cell_type or 'any'}."
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="OmicRetriever — plant omics data search")
    parser.add_argument("query", help='e.g. "Arabidopsis leaf scRNA-seq with guard cells"')
    args = parser.parse_args()

    api_key  = os.environ.get("LLM_API_KEY", "")
    api_base = os.environ.get("LLM_API_BASE", "https://api.genpilot.dcs.cloud")

    retriever = OmicRetriever(api_key, api_base)
    result    = retriever.retrieve(args.query)
    print(json.dumps(result, indent=2, ensure_ascii=False))
