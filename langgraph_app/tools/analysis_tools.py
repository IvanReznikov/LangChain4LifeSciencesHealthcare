"""
LangGraph LifeScienceBench — Analysis Core Tools.
Differential expression (PyDESeq2), enrichment (GSEApy), single-cell (scanpy),
structure prediction (ESMFold API), MHC binding (IEDB API / MHCflurry).
RESEARCH ONLY: statistical outputs require expert biological interpretation.
"""

import re
from io import StringIO
from typing import Any

import pandas as pd

from .registry import ToolMeta, register_tool
from ._http import post_form, error_result


def _result(tool: str) -> dict[str, Any]:
    return {"tool": tool, "status": "abstain", "summary": "", "data": {}, "warnings": []}


# ── Differential Expression: PyDESeq2 ──────────────────────────
def _deg_deseq2(csv_text: str = "", design: str = "", **kwargs) -> dict[str, Any]:
    """DESeq2 differential expression on a raw count matrix (rows=genes, cols=samples).

    Groups come from sample-name prefixes before '_' (ctrl_1, treat_1, ...) unless
    design='ref|alt' names the two groups explicitly (legacy 'col:ref|alt' form accepted).
    Contrast is alt vs ref: positive log2FoldChange = higher in alt.
    """
    result = _result("deg_deseq2")
    if not csv_text:
        result["summary"] = (
            "Provide a raw count matrix CSV: rows=genes, columns=samples named like "
            "'ctrl_1, ctrl_2, treat_1, treat_2' (group inferred from prefix before '_'), "
            "or pass design='ctrl|treat' to name the groups explicitly "
            "(positive log2FoldChange = higher in the second group)."
        )
        return result

    try:
        from pydeseq2.dds import DeseqDataSet
        from pydeseq2.ds import DeseqStats
        import numpy as np

        ref = alt = ""
        spec = design.strip()
        if spec and spec not in ("condition", "~condition"):
            m = re.fullmatch(r"(?:col:)?([\w.-]+)\|([\w.-]+)", spec)
            if not m:
                result["summary"] = (
                    f"Unsupported design={design!r}. Use design='ctrl|treat' (legacy "
                    "'col:ctrl|treat' accepted) to name the two groups explicitly, or "
                    "leave design empty to infer groups from sample-name prefixes before '_'."
                )
                return result
            ref, alt = m.group(1), m.group(2)

        df = pd.read_csv(StringIO(csv_text), index_col=0)
        df = df.select_dtypes("number")
        if df.shape[1] < 4:
            result["summary"] = f"Need >=4 sample columns for 2-vs-2 comparison, got {df.shape[1]}."
            return result

        condition = pd.Series([c.rsplit("_", 1)[0] for c in df.columns], index=df.columns)
        if ref:
            if ref == alt or ref not in set(condition) or alt not in set(condition):
                result["summary"] = (
                    f"design groups '{ref}|{alt}' not found among sample prefixes "
                    f"{sorted(condition.unique())}. Name columns '<group>_<rep>' e.g. ctrl_1, treat_1."
                )
                return result
            keep = condition.isin([ref, alt])
            df, condition = df.loc[:, keep], condition[keep]
        else:
            uniq = sorted(condition.unique())
            if len(uniq) != 2:
                result["summary"] = (
                    f"Could not resolve exactly 2 groups from column names (found {uniq}). "
                    "Name columns '<group>_<rep>' e.g. ctrl_1, treat_1."
                )
                return result
            ref, alt = uniq[0], uniq[1]

        dds = DeseqDataSet(
            counts=df.T.astype(np.int32),
            metadata=pd.DataFrame({"condition": condition}),
            design="~condition",
            refit_cooks=True,
            n_cpus=1,
            quiet=True,
        )
        import io as _io
        import contextlib as _ctx
        with _ctx.redirect_stdout(_io.StringIO()):
            dds.deseq2()
            stat = DeseqStats(dds, contrast=["condition", alt, ref], quiet=True)
            stat.summary()
        res = stat.results_df

        sig = res[res.padj < 0.05]
        up_reg = res[(res.padj < 0.05) & (res.log2FoldChange > 1)]
        down_reg = res[(res.padj < 0.05) & (res.log2FoldChange < -1)]

        top = res.sort_values("padj").head(15)
        result["data"] = {
            "comparison": f"{alt} vs {ref}",
            "contrast": f"{alt} vs {ref}",
            "design": "~condition",
            "n_genes_tested": int(res.notna().sum().iloc[0]),
            "n_sig_fdr05": int(len(sig)),
            "n_up_lfc_gt1": int(len(up_reg)),
            "n_down_lfc_gt1": int(len(down_reg)),
            "top_genes": [
                {
                    "gene": g,
                    "log2FC": round(float(r.log2FoldChange), 3),
                    "lfcSE": round(float(r.lfcSE), 3),
                    "pvalue": float(r.pvalue),
                    "padj": float(r.padj),
                }
                for g, r in top.iterrows()
            ],
            "full_results_available": True,
        }
        result["status"] = "success"
        result["summary"] = (
            f"DESeq2 {alt} vs {ref}: {len(sig)} DE genes (FDR<0.05), "
            f"{len(up_reg)} up / {len(down_reg)} down at |LFC|>1; "
            f"positive log2FoldChange = higher in {alt}"
        )
        result["warnings"].extend([
            "Assumes raw counts + independent filtering as in DESeq2 defaults.",
            "Validate top hits against known biology before drawing conclusions.",
        ])
    except ImportError:
        result["status"] = "error"
        result["summary"] = "PyDESeq2 not installed. Install: pip install pydeseq2"
    except Exception as e:
        result["status"] = "error"
        result["summary"] = f"DESeq2 run failed: {e}"

    return result


register_tool(
    ToolMeta(
        name="deg_deseq2",
        description="Run PyDESeq2 differential expression on a raw gene x sample count matrix CSV. Groups from column prefixes ('ctrl_1', 'treat_1') or design='ctrl|treat'; contrast is second vs first group (positive log2FoldChange = higher in the second). Returns top genes with LFC/padj.",
        domain="transcriptomics",
        requires_input=["csv_text"],
        produces="artifact",
        func=_deg_deseq2,
    )
)


# ── Enrichment: GSEApy (Enrichr-backed ORA + prerank GSEA) ─────
_ENRICHR_LIBS_GO = {
    "bp": "GO_Biological_Process_2023",
    "mf": "GO_Molecular_Function_2023",
    "cc": "GO_Cellular_Component_2023",
}


def _enrich_gsea(genes: str = "", library: str = "", organism: str = "human", mode: str = "ora", **kwargs) -> dict[str, Any]:
    """Over-representation analysis via GSEApy/Enrichr (there is no ranked-GSEA mode).

    ``mode`` only selects the GO gene-set library (bp | mf | cc) when no explicit ``library`` is given.
    """
    tool = kwargs.pop("_tool_name", "enrich_gsea")  # go_enrich shares this implementation
    result = _result(tool)
    q = kwargs.get("question") or ""

    gene_list = [
        g.strip().upper() for g in re.split(r"[,;\s]+", genes or q) if g.strip() and 2 <= len(g.strip()) <= 12
    ]
    if not gene_list:
        result["summary"] = "Provide a gene list (symbols, comma/newline separated) for enrichment analysis."
        return result
    gene_list = list(dict.fromkeys(gene_list))

    try:
        import gseapy as gp

        # explicit library wins; mode-derived / default only fill a missing value
        lib = library.strip() or _ENRICHR_LIBS_GO.get(mode.lower(), "") or "KEGG_2021_Human"

        enr = gp.enrichr(
            gene_list=gene_list,
            gene_sets=[lib],
            organism=organism,
            outdir=None,
            no_plot=True,
        )
        df = enr.results.sort_values("Adjusted P-value").head(10)
        terms = [
            {
                "term": r.Term,
                "overlap": r.Overlap,
                "genes": r.Genes[:12],
                "p_adj": round(float(r["Adjusted P-value"]), 6),
                "combined_score": round(float(r["Combined Score"]), 1),
            }
            for _, r in df.iterrows()
        ]
        result["data"] = {
            "input_genes": len(gene_list),
            "library": lib,
            "significant_terms": terms,
            "n_significant_fdr05": int((enr.results["Adjusted P-value"] < 0.05).sum()),
        }
        result["status"] = "success"
        if terms:
            result["summary"] = (
                f"Enrichr[{lib}]: {result['data']['n_significant_fdr05']} significant terms; "
                f"top: {terms[0]['term']}"
            )
        else:
            result["status"] = "none"
            result["summary"] = f"No enriched {lib} terms detected."
    except ImportError:
        result["status"] = "error"
        result["summary"] = "GSEApy not installed. Install: pip install gseapy"
    except Exception as e:
        return error_result(tool, e)

    return result


register_tool(
    ToolMeta(
        name="enrich_gsea",
        description="Gene set enrichment ORA via GSEApy/Enrichr: pass gene symbols; optional library (KEGG_2021_Human default, GO_Biological_Process_2023 etc.). Returns ranked enriched terms.",
        domain="transcriptomics",
        requires_input=["genes"],
        produces="artifact",
        func=_enrich_gsea,
    )
)


def _go_enrich(genes: str = ", ".join([]), ontology: str = "bp", **kwargs) -> dict[str, Any]:
    """GO-specific over-representation (biological process / molecular function / cellular component)."""
    kw = dict(kwargs)
    kw.setdefault("question", "")
    kw["_tool_name"] = "go_enrich"
    return _enrich_gsea(genes=genes, library=_ENRICHR_LIBS_GO.get(ontology.lower(), _ENRICHR_LIBS_GO["bp"]), **kw)


register_tool(
    ToolMeta(
        name="go_enrich",
        description="GO term over-representation via Enrichr. Pass gene symbols and ontology=bp|mf|cc (default biological process).",
        domain="transcriptomics",
        requires_input=["genes"],
        produces="artifact",
        func=_go_enrich,
    )
)


# ── Single-cell pipeline: scanpy ───────────────────────────────
def _scrnaseq_pipeline(csv_text: str = "", n_top_genes: int = 50, n_clusters: int = 3, **kwargs) -> dict[str, Any]:
    """Compact scanpy pipeline on a cells x genes count matrix CSV."""
    result = _result("scrnaseq_pipeline")
    if not csv_text:
        result["summary"] = (
            "Provide a cell-by-gene count matrix CSV (rows=cells, columns=genes). "
            "Runs QC -> normalization -> HVG -> PCA -> neighbors -> Leiden -> UMAP stats."
        )
        return result

    try:
        import scanpy as sc
        import anndata as ad
        import numpy as np

        sc.settings.verbosity = 0
        df = pd.read_csv(StringIO(csv_text), index_col=0)
        if df.shape[0] < 10 or df.shape[1] < 5:
            result["summary"] = f"Matrix too small ({df.shape[0]} cells x {df.shape[1]} genes); need >=10 cells and >=5 genes."
            return result

        adata = ad.AnnData(df.astype(np.float32))
        adata.var_names_make_unique()

        # Cell Ranger / scanpy convention: 'MT-' (human) or 'mt-' (mouse), case-insensitive;
        # fall back to a plain 'mt' prefix only for legacy annotations without the dash
        mito_mask = adata.var_names.str.upper().str.startswith("MT-")
        if not mito_mask.any():
            mito_mask = adata.var_names.str.upper().str.startswith("MT")
        adata.obs["pct_mito"] = (
            adata[:, mito_mask].X.sum(axis=1).A1 if hasattr(adata[:, mito_mask].X, "A1") else np.asarray(adata[:, mito_mask].X.sum(axis=1)).ravel()
        ) / np.asarray(adata.X.sum(axis=1)).ravel() * 100 if mito_mask.any() else 0.0

        adata.layers["counts"] = adata.X.copy()
        sc.pp.filter_cells(adata, min_genes=3)
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        n_hvg = min(n_top_genes, adata.n_vars)
        sc.pp.highly_variable_genes(adata, n_top_genes=n_hvg)
        sc.pp.scale(adata, max_value=10)
        # PCA on the flagged highly variable genes; fewer components than genes/cells available
        n_flagged = int(adata.var["highly_variable"].to_numpy().sum())
        mask_var = "highly_variable" if n_flagged >= 3 else None
        n_comps = int(min(10, (n_flagged if mask_var else adata.n_vars) - 1, adata.n_obs - 1))
        sc.tl.pca(adata, n_comps=max(n_comps, 1), mask_var=mask_var)
        sc.pp.neighbors(adata, n_neighbors=min(10, adata.n_obs - 1))

        # Seeded Leiden: an offline run must give the same clusters every time
        def _leiden(resolution: float) -> None:
            try:
                sc.tl.leiden(adata, resolution=resolution, key_added="cluster", flavor="igraph",
                             n_iterations=2, directed=False, random_state=0)
            except Exception:
                sc.tl.leiden(adata, resolution=resolution, key_added="cluster", random_state=0)

        target = max(2, min(int(n_clusters), adata.n_obs // 5)) if adata.n_obs >= 10 else 2
        _leiden(1.0)
        found = int(adata.obs["cluster"].nunique())
        if found != target:
            # one retry at a resolution scaled by the gap; keep whichever partition is closer
            first = adata.obs["cluster"].copy()
            _leiden(max(0.05, min(4.0, target / found)))
            if abs(int(adata.obs["cluster"].nunique()) - target) >= abs(found - target):
                adata.obs["cluster"] = first

        counts_series = adata.obs["cluster"].value_counts()
        cluster_sizes = {str(k): int(v) for k, v in counts_series.items()}
        markers = {}
        try:
            sc.tl.rank_genes_groups(adata, "cluster", method="wilcoxon")
            for cl in counts_series.index[:5]:
                names = adata.uns["rank_genes_groups"]["names"][cl][:5]
                markers[str(cl)] = [n for n in names]
        except Exception:
            pass

        result["data"] = {
            "cells_after_qc": int(adata.n_obs),
            "genes_total": int(adata.n_vars),
            "hvg_used": int(n_hvg),
            "n_clusters_requested": target,
            "clusters": cluster_sizes,
            "top_markers_per_cluster": markers,
            "median_pct_mito": round(float(np.median(adata.obs["pct_mito"])) if mito_mask.any() else 0.0, 2),
        }
        result["status"] = "success"
        result["summary"] = (
            f"scanpy pipeline: {adata.n_obs} cells, {len(cluster_sizes)} clusters "
            f"({', '.join(f'c{k}={v}' for k, v in list(cluster_sizes.items())[:4])})"
        )
        result["warnings"].append(
            "Exploratory clustering only; cluster identity needs marker-based annotation (CellTypist etc.)."
        )
    except ImportError as e:
        result["status"] = "error"
        result["summary"] = f"Missing dependency: {e}. Install: pip install scanpy leidenalg umap-learn"
    except Exception as e:
        result["status"] = "error"
        result["summary"] = f"Single-cell pipeline failed: {e}"

    return result


register_tool(
    ToolMeta(
        name="scrnaseq_pipeline",
        description="Compact scanpy single-cell pipeline on a cell x gene count matrix CSV: QC, normalize, HVG, PCA, neighbors, Leiden clusters, top markers per cluster.",
        domain="transcriptomics",
        requires_input=["csv_text"],
        produces="artifact",
        func=_scrnaseq_pipeline,
    )
)


# ── Structure prediction: ESMFold API ──────────────────────────
def _structure_predict(sequence: str = "", **kwargs) -> dict[str, Any]:
    """Predict 3D structure for a protein sequence via the free ESMFold API."""
    import requests

    result = _result("structure_predict")
    sequence = sequence or next(
        iter(re.findall(r"\b[ACDEFGHIKLMNPQRSTVWY]{30,}\b", (kwargs.get("question") or "").upper())), ""
    )
    sequence = re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "", sequence.upper())
    if len(sequence) < 30:
        result["summary"] = "Need a protein sequence >=30 residues."
        return result
    if len(sequence) > 400:
        result["data"]["note"] = "Sequence truncated to 400 aa for the free API."
        sequence = sequence[:400]

    try:
        resp = requests.post(
            "https://api.esmatlas.com/foldSequence/v1/pdb/",
            data=sequence,
            timeout=120,
            headers={"Content-Type": "text/plain", "User-Agent": "LifeScienceBench/1.0"},
        )
        resp.raise_for_status()
        pdb_text = resp.text

        plddts = []
        for line in pdb_text.splitlines():
            if line.startswith(("ATOM", "HETATM")) and line[76:78].strip() == "B":
                try:
                    plddts.append(float(line[60:66]))
                except ValueError:
                    pass
        mean_plddt = round(sum(plddts) / len(plddts), 2) if plddts else None

        result["data"].update({
            "length_modeled": len(sequence),
            "mean_plddt": mean_plddt,
            "plddt_interpretation": (
                "very high (>90) / high (70-90) / low (50-70) / very low (<50)"
                if mean_plddt is not None else "unavailable"
            ),
            "pdb_preview": "\n".join(pdb_text.splitlines()[:8]) + "\n...",
            "n_atom_records": sum(1 for l in pdb_text.splitlines() if l.startswith("ATOM")),
        })
        if len(pdb_text) > 2_000_000:
            pdb_text = pdb_text[:2_000_000]
            result["warnings"].append("Full PDB exceeds 2 MB; data['pdb_text'] truncated.")
        result["data"]["pdb_text"] = pdb_text
        result["status"] = "success"
        result["summary"] = (
            f"ESMFold model built for {len(sequence)} aa"
            + (f"; mean pLDDT {mean_plddt}" if mean_plddt else "")
        )
        result["warnings"].extend([
            "Free ESMFold web API — no SLURM-grade accuracy guarantees; for high-confidence work use local ESMFold/Boltz-2.",
            "Full PDB returned in data; save to file for visualization.",
        ])
    except Exception as e:
        return error_result("structure_predict", e)

    return result


register_tool(
    ToolMeta(
        name="structure_predict",
        description="Predict protein 3D structure (PDB) from sequence via ESMFold API, with mean pLDDT confidence. For heavier needs: local Boltz-2.",
        domain="structure",
        requires_input=["sequence"],
        produces="artifact",
        func=_structure_predict,
    )
)


# ── MHC binding: IEDB API ──────────────────────────────────────


def _mhc_binding(sequence: str = "", allele: str = "HLA-A*02:01", level: str = "mhc1", length: int = 9, **kwargs) -> dict[str, Any]:
    """Peptide-MHC binding predictions via the public IEDB API."""
    result = _result("mhc_binding")
    sequence = sequence or next(
        iter(re.findall(r"\b[ACDEFGHIKLMNPQRSTVWY]{8,}\b", (kwargs.get("question") or "").upper())), ""
    )
    sequence = re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "", sequence.upper())
    if len(sequence) < 8:
        result["summary"] = "Provide a protein sequence (>=8 aa) for MHC binding prediction."
        return result

    method = "mhci" if level.lower() in ("mhc1", "i", "mhci") else "mhcii"
    try:
        params = {
            "method": "recommended",
            "sequence_text": sequence,
        }
        if method == "mhci":
            params.update({"allele": allele, "length": str(length)})
        else:
            params.update({"allele": allele, "length": "15"})
        text = post_form(f"https://tools-cluster-interface.iedb.org/tools_api/{method}/", params, timeout=90)

        lines = [l for l in text.strip().splitlines() if l.strip()]
        if not lines or "error" in lines[0].lower():
            result["status"] = "error"
            result["summary"] = f"IEDB API issue: {lines[0][:150] if lines else 'empty response'}"
            return result
        header = lines[0].split("\t")
        rows = []
        for line in lines[1:]:
            cols = line.split("\t")
            row = dict(zip(header, cols))
            rows.append(row)

        def ic50(r):
            try:
                return float(r.get("ic50", r.get("IC50", "")))
            except ValueError:
                return float("inf")

        rows_sorted = sorted(rows, key=ic50)[:10]
        binders = [
            {
                "allele": r.get("allele"),
                "peptide": r.get("peptide"),
                "start": r.get("start"),
                "end": r.get("end"),
                "ic50_nm": r.get("ic50", r.get("IC50")),
                "percentile": r.get("percentile_rank", r.get("percentile_rank")),
                "method": r.get("method"),
            }
            for r in rows_sorted
        ]
        strong = sum(1 for r in rows if ic50(r) < 50)
        result["data"] = {"allele": allele, "predictions_top10": binders, "strong_binders_ic50_lt50": strong, "total_predictions": len(rows)}
        result["status"] = "success"
        top_pep = binders[0]["peptide"] if binders else "-"
        result["summary"] = (
            f"IEDB {allele}: {len(rows)} peptides scored, {strong} strong binders (IC50<50nM); best: {top_pep}"
        )
        result["warnings"].append("Computational binding predictions — immunogenicity requires experimental validation.")
    except Exception as e:
        return error_result("mhc_binding", e)

    return result


register_tool(
    ToolMeta(
        name="mhc_binding",
        description="Peptide-MHC binding predictions via IEDB API: MHC-I (default HLA-A*02:01, 9-mers) and MHC-II alleles; returns IC50-ranked epitopes.",
        domain="immunology",
        requires_input=["sequence"],
        produces="artifact",
        func=_mhc_binding,
    )
)
