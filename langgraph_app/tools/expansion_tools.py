"""
LangGraph LifeScienceBench - Expansion Tools (ClawBio-inspired + domain sweeps).
Native, dependency-light implementations of researcher workflows popularized by
the ClawBio skill library (credit: Manuel Corpas & contributors, MIT) plus
additional API wrappers across chemistry, oncology, healthcare and funding.

Domains touched: genomics/popgen, transcriptomics, proteomics, chemistry,
target triage, healthcare vocabularies, public health, medical devices, grants.
"""

import json
import math
import re
from io import StringIO
from typing import Any

import numpy as np
import pandas as pd

from .registry import ToolMeta, register_tool
from ._http import get_json, get_text, error_result, clean_query_value


def _result(tool: str) -> dict[str, Any]:
    return {"tool": tool, "status": "abstain", "summary": "", "data": {}, "warnings": []}


# ── Polygenic Risk Scores (PGS Catalog or local weights) ───────
def _prs_apply_pgs(pgs_id: str = "", genotypes: str = "", weights_csv: str = "", ancestry: str = "", **kwargs) -> dict[str, Any]:
    """Apply a PRS model to a genotype table (SNV,genotype per row).

    Weights come from either the PGS Catalog (`pgs_id`, requires network access
    to the scoring-file mirror) or an inline `weights_csv` (rsid,effect_allele,weight).
    """
    import requests

    result = _result("prs_apply_pgs")
    q_text = kwargs.get("question") or ""
    if not pgs_id and not weights_csv:
        m = re.search(r"PGS\d{6}", q_text)
        pgs_id = m.group(0) if m else ""
    pid = str(pgs_id).strip()

    weights: list[dict[str, Any]] = []
    score_name = pid or "local_weights"
    meta: dict[str, Any] = {"id": "local_weights"}

    try:
        if pid:
            meta = get_json(f"https://www.pgscatalog.org/rest/score/{pid}")
            score_name = meta.get("id", pid)
            eff_url = f"https://ftp.pgscatalog.org/pub/pgscatalog/files/scores/{pid}/{pid}.txt.gz"
            import gzip
            try:
                resp = requests.get(eff_url, timeout=60)
            except requests.RequestException as e:
                result["status"] = "none"
                result["summary"] = (
                    f"PGS scoring-file mirror unreachable ({type(e).__name__}). "
                    f"Pass weights_csv (rsid,effect_allele,weight) instead."
                )
                result["warnings"].append(
                    "Some networks DNS-block ftp.pgscatalog.org; download the file manually and pass weights_csv."
                )
                return result
            if resp.status_code != 200:
                result["status"] = "none"
                result["summary"] = (
                    f"Scoring file for {pid} not retrievable (HTTP {resp.status_code}). "
                    "Alternatively pass weights_csv (rsid,effect_allele,weight)."
                )
                return result
            text = gzip.decompress(resp.content).decode("utf-8", errors="replace")
        elif weights_csv.strip():
            text = weights_csv
        else:
            result["summary"] = (
                "Provide a PGS Catalog ID (e.g. PGS000013) or inline weights_csv "
                "(columns: rsid,effect_allele,weight) plus a genotype table."
            )
            return result

        # Locate columns from the file's own header: PGS Catalog scoring files announce
        # them in a '#' header, inline weight tables may carry a plain header row
        col_idx: dict[str, int] | None = None
        for line in text.splitlines():
            stripped = line.lstrip("#").strip()
            if not stripped or not ("\t" in line or "," in line):
                continue
            if not line.startswith("#") and not stripped.lower().startswith(("rsid", "rs_number", "snp", "hmvar")):
                continue
            names = [c.strip().lower() for c in stripped.replace("\t", ",").split(",")]
            rs_i = next((i for i, n in enumerate(names) if n in ("rsid", "rs_number")), None)
            ea_i = next((i for i, n in enumerate(names) if n == "effect_allele"), None)
            w_i = next((i for i, n in enumerate(names) if n in ("effect_weight", "weight")), None)
            if rs_i is not None and ea_i is not None and w_i is not None:
                col_idx = {"rsid": rs_i, "ea": ea_i, "w": w_i}
                break

        for line in text.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            cols = line.split("\t") if "\t" in line else line.split(",")
            if col_idx:
                try:
                    weights.append({"rsid": cols[col_idx["rsid"]].strip(),
                                    "effect_allele": cols[col_idx["ea"]].strip().upper(),
                                    "weight": float(cols[col_idx["w"]])})
                except (ValueError, IndexError):
                    continue
            elif not pid and len(cols) == 3:
                # inline table: rsid,effect_allele,weight (its header row fails float() and is skipped)
                try:
                    weights.append({"rsid": cols[0].strip(), "effect_allele": cols[1].strip().upper(),
                                    "weight": float(cols[2])})
                except ValueError:
                    continue
        if not weights:
            result["summary"] = (
                f"No weight lines could be parsed for {score_name}. "
                + ("PGS scoring files need a '#' header naming rsID, effect_allele and effect_weight."
                   if pid else "Inline weights_csv expects columns rsid,effect_allele,weight.")
            )
            return result

        geno: dict[str, str] = {}
        if genotypes:
            df = pd.read_csv(StringIO(genotypes))
            lower = {c.lower(): c for c in df.columns}
            rs_col = next((lower[k] for k in lower if k in ("rsid", "rs", "rs_number", "snp")), None)
            gt_col = next((lower[k] for k in lower if k in ("genotype", "gt", "call")), None)
            if rs_col and gt_col:
                geno = {str(r[rs_col]).strip(): str(r[gt_col]).upper() for _, r in df.iterrows()}
        else:
            q = kwargs.get("question") or ""
            for m in re.finditer(r"(rs\d+)\s*[:=]?\s*([ACGT]{1,2}(?:/[ACGT])?)", q.upper()):
                geno[m.group(1)] = m.group(2).replace("/", "")

        matched = missing = unsupported = 0
        score = 0.0
        per_variant = []
        for w in weights:
            gt = geno.get(w["rsid"])
            if gt is None:
                missing += 1
                continue
            if len(w["effect_allele"]) != 1:
                # indel effect alleles cannot be dosed with the single-letter scan below
                unsupported += 1
                continue
            alleles = re.findall(r"[ACGT]", gt)
            dose = sum(1 for a in alleles if a == w["effect_allele"])
            contrib = dose * w["weight"]
            score += contrib
            matched += 1
            if len(per_variant) < 12:
                per_variant.append({"rsid": w["rsid"], "genotype": gt,
                                    "effect_allele": w["effect_allele"],
                                    "dose": dose, "contribution": round(contrib, 4)})
        if unsupported:
            result["warnings"].append(
                f"{unsupported} variant(s) with a multi-base (indel) effect allele were skipped - "
                "this tool only doses single-base variants."
            )
        if ancestry:
            result["warnings"].append(
                f"ancestry='{ancestry}' was recorded but no ancestry-specific re-weighting was applied; "
                "the weights are used as supplied."
            )
        result["data"] = {
            "pgs_id": score_name,
            "trait": (meta.get("trait_reported") or meta.get("trait_mapped") or ""),
            "ancestry_filter": ancestry or None,
            "n_variants_in_model": len(weights),
            "n_matched": matched,
            "n_missing": missing,
            "n_unsupported_indel": unsupported,
            "prs_unnormalized": round(score, 4),
            "coverage_pct": round(100 * matched / max(len(weights), 1), 1),
            "per_variant_sample": per_variant,
        }
        result["status"] = "success" if matched else "none"
        result["summary"] = (
            f"{score_name}: PRS {score:.3f} from {matched}/{len(weights)} matched variants "
            f"({result['data']['coverage_pct']}% coverage)"
        )
        result["warnings"].extend([
            "Raw (unnormalized) score - compare against the published distribution before interpretation.",
            "Research use only; not a diagnostic.",
        ])
    except Exception as e:
        return error_result("prs_apply_pgs", e)

    return result


register_tool(
    ToolMeta(
        name="prs_apply_pgs",
        description="Apply a PGS Catalog polygenic score (PGSxxxxxx) to a genotype table (rsid,genotype CSV) - raw PRS, coverage %, per-variant contributions.",
        domain="genomics",
        requires_input=["pgs_id"],
        produces="artifact",
        func=_prs_apply_pgs,
    )
)


# ── Fine-mapping via Approximate Bayes Factors ─────────────────
def _finemap_abf(csv_text: str = "", n_cases: int = 0, n_controls: int = 0, prior_prob: float = 1e-4, **kwargs) -> dict[str, Any]:
    """ABF-based regional fine-mapping (Wellcome Trust formulation) from GWAS summary stats."""
    result = _result("finemap_abf")
    if not csv_text:
        result["summary"] = (
            "Provide a summary-statistics CSV with columns snp,beta,se (the ABF needs the standard "
            "errors); n_cases/n_controls are only recorded with the result."
        )
        return result

    try:
        df = pd.read_csv(StringIO(csv_text))
        lower = {c.lower(): c for c in df.columns}
        req = ["snp", "beta", "se"]
        if any(r not in lower for r in req):
            result["summary"] = f"CSV must contain columns: {req}"
            return result

        w2 = 0.04 ** 2  # causal-effect SD (sigma=0.04), Wellcome convention
        # A per-variant standard error is required: it comes from the CSV, or - for a
        # case-control locus - from the supplied sample size and the allele frequency,
        # var(log OR) ~ 1 / (2 * MAF * (1 - MAF) * N_eff), N_eff = 4 / (1/N_case + 1/N_control)
        n_eff = 0.0
        if n_cases and n_controls:
            n_eff = 4.0 / (1.0 / float(n_cases) + 1.0 / float(n_controls))
        elif n_cases or n_controls:
            n_eff = float(n_cases or n_controls)
        if n_eff and n_cases and n_controls:
            result["warnings"].append(
                f"n_cases/n_controls ({n_cases}/{n_controls}) are recorded but not used: the ABF "
                "uses the standard errors in the CSV."
            )

        abfs = []
        for _, row in df.iterrows():
            se = float(row[lower["se"]])
            beta = float(row[lower["beta"]])
            z = beta / se if se > 0 else 0.0
            abf = math.sqrt(se**2 / (se**2 + w2)) * math.exp(
                (z**2) * w2 / (2 * (se**2 + w2))
            )
            abfs.append(max(abf, 1e-300))

        total_bf = float(np.sum(abfs))
        denom = 1.0 + total_bf * prior_prob
        posts_abs = [a * prior_prob / denom for a in abfs]
        # locus-conditioned posterior (standard fine-mapping report)
        sum_abf = float(sum(abfs))
        posts_cond = [a / sum_abf for a in abfs] if sum_abf > 0 else [0.0] * len(abfs)

        out = pd.DataFrame({
            "snp": df[lower["snp"]],
            "beta": df[lower["beta"]],
            "se": df[lower["se"]],
            "posterior_prob": np.round(posts_cond, 5),
            "posterior_abs": np.round(posts_abs, 8),
        }).sort_values("posterior_prob", ascending=False)

        cum = out["posterior_prob"].cumsum()
        cred95 = int((cum <= 0.95).sum()) + 1
        result["data"] = {
            "n_variants": int(len(out)),
            "prior_prob_per_variant": prior_prob,
            "n_cases": n_cases or None,
            "n_controls": n_controls or None,
            "locus_posterior_absolute": round(min(total_bf * prior_prob / denom, 1.0), 4),
            "credible_set_95_size": cred95,
            "top_variants": out.head(8).to_dict(orient="records"),
        }
        result["status"] = "success"
        top = out.iloc[0]
        result["summary"] = (
            f"Fine-mapping: lead {top['snp']} PP={top['posterior_prob']:.3f}; "
            f"95% credible set of {cred95} variant(s)"
        )
        result["warnings"].append(
            "Single-causal-variant assumption; SuSiE needed for multi-signal loci."
        )
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="finemap_abf",
        description="Approximate-Bayes-Factor regional fine-mapping from GWAS summary stats (snp,beta,se CSV + case/control Ns): posterior probabilities and 95% credible set.",
        domain="genomics",
        requires_input=["csv_text"],
        produces="artifact",
        func=_finemap_abf,
    )
)


# ── Two-sample Mendelian Randomisation ─────────────────────────
def _mr_two_sample(csv_text: str = "", **kwargs) -> dict[str, Any]:
    """Two-sample MR (Wald ratios, IVW fixed- and random-effects, MR-Egger) from instrument table."""
    result = _result("mr_two_sample")
    if not csv_text:
        result["summary"] = (
            "Provide CSV columns: snp, beta_exposure, se_exposure, beta_outcome, se_outcome."
        )
        return result

    try:
        df = pd.read_csv(StringIO(csv_text))
        lower = {c.lower(): c for c in df.columns}
        need = ["snp", "beta_exposure", "se_exposure", "beta_outcome", "se_outcome"]
        if any(n not in lower for n in need):
            result["summary"] = f"CSV must contain: {need}"
            return result

        bx = df[lower["beta_exposure"]].astype(float)
        sx = df[lower["se_exposure"]].astype(float)
        by = df[lower["beta_outcome"]].astype(float)
        sy = df[lower["se_outcome"]].astype(float)
        keep = (sx > 0) & (sy > 0) & bx.notna() & by.notna()
        bx, sx, by, sy = bx[keep], sx[keep], by[keep], sy[keep]
        nsnp = int(len(bx))
        if nsnp == 0:
            result["status"] = "none"
            result["summary"] = "No valid instruments after filtering."
            return result

        w = 1.0 / sy**2
        # IVW (fixed-effect form of the ratio estimator)
        ivw_beta = float((by * bx * w).sum() / (bx * bx * w).sum())
        ivw_se = float(math.sqrt(1.0 / (bx * bx * w).sum()))
        ivw_z = ivw_beta / ivw_se
        from scipy.stats import norm
        ivw_p = 2 * (1 - norm.cdf(abs(ivw_z)))

        # Cochran's Q and I^2 measure heterogeneity of the per-SNP ratio estimates; the
        # multiplicative random-effects SE is inflated by sqrt(Q / (m - 1)) when Q exceeds m - 1
        q_stat = float((w.values * (by.values - ivw_beta * bx.values) ** 2).sum()) if nsnp > 1 else 0.0
        i2 = max(0.0, (q_stat - (nsnp - 1)) / q_stat) if nsnp > 1 and q_stat > 0 else 0.0
        ivw_se_re = ivw_se * math.sqrt(max(1.0, q_stat / (nsnp - 1))) if nsnp > 1 else ivw_se
        ivw_p_re = 2 * (1 - norm.cdf(abs(ivw_beta / ivw_se_re)))

        methods = [{"method": "IVW", "nsnp": nsnp, "b": round(ivw_beta, 5),
                    "se": round(ivw_se, 5), "p": float(f"{ivw_p:.3e}")},
                   {"method": "IVW random-effects", "nsnp": nsnp, "b": round(ivw_beta, 5),
                    "se": round(ivw_se_re, 5), "p": float(f"{ivw_p_re:.3e}"),
                    "Q": round(q_stat, 4), "I2": round(i2, 3)}]
        if nsnp > 1 and i2 > 0.5:
            result["warnings"].append(
                f"High instrument heterogeneity (I2={i2:.2f}, Q={q_stat:.2f}) - pleiotropy is likely; "
                "use the random-effects SE and treat the causal estimate with caution."
            )

        per_snp = []
        for i in range(nsnp):
            if bx.iloc[i] != 0:
                per_snp.append({
                    "snp": str(df[keep][lower['snp']].iloc[i]),
                    "wald_ratio": round(float(by.iloc[i] / bx.iloc[i]), 5),
                })

        egger_note = ""
        if nsnp >= 3:
            X = np.column_stack([np.ones(nsnp), bx.values])
            Wd = np.diag(w.values)
            coef = np.linalg.lstsq(X.T @ Wd @ X, X.T @ Wd @ by.values, rcond=None)[0]
            egger_b, intercept = float(coef[1]), float(coef[0])
            methods.append({"method": "MR-Egger", "nsnp": nsnp,
                            "b": round(egger_b, 5), "intercept": round(intercept, 6),
                            "note": "nonzero intercept suggests pleiotropy"})
            egger_note = "; Egger slope %.3f (intercept %.4f)" % (egger_b, intercept)

        direction = "risk-increasing" if ivw_beta > 0 else "protective"
        result["data"] = {
            "n_instruments": nsnp,
            "methods": methods,
            "per_snp_wald_top10": sorted(per_snp, key=lambda x: abs(x["wald_ratio"]), reverse=True)[:10],
        }
        result["status"] = "success"
        result["summary"] = (
            f"MR ({nsnp} SNPs): IVW b={ivw_beta:.4f} (p={ivw_p:.2e}; random-effects p={ivw_p_re:.2e}, "
            f"I2={i2:.2f}) - {direction}{egger_note}"
        )
        result["warnings"].extend([
            "Assumes relevance/independence/exclusion-restriction; check heterogeneity and Steiger direction separately.",
            "Instrument strength (F-statistics) not verified here.",
        ])
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="mr_two_sample",
        description="Two-sample Mendelian Randomisation from an instrument table (snp,beta/se exposure + outcome): Wald ratios, IVW estimate, MR-Egger with intercept.",
        domain="statistics",
        requires_input=["csv_text"],
        produces="artifact",
        func=_mr_two_sample,
    )
)


# ── Rare loss-of-function screen from annotated VCF ────────────
_LOF_TERMS = {"stop_gained", "frameshift_variant", "splice_acceptor_variant",
              "splice_donor_variant", "start_lost", "transcript_ablation"}
# Uppercase gene symbol (optionally hyphenated); Ensembl IDs are filtered separately
_GENE_SYMBOL = re.compile(r"^[A-Z][A-Z0-9]+(?:-[A-Z0-9]+)*$")
_IMPACT_TERMS = {"HIGH", "MODERATE", "LOW", "MODIFIER"}


def _annotation_gene(parts: list[str], conseq_idx: int) -> str:
    """Gene symbol of one VEP CSQ / SnpEff ANN entry given its consequence field index.

    Both formats place the symbol two fields after the consequence (IMPACT sits between);
    trimmed custom layouts fall back to the first later field that looks like a symbol.
    """
    if conseq_idx + 2 < len(parts):
        cand = parts[conseq_idx + 2]
        if cand not in _IMPACT_TERMS and not cand.startswith("ENS") and _GENE_SYMBOL.match(cand):
            return cand
    return next(
        (p for i, p in enumerate(parts)
         if i > conseq_idx and p not in _IMPACT_TERMS
         and not p.startswith("ENS") and _GENE_SYMBOL.match(p)),
        "",
    )


def _rare_lof_screen(vcf_text: str = "", max_af: float = 0.001, **kwargs) -> dict[str, Any]:
    """Screen a VEP/CSQ-annotated VCF for rare predicted loss-of-function variants."""
    result = _result("rare_lof_screen")
    text = vcf_text or (kwargs.get("question") or "")
    if not text.strip():
        result["summary"] = "Provide VCF text with VEP CSQ/ANN annotations."
        return result

    hits = []
    n_lines = 0
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        n_lines += 1
        cols = line.split("\t")
        if len(cols) < 8:
            continue
        info = cols[7]
        csq_m = re.search(r"(?:CSQ|ANN)=([^;\t]+)", info)
        if not csq_m:
            continue
        af_m = re.search(r"(?:^|;)AF=([^;]+)", info)
        try:
            af = min(float(x) for x in af_m.group(1).split(",")) if af_m else 0.0
        except ValueError:
            af = 0.0
        for ann in csq_m.group(1).split(","):
            parts = ann.split("|")
            conseq_idx = next((i for i, p in enumerate(parts) if p in _LOF_TERMS), None)
            if conseq_idx is None:
                # compound term, e.g. "stop_gained&splice_region_variant"
                alt_idx = next((i for i, p in enumerate(parts) if any(t in p for t in _LOF_TERMS)), None)
                if alt_idx is None:
                    continue
                conseq_idx = alt_idx
            conseq = next(t for t in _LOF_TERMS if t in parts[conseq_idx])
            gene = _annotation_gene(parts, conseq_idx)
            if af <= max_af:
                hits.append({
                    "locus": f"{cols[0]}:{cols[1]} {cols[3]}>{cols[4]}",
                    "gene": gene,
                    "consequence": conseq,
                    "af": af,
                    "id": cols[2] if cols[2] != "." else "",
                })
                break

    result["data"] = {
        "variant_records_scanned": n_lines,
        "lof_threshold_af": max_af,
        "n_rare_lof": len(hits),
        "genes_hit": sorted({h["gene"] for h in hits if h["gene"]}),
        "variants": hits[:20],
    }
    result["status"] = "success" if hits else "none"
    genes = ", ".join(list(result["data"]["genes_hit"])[:5])
    result["summary"] = (
        f"{len(hits)} rare LoF variant(s) across {len(result['data']['genes_hit'])} gene(s)"
        + (f"; e.g. {genes}" if genes else "")
    )
    result["warnings"].append(
        "Consequence strings depend on the annotation format (VEP CSQ vs SnpEff ANN); verify calls in a certified pipeline."
    )
    return result


register_tool(
    ToolMeta(
        name="rare_lof_screen",
        description="Screen CSQ/ANN-annotated VCF text for rare (AF<=0.001) loss-of-function variants: stop_gained, frameshift, splice, start_lost.",
        domain="genomics",
        requires_input=["vcf_text"],
        produces="artifact",
        func=_rare_lof_screen,
    )
)


# ── Cell-type specificity (tau index) ──────────────────────────
def _tau_specificity(csv_text: str = "", top_n: int = 10, **kwargs) -> dict[str, Any]:
    """Tau specificity index + bimodality per gene from a gene x condition matrix."""
    result = _result("tau_specificity")
    if not csv_text:
        result["summary"] = "Provide a gene-by-condition expression matrix CSV (rows=genes, cols=cell types/tissues)."
        return result

    try:
        df = pd.read_csv(StringIO(csv_text), index_col=0)
        if df.shape[1] < 3:
            result["summary"] = f"Need >=3 condition columns, got {df.shape[1]}."
            return result

        def sarle_bimodality(x: np.ndarray) -> float:
            # Sarle's bimodality coefficient, BC = (g1^2 + 1) / (g2 + 3 (n-1)^2 / ((n-2)(n-3))),
            # from sample skewness g1 and sample *excess* kurtosis g2; > 0.555 suggests bimodality
            n = len(x)
            if n < 5:
                return 0.555  # neutral; statistic undefined below 5 samples
            m, s = x.mean(), x.std(ddof=1)
            if s == 0:
                return 0.555
            sk = (n * ((x - m) ** 3)).sum() / ((n - 1) * (n - 2) * s**3)
            ex = (n * (n + 1) * ((x - m) ** 4)).sum() / ((n - 1) * (n - 2) * (n - 3) * s**4)
            kurt = ex - 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))
            return float((sk**2 + 1) / (kurt + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))))

        rows = []
        n_nan = 0
        for gene, vals in df.iterrows():
            v = vals.astype(float).to_numpy(dtype=float)
            n_nan += int(np.isnan(v).sum())
            v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
            vmax = v.max()
            # Yanai et al. 2005: tau = sum(1 - x_i / x_max) / (n - 1). A gene with no
            # detectable expression has no peak, so its specificity is undefined.
            tau = float((1 - v / vmax).sum() / (len(v) - 1)) if vmax > 0 else None
            rows.append({
                "gene": str(gene),
                "tau": round(tau, 3) if tau is not None else None,
                "peak_condition": str(vals.idxmax()),
                "bimodality": round(sarle_bimodality(v), 3),
            })
        out = pd.DataFrame(rows).sort_values("tau", ascending=False)

        specific = out[out.tau >= 0.85]
        result["data"] = {
            "n_genes": len(out),
            "n_conditions": int(df.shape[1]),
            "n_specific_tau_ge_085": int(len(specific)),
            "most_specific": out.head(top_n).to_dict(orient="records"),
        }
        result["status"] = "success"
        g0 = out.iloc[0]
        result["summary"] = (
            f"Tau specificity: {len(specific)}/{len(out)} genes tau>=0.85; "
            f"most specific: {g0['gene']} (tau {g0['tau']}) peaking in {g0['peak_condition']}"
        )
        result["warnings"].append(
            "Tau depends on expression scale; use normalized/TPM-like input. Bimodality>0.555 hints at substructure."
        )
        if n_nan:
            result["warnings"].append(
                f"{n_nan} missing expression value(s) treated as 0; genes without a peak have tau=null."
            )
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="tau_specificity",
        description="Cell-type/tissue specificity analysis: tau index, Sarle bimodality, peak condition per gene from a gene-by-condition expression CSV.",
        domain="transcriptomics",
        requires_input=["csv_text"],
        produces="artifact",
        func=_tau_specificity,
    )
)


# ── Affinity proteomics differential analysis ──────────────────
def _affinity_prot_de(csv_text: str = "", padj_cutoff: float = 0.05, **kwargs) -> dict[str, Any]:
    """Olink/SomaScan-style NPX/RFU matrix differential abundance with BH-FDR."""
    from scipy import stats as sps
    from statsmodels.stats.multitest import multipletests

    result = _result("affinity_prot_de")
    if not csv_text:
        result["summary"] = (
            "Provide a protein-by-sample NPX/RFU matrix CSV; name sample columns "
            "'ctrl_1, treat_1' (groups inferred from prefix)."
        )
        return result

    try:
        df = pd.read_csv(StringIO(csv_text), index_col=0)
        groups = [c.rsplit("_", 1)[0] for c in df.columns]
        uniq = sorted(set(groups))
        if len(uniq) != 2:
            result["summary"] = f"Could not resolve exactly 2 groups from column prefixes (found {uniq})."
            return result

        gA = [c for c, g in zip(df.columns, groups) if g == uniq[0]]
        gB = [c for c, g in zip(df.columns, groups) if g == uniq[1]]
        rows = []
        for prot in df.index:
            a = pd.to_numeric(df.loc[prot, gA], errors="coerce").dropna().astype(float).values
            b = pd.to_numeric(df.loc[prot, gB], errors="coerce").dropna().astype(float).values
            if len(a) < 2 or len(b) < 2:
                continue
            t, p = sps.ttest_ind(b, a, equal_var=False)
            rows.append({"protein": str(prot), "mean_" + uniq[0]: round(float(a.mean()), 3),
                         "mean_" + uniq[1]: round(float(b.mean()), 3),
                         "delta": round(float(b.mean() - a.mean()), 3), "p": float(p)})
        if not rows:
            result["status"] = "none"
            result["summary"] = "Not enough numeric samples per group."
            return result

        res = pd.DataFrame(rows)
        res["padj"] = multipletests(res["p"], method="fdr_bh")[1]
        res = res.sort_values("p")
        sig_up = res[(res.padj < padj_cutoff) & (res.delta > 0)]
        sig_dn = res[(res.padj < padj_cutoff) & (res.delta < 0)]

        result["data"] = {
            "comparison": f"{uniq[1]} vs {uniq[0]}",
            "n_proteins_tested": int(len(res)),
            "n_sig_fdr": int((res.padj < padj_cutoff).sum()),
            "n_sig_up": int(len(sig_up)),
            "n_sig_down": int(len(sig_dn)),
            "top_proteins": json.loads(res.head(10).to_json(orient="records")),
        }
        result["status"] = "success"
        result["summary"] = (
            f"Affinity-proteomics DA ({uniq[1]} vs {uniq[0]}): "
            f"{len(sig_up)} up / {len(sig_dn)} down at FDR<{padj_cutoff}"
        )
        result["warnings"].append(
            "Welch t-tests on log-scale intensities; use mixed models for multi-plate designs."
        )
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="affinity_prot_de",
        description="Olink/SomaScan-style differential protein abundance: Welch tests + BH-FDR on an NPX/RFU protein-by-sample CSV (ctrl_/treat_ prefixes).",
        domain="omics",
        requires_input=["csv_text"],
        produces="artifact",
        func=_affinity_prot_de,
    )
)


# ── MedChem alerts via RDKit FilterCatalog ─────────────────────
def _medchem_alerts(smiles_list: str = "", **kwargs) -> dict[str, Any]:
    """PAINS/BRENK structural alerts + rule checks for a SMILES list."""
    result = _result("medchem_alerts")
    items = [s.strip() for s in re.split(r"[\n,]+", smiles_list or "") if s.strip()]
    if not items:
        q = kwargs.get("question") or ""
        m = re.search(r"SMILES\s*[:=]\s*(\S+)", q, re.IGNORECASE)
        items = [m.group(1)] if m else []
    if not items:
        result["summary"] = "Provide SMILES strings to screen for structural alerts."
        return result

    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
        from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams

        RDLogger.logger().setLevel(RDLogger.ERROR)
        params = FilterCatalogParams()
        params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
        params.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK)
        catalog = FilterCatalog(params)

        rows = []
        for smi in items:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                rows.append({"input": smi, "valid": False})
                continue
            matches = sorted({e.GetDescription().split(";")[0] for e in catalog.GetMatches(mol)})
            mw = Descriptors.MolWt(mol)
            logp = Descriptors.MolLogP(mol)
            hbd = Lipinski.NumHDonors(mol)
            hba = Lipinski.NumHAcceptors(mol)
            rows.append({
                "input": smi, "valid": True,
                "alerts": matches[:6],
                "n_alerts": len(matches),
                "mw": round(mw, 1), "logp": round(logp, 2), "hbd": hbd, "hba": hba,
                "tpsa": round(rdMolDescriptors.CalcTPSA(mol), 1),
                "ro5_violations": int(sum([mw > 500, logp > 5, hbd > 5, hba > 10])),
            })

        if not any(r["valid"] for r in rows):
            result["status"] = "error"
            result["summary"] = f"No valid SMILES to screen ({len(rows)} unparseable input(s))."
            result["data"] = {"screened": len(items), "compounds": rows}
            return result
        flagged = [r for r in rows if r.get("valid") and r.get("n_alerts", 0) > 0]
        names = ", ".join(flagged[0]["alerts"][:2]) if flagged else "none"
        result["data"] = {"screened": len(items), "with_alerts": len(flagged), "compounds": rows}
        result["status"] = "success"
        result["summary"] = (
            f"{len(items)} SMILES screened: {len(flagged)} carry PAINS/BRENK alerts ({names})"
        )
        result["warnings"].append("Alerts are filters, not proof of assay interference.")
    except ImportError:
        result["status"] = "error"
        result["summary"] = "RDKit not installed. Install: pip install rdkit"
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="medchem_alerts",
        description="MedChem triage via RDKit FilterCatalog: PAINS + BRENK structural alerts, MW/LogP/HBD/HBA/TPSA, Ro5 violations per SMILES list.",
        domain="chemistry",
        requires_input=["smiles_list"],
        produces="artifact",
        func=_medchem_alerts,
    )
)


# ── Diversity picking (MaxMin) ─────────────────────────────────
def _diversity_pick_maxmin(smiles_list: str = "", n_pick: int = 5, **kwargs) -> dict[str, Any]:
    """Pick maximally diverse compounds from a list using RDKit MaxMin on Morgan FPS."""
    result = _result("diversity_pick_maxmin")
    items = [s.strip() for s in re.split(r"[\n,]+", smiles_list or "") if s.strip()]
    if len(items) < 3:
        result["summary"] = "Provide at least 3 SMILES to pick a diverse subset from."
        return result
    n_pick = max(1, min(int(n_pick), len(items)))

    try:
        from rdkit import Chem, DataStructs, RDLogger
        from rdkit.Chem import rdFingerprintGenerator
        from rdkit.SimDivFilters.rdSimDivPickers import MaxMinPicker

        RDLogger.logger().setLevel(RDLogger.ERROR)
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        valid, fps = [], []
        for smi in items:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            valid.append(smi)
            fps.append(gen.GetFingerprint(mol))
        if not fps:
            result["status"] = "error"
            result["summary"] = f"No valid SMILES to pick from ({len(items)} unparseable input(s))."
            return result
        if len(fps) <= n_pick:
            result["data"] = {"picked": [{"index": i, "smiles": s} for i, s in enumerate(valid)],
                              "note": "fewer valid molecules than requested picks"}
            result["status"] = "success"
            result["summary"] = f"Returned all {len(valid)} valid input molecule(s) (fewer than {n_pick} requested picks)"
            if len(valid) < len(items):
                result["warnings"].append(f"{len(items) - len(valid)} unparseable SMILES skipped.")
            return result

        picker = MaxMinPicker()
        idx = list(picker.LazyBitVectorPick(fps, len(fps), n_pick, seed=42))
        picked = [{"index": int(i), "smiles": valid[int(i)],
                   "canonical_smiles": Chem.MolToSmiles(Chem.MolFromSmiles(valid[int(i)]))}
                  for i in idx]
        result["data"] = {
            "n_input_valid": len(valid),
            "requested": n_pick,
            "picked": picked,
            "method": "MaxMin on Morgan-r2 Tanimoto distance",
        }
        result["status"] = "success"
        result["summary"] = f"Picked {len(picked)} diverse compound(s) from {len(valid)} valid inputs"
    except ImportError:
        result["status"] = "error"
        result["summary"] = "RDKit not installed. Install: pip install rdkit"
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="diversity_pick_maxmin",
        description="Select a structurally diverse subset from a SMILES library via RDKit MaxMin (Morgan/Tanimoto) - screening plate design.",
        domain="chemistry",
        requires_input=["smiles_list"],
        produces="artifact",
        func=_diversity_pick_maxmin,
    )
)


# ── NLM Clinical Tables (ICD-10-CM / RxTerms / LOINC) ──────────
_CLINICAL_TABLES = {
    "icd10cm": "https://clinicaltables.nlm.nih.gov/api/icd10cm/v3/search",
    "rxterms": "https://clinicaltables.nlm.nih.gov/api/rxterms/v3/search",
}


def _clinical_tables_search(term: str = "", db: str = "icd10cm", limit: int = 8, **kwargs) -> dict[str, Any]:
    """Search free NLM clinical vocabularies: ICD-10-CM codes or RxTerms drug strengths."""
    result = _result("clinical_tables_search")
    q = term or (kwargs.get("question") or "").strip(" ?.")
    db_l = db.strip().lower()
    if db_l not in _CLINICAL_TABLES:
        result["summary"] = "db must be one of: icd10cm, rxterms"
        return result
    if not q:
        result["summary"] = "Provide a search term (code fragment or drug name)."
        return result

    try:
        data = get_json(_CLINICAL_TABLES[db_l], params={"terms": q, "maxList": str(min(int(limit), 500)), "sf": "code,name"})
        total = int(data[0]) if isinstance(data, list) and data else 0
        rows_raw = data[3] if isinstance(data, list) and len(data) > 3 else []
        entries = []
        for row in rows_raw[: int(limit)]:
            if isinstance(row, (list, tuple)):
                if db_l == "icd10cm" and len(row) >= 2:
                    entries.append({"code": row[0], "name": row[1]})
                elif db_l == "rxterms" and len(row) >= 2:
                    entries.append({"rxterm_id": row[0], "display": str(row[1])[:120]})
                else:
                    entries.append({"display": [str(x)[:60] for x in row[:4]]})
            else:
                entries.append({"display": str(row)})
        result["data"] = {"db": db_l, "term": q, "total": total, "entries": entries}
        result["status"] = "success" if entries else "none"
        first = ""
        if entries:
            e0 = entries[0]
            first = "; e.g. " + str(e0.get("code") or e0.get("display") or e0)
        result["summary"] = f"NLM {db_l} '{q}': {total} match(es){first}"
        result["warnings"].append("Coding assistance only - final code assignment belongs to certified coders.")
    except Exception as e:
        return error_result("clinical_tables_search", e)

    return _result_wrap(result)


register_tool(
    ToolMeta(
        name="clinical_tables_search",
        description="Search NLM Clinical Tables (free): ICD-10-CM diagnosis codes and RxTerms drug names/strengths.",
        domain="healthcare",
        requires_input=["term"],
        produces="evidence",
        func=_clinical_tables_search,
    )
)


# ── RxClass drug classification ────────────────────────────────
def _rxclass_lookup(drug: str = "", rela_source: str = "ATC", **kwargs) -> dict[str, Any]:
    """Drug -> classification classes (ATC / Mechanism-of-Action / Physiologic) via NIH RxClass."""
    result = _result("rxclass_lookup")
    drug_name = re.sub(r"[^A-Za-z0-9\- ]", "", (drug or kwargs.get("question") or "").strip()).strip().lower()
    src = rela_source.strip().upper()
    if not drug_name:
        result["summary"] = "Provide a drug name (e.g. metformin)."
        return result

    try:
        data = get_json(
            "https://rxnav.nlm.nih.gov/REST/rxclass/class/byDrugName.json",
            params={"drugName": drug_name, "relaSource": src},
        )
        info_list = ((data.get("rxclassDrugInfoList") or {}).get("rxclassDrugInfo")) or []
        if isinstance(info_list, dict):
            info_list = [info_list]
        seen, uniq = set(), []
        for entry in info_list:
            concept = entry.get("rxclassMinConceptItem") or {}
            cid_ = concept.get("classId")
            if not cid_ or cid_ in seen:
                continue
            seen.add(cid_)
            uniq.append({
                "class_id": cid_,
                "class_name": concept.get("className"),
                "class_type": concept.get("classType"),
                "drug_name": ((entry.get("minConcept") or {}).get("name")),
            })

        result["data"] = {"drug": drug_name, "rela_source": src, "classes": uniq[:12]}
        result["status"] = "success" if uniq else "none"
        names = ", ".join(c["class_name"] for c in uniq[:4])
        result["summary"] = f"RxClass[{drug_name}] ({src}): {len(uniq)} class(es); {names}"
        result["warnings"].append("Classification lookup - dosing decisions require clinical judgement.")
    except Exception as e:
        return error_result("rxclass_lookup", e)

    return _result_wrap(result)


register_tool(
    ToolMeta(
        name="rxclass_lookup",
        description="NIH RxClass: which ATC / mechanism-of-action / physiologic classes a drug belongs to.",
        domain="healthcare",
        requires_input=["drug"],
        produces="evidence",
        func=_rxclass_lookup,
    )
)


# ── WHO Global Health Observatory indicator ────────────────────
def _who_gho_indicator(indicator_query: str = "", country: str = "", latest_year_only: bool = True, limit: int = 10, **kwargs) -> dict[str, Any]:
    """Query WHO GHO OData API for population-health indicator values."""
    result = _result("who_gho_indicator")
    q = (indicator_query or kwargs.get("question") or "").strip()
    if not q:
        result["summary"] = "Provide an indicator keyword (e.g. 'tuberculosis incidence', 'anaemia')."
        return result

    try:
        # values sit inside OData string literals: a quote must not break out of them
        filt = f"contains(IndicatorName,'{clean_query_value(q)}')"
        inds = get_json(
            "https://ghoapi.azureedge.net/api/Indicator",
            params={"$filter": filt, "$top": "5"},
            timeout=60,
        ).get("value", [])
        if not inds:
            result["status"] = "none"
            result["summary"] = f"WHO GHO has no indicator matching '{q}'."
            return result

        chosen = inds[0]
        code = chosen.get("IndicatorCode")
        rows_params = {"$top": "500"}
        if country:
            rows_params["$filter"] = f"SpatialDim eq '{clean_query_value(country).upper()}'"

        values = []
        for attempt in range(2):
            try:
                values = get_json(
                    f"https://ghoapi.azureedge.net/api/{code}",
                    params=rows_params,
                    timeout=60,
                ).get("value", [])
                break
            except Exception:
                if attempt == 0:
                    import time as _t
                    _t.sleep(4)
                    continue
                raise
        rows_out = []
        for v in values:
            row = {
                "country": v.get("SpatialDim"),
                "year": v.get("TimeDim"),
                "value": v.get("NumericValue"),
                "unit": (v.get("Dim1") or ""),
            }
            if row["value"] is None:
                continue
            rows_out.append(row)
        rows_out.sort(key=lambda r: (-(r["year"] or 0)))
        if latest_year_only and rows_out:
            top_year = max(r["year"] for r in rows_out if r["year"])
            shown = [r for r in rows_out if r["year"] == top_year][: int(limit)]
        else:
            shown = rows_out[: int(limit)]

        result["data"] = {
            "indicator_code": code,
            "indicator_name": chosen.get("IndicatorName"),
            "other_matching_indicators": [i.get("IndicatorName") for i in inds[1:4]],
            "n_values_total": len(rows_out),
            "values": shown,
        }
        result["status"] = "success" if shown else "none"
        sample = f"{shown[0]['country']} {shown[0]['year']}: {shown[0]['value']}" if shown else "-"
        result["summary"] = (
            f"WHO GHO [{chosen.get('IndicatorName')}]: {len(rows_out)} value(s); e.g. {sample}"
        )
    except Exception as e:
        return error_result("who_gho_indicator", e)

    return result


register_tool(
    ToolMeta(
        name="who_gho_indicator",
        description="WHO Global Health Observatory: burden-of-disease / risk-factor indicator values by country and year (OData API).",
        domain="healthcare",
        requires_input=["indicator_query"],
        produces="evidence",
        func=_who_gho_indicator,
    )
)


# ── openFDA medical-device adverse events ──────────────────────
def _device_event_signal(device: str = "", event_term: str = "", **kwargs) -> dict[str, Any]:
    """openFDA device/event report counts for a device (+optional event term)."""
    import requests
    result = _result("device_event_signal")
    dev = re.sub(r'[^A-Za-z0-9 \-]', "", (device or kwargs.get("question") or "").strip())
    if not dev:
        result["summary"] = "Provide a device name/brand (e.g. 'infusion pump')."
        return result

    try:
        search = f'device.brand_name:"{dev}"'
        if event_term:
            search += f' AND event_type:"{clean_query_value(event_term)}"'
        try:
            data = get_json(
                "https://api.fda.gov/device/event.json",
                params={"search": search, "limit": 3},
                timeout=60,
            )
            total = data.get("meta", {}).get("results", {}).get("total", 0)
        except requests.HTTPError as e:
            if getattr(e, "response", None) is not None and e.response.status_code == 404:
                result["status"] = "none"
                result["summary"] = f"No MAUDE reports found for '{dev}'" + (f" with event '{event_term}'." if event_term else ".")
                return _result_wrap(result)
            raise
        recent = []
        res_list = data.get("results", [])
        for ev in res_list[:3]:
            recent.append({
                "report_number": ev.get("report_number"),
                "event_type": next(iter(ev.get("event_type", [])), ""),
                "date": ev.get("date_received", ""),
            })

        result["data"] = {
            "device_query": dev,
            "event_filter": event_term or None,
            "total_reports": total,
            "sample_reports": recent,
        }
        result["status"] = "success" if total else "none"
        result["summary"] = (
            f"openFDA devices '{dev}'" + (f" + '{event_term}'" if event_term else "") +
            f": {total} adverse-event report(s)"
        )
        result["warnings"].append(
            "MAUDE reports are voluntary/unverified - counts are not incidence rates."
        )
    except Exception as e:
        return error_result("device_event_signal", e)

    return _result_wrap(result)


register_tool(
    ToolMeta(
        name="device_event_signal",
        description="openFDA medical-device adverse-event report counts (MAUDE) by device brand, optionally filtered by event type.",
        domain="healthcare",
        requires_input=["device"],
        produces="artifact",
        func=_device_event_signal,
    )
)


# ── Target triage: GO / NO-GO composite ────────────────────────
def _target_go_nogo(gene: str = "", min_genetics: float = 0.3, **kwargs) -> dict[str, Any]:
    """Composite target score from Open Targets (genetics, safety, tractability) -> verdict."""
    import requests

    result = _result("target_go_nogo")
    sym = re.sub(r"[^A-Za-z0-9\-]", "", (gene or kwargs.get("question") or "").strip()).upper()
    if not sym or len(sym) > 12:
        result["summary"] = "Provide a gene symbol for GO/NO-GO target triage."
        return result

    try:
        q = """
        query($s: String!) {
          search(queryString: $s, entityNames: ["target"]) { hits { id name entity } }
        }"""
        r = requests.post(
            "https://api.platform.opentargets.org/api/v4/graphql",
            json={"query": q, "variables": {"s": sym}},
            timeout=25,
            headers={"User-Agent": "LifeScienceBench/1.0"},
        )
        r.raise_for_status()
        hits = ((r.json().get("data") or {}).get("search") or {}).get("hits", [])
        tid = next((h["id"] for h in hits if h.get("entity") == "target"), None)
        if not tid:
            result["status"] = "none"
            result["summary"] = f"Open Targets has no target '{sym}'."
            return result

        q2 = """
        query($id: String!) {
          target(ensemblId: $id) {
            approvedSymbol
            tractability { label modality value }
            associatedDiseases { rows { score datatypeScores { id score } } }
          }
        }"""
        r2 = requests.post(
            "https://api.platform.opentargets.org/api/v4/graphql",
            json={"query": q2, "variables": {"id": tid}},
            timeout=30,
            headers={"User-Agent": "LifeScienceBench/1.0"},
        )
        r2.raise_for_status()
        t = r2.json()["data"]["target"]

        genetics = safety = 0.0
        n_diseases = 0
        for row in (t.get("associatedDiseases") or {}).get("rows", [])[:20]:
            n_diseases += 1
            for ds in row.get("datatypeScores", []):
                if ds["id"] == "genetic_association":
                    genetics = max(genetics, ds["score"])
                if ds["id"] == "safety":
                    safety = max(safety, ds["score"])
        tractable_small = any(
            x.get("modality") in ("SM", "AB") and x.get("value") for x in (t.get("tractability") or [])
        )

        score = 0.45 * genetics + 0.15 * min(safety * 5, 1.0) + 0.2 * (min(n_diseases, 10) / 10) + 0.2 * (1.0 if tractable_small else 0.0)
        verdict = ("GO" if score >= 0.55 and genetics >= min_genetics
                   else "NO-GO" if score < 0.3 or genetics == 0
                   else "REVIEW")
        reasons = []
        reasons.append(f"genetic evidence {genetics:.2f}")
        reasons.append(f"safety flag {safety:.2f}" if safety else "no safety flags")
        reasons.append(f"{n_diseases} linked diseases")
        reasons.append("small-molecule/Ab tractable" if tractable_small else "tractability unclear")

        result["data"] = {
            "symbol": t.get("approvedSymbol"),
            "ensembl_id": tid,
            "composite_score": round(score, 3),
            "verdict": verdict,
            "components": {"genetics": round(genetics, 3), "safety": round(safety, 3),
                           "n_associated_diseases": n_diseases,
                           "tractable_sm_ab": tractable_small},
            "reasons": reasons,
        }
        result["status"] = "success"
        result["summary"] = f"Target triage [{t.get('approvedSymbol')}]: {verdict} (score {score:.2f}; {reasons[0]})"
        result["warnings"].append("Heuristic composite - a real GO/NO-GO needs biology, IP and commercial context.")
    except Exception as e:
        return error_result("target_go_nogo", e)

    return _result_wrap(result, "Research prioritization only.")


def _result_wrap(res, note: str = "Exploratory research use only - verify against the primary source."):
    res.setdefault("warnings", []).append(note)
    return res


register_tool(
    ToolMeta(
        name="target_go_nogo",
        description="GO/NO-GO/REVIEW target triage from Open Targets components: genetic evidence, safety flags, disease breadth, small-molecule/antibody tractability.",
        domain="clinical",
        requires_input=["gene"],
        produces="evidence",
        func=_target_go_nogo,
    )
)


# ── cBioPortal study discovery ─────────────────────────────────
def _cbioportal_studies(keyword: str = "", limit: int = 8, **kwargs) -> dict[str, Any]:
    """Search public cBioPortal cancer genomics studies by keyword."""
    import time as _time
    result = _result("cbioportal_studies")
    kw = (keyword or (kwargs.get("question") or "").strip()).strip()
    if not kw:
        result["summary"] = "Provide a keyword (cancer type, gene, or study name)."
        return result

    try:
        import requests as _rq
        studies = []
        for attempt in range(3):
            resp = _rq.get(
                "https://www.cbioportal.org/api/studies",
                params={"keyword": kw, "pageNumber": "0", "pageSize": str(min(int(limit), 50)),
                        "projection": "SUMMARY"},
                timeout=40,
                headers={"Accept": "application/json", "User-Agent": "LifeScienceBench/1.0"},
            )
            if resp.status_code in (502, 503, 504):
                if attempt == 2:
                    result["status"] = "error"
                    result["summary"] = (
                        f"cBioPortal unavailable (HTTP {resp.status_code}) after retries - "
                        "the public instance rate-limits bursts; retry later."
                    )
                    return _result_wrap(result)
                _time.sleep(6 * (attempt + 1))
                continue
            resp.raise_for_status()
            studies = resp.json()
            break
        if not isinstance(studies, list) or not studies:
            result["status"] = "none"
            result["summary"] = f"No cBioPortal studies matching '{kw}'."
            return result
        out = [{
            "study_id": s.get("studyId"),
            "name": s.get("name"),
            "cancer_type": s.get("cancerType", {}).get("name") if isinstance(s.get("cancerType"), dict) else s.get("cancerType"),
            "samples": s.get("sampleCount"),
            "citation": s.get("citation"),
            "url": f"https://www.cbioportal.org/study/summary?id={s.get('studyId')}",
        } for s in studies[: int(limit)]]
        result["data"] = {"keyword": kw, "n_hits": len(out), "studies": out}
        result["status"] = "success"
        first = out[0]
        result["summary"] = (
            f"cBioPortal '{kw}': top study {first['study_id']} ({first['samples']} samples)"
        )
    except Exception as e:
        return error_result("cbioportal_studies", e)

    return result


register_tool(
    ToolMeta(
        name="cbioportal_studies",
        description="Search public cBioPortal cancer-genomics studies by keyword: study IDs, sample counts, cancer types, citations.",
        domain="clinical",
        requires_input=["keyword"],
        produces="evidence",
        func=_cbioportal_studies,
    )
)


# ── NIH RePORTER grant search ──────────────────────────────────
def _nih_reporter_search(query_text: str = "", fiscal_year: int = 0, limit: int = 5, **kwargs) -> dict[str, Any]:
    """Search funded NIH projects via the RePORTER v2 API."""
    import requests

    result = _result("nih_reporter_search")
    q = (query_text or (kwargs.get("question") or "").strip()).strip()
    if not q:
        result["summary"] = "Provide a search term (e.g. 'CRISPR base editing')."
        return result

    try:
        body = {
            "criteria": {},
            "query": {"query_text": q},
            "offset": 0,
            "limit": min(int(limit), 25),
        }
        if int(fiscal_year) > 0:
            body["criteria"]["fiscalYears"] = [int(fiscal_year)]
        r = requests.post(
            "https://api.reporter.nih.gov/v2/projects/search",
            json=body,
            timeout=40,
            headers={"User-Agent": "LifeScienceBench/1.0"},
        )
        r.raise_for_status()
        payload = r.json()
        results = payload.get("results", [])
        total = payload.get("meta", {}).get("total", len(results))
        grants = []
        for p in results[: int(limit)]:
            org = p.get("organization")
            org_name = org.get("orgName") if isinstance(org, dict) else org
            pis = []
            for pi in p.get("principal_investigators") or []:
                full = pi.get("full_name") if isinstance(pi, dict) else str(pi)
                if full:
                    pis.append(full)
                if len(pis) >= 3:
                    break
            if not pis and p.get("contact_pi_name"):
                pis = [str(p["contact_pi_name"])]
            grants.append({
                "title": p.get("project_title"),
                "org": org_name,
                "pis": pis,
                "fy": p.get("fiscal_year"),
                "amount_usd": p.get("award_amount"),
                "project_num": p.get("project_num"),
            })
        result["data"] = {"query": q, "total_funded_projects": total, "grants": grants}
        result["status"] = "success" if grants else "none"
        if grants:
            g0 = grants[0]
            amt = f"${g0['amount_usd']:,}" if isinstance(g0.get("amount_usd"), int) else "n/a"
            result["summary"] = (
                f"NIH RePORTER: {total} project(s); e.g. FY{g0['fy']} {g0['title']} ({amt})"
            )
        else:
            result["summary"] = f"No NIH projects matched '{q}'."
    except Exception as e:
        return error_result("nih_reporter_search", e)

    return result


register_tool(
    ToolMeta(
        name="nih_reporter_search",
        description="Search funded NIH projects via RePORTER v2: titles, institutions, PIs, fiscal years, award amounts - funding-landscape scans.",
        domain="knowledge",
        requires_input=["question"],
        produces="evidence",
        func=_nih_reporter_search,
    )
)
