"""
LangGraph LifeScienceBench — Clinical & Translational Research Tools.
Public APIs: Open Targets, CPIC, openFDA, DGIdb, GWAS Catalog, ClinicalTrials.gov v2.
RESEARCH ONLY: outputs are evidence lookups, never clinical decisions.
"""

import re
from typing import Any

from .registry import ToolMeta, register_tool
from ._http import get_json, get_text, error_result, clean_query_value


def _result(tool: str) -> dict[str, Any]:
    return {"tool": tool, "status": "abstain", "summary": "", "data": {}, "warnings": []}


def _research_warning(result: dict[str, Any]) -> dict[str, Any]:
    result["warnings"].append(
        "Research information retrieval only. Not for clinical decision making."
    )
    return result


# ── Target ID: Open Targets ────────────────────────────────────
_OT_GRAPHQL = "https://api.platform.opentargets.org/api/v4/graphql"


def _target_id_opentargets(gene: str = "", **kwargs) -> dict[str, Any]:
    """Target prioritization from Open Targets Platform (genetics, drugs, text)."""
    result = _result("target_id_opentargets")
    gene = gene or (kwargs.get("question") or "").strip()
    gene = re.sub(r"[^A-Za-z0-9\- ]", "", gene).strip()
    if not gene or len(gene.split()) > 3:
        result["summary"] = "Provide a gene symbol (e.g. BRAF, PCSK9)."
        return result

    try:
        search_q = """
        query($q: String!) {
          search(queryString: $q, entityNames: ["target"]) {
            hits { id name entity }
          }
        }"""
        import requests
        r = requests.post(
            _OT_GRAPHQL,
            json={"query": search_q, "variables": {"q": gene}},
            timeout=25,
            headers={"User-Agent": "LifeScienceBench/1.0"},
        )
        r.raise_for_status()
        hits = (r.json().get("data", {}).get("search", {}) or {}).get("hits", [])
        target_id = next((h["id"] for h in hits if h.get("entity") == "target"), None)
        if not target_id:
            result["status"] = "none"
            result["summary"] = f"Open Targets has no target matching '{gene}'."
            return result

        assoc_q = """
        query($id: String!) {
          target(ensemblId: $id) {
            id approvedSymbol biotype
            associatedDiseases {
              count rows {
                disease { id name }
                score
                datatypeScores { id score }
              }
            }
          }
        }"""
        r2 = requests.post(
            _OT_GRAPHQL,
            json={"query": assoc_q, "variables": {"id": target_id}},
            timeout=25,
            headers={"User-Agent": "LifeScienceBench/1.0"},
        )
        r2.raise_for_status()
        t = r2.json()["data"]["target"]
        rows = (t.get("associatedDiseases") or {}).get("rows", [])[:8]
        diseases = [
            {
                "disease": row["disease"]["name"],
                "overall_score": round(row["score"], 4),
                "top_datatypes": sorted(
                    (
                        {"datatype": d["id"], "score": round(d["score"], 3)}
                        for d in row.get("datatypeScores", [])
                    ),
                    key=lambda x: -x["score"],
                )[:3],
            }
            for row in rows
        ]
        result["data"] = {
            "ensembl_id": t["id"],
            "symbol": t["approvedSymbol"],
            "biotype": t["biotype"],
            "total_associated_diseases": (t.get("associatedDiseases") or {}).get("count"),
            "top_diseases": diseases,
        }
        result["status"] = "success"
        top3 = ", ".join(d["disease"] for d in diseases[:3])
        result["summary"] = f"Open Targets [{t['approvedSymbol']}]: top associations - {top3}"
    except Exception as e:
        return error_result("target_id_opentargets", e)

    return _research_warning(result)


register_tool(
    ToolMeta(
        name="target_id_opentargets",
        description="Open Targets Platform target lookup by gene symbol: linked diseases with association scores and supporting data types (genetics, drugs, text mining).",
        domain="clinical",
        requires_input=["gene"],
        produces="evidence",
        func=_target_id_opentargets,
    )
)


# ── Pharmacogenomics: CPIC ─────────────────────────────────────
def _pgx_cpic(drug: str = "", gene: str = "", **kwargs) -> dict[str, Any]:
    """CPIC pharmacogenomic guidelines for a drug/gene pair."""
    result = _result("pgx_cpic")
    q = kwargs.get("question") or ""
    drug = drug or ""
    if not drug:
        m = re.search(r"(?:drug|medication)\s+[:=]?\s*([A-Za-z][\w-]+)", q, re.IGNORECASE)
        drug = m.group(1) if m else ("" if gene else q.strip())
    if not drug and not gene:
        result["summary"] = "Provide a drug name and/or pharmacogene (e.g. CYP2D6, warfarin, VKORC1)."
        return result

    try:
        params = {}
        if drug:
            params["drugname"] = f"eq.{drug}"
        if gene:
            params["genesymbol"] = f"eq.{gene.upper()}"
        pairs = get_json("https://api.cpicpgx.org/v1/pair_view", params=params)
        if not pairs:
            result["status"] = "none"
            result["summary"] = f"No CPIC guideline found for drug='{drug}' gene='{gene}'."
            return result
        out = []
        for p in pairs[:10]:
            out.append({
                "drug": p.get("drugname"),
                "gene": p.get("genesymbol"),
                "cpic_level": p.get("cpiclevel"),
                "guideline": p.get("guidelinename"),
                "guideline_url": p.get("guidelineurl"),
                "pmids": p.get("pmids") or [],
            })
        result["data"] = {"pairs": out}
        result["status"] = "success"
        first = out[0]
        result["summary"] = (
            f"CPIC: {len(out)} gene-drug pair(s); e.g. {first['gene']} x {first['drug']} "
            f"(level {first['cpic_level'] or 'n/a'})"
        )
        result["warnings"].append(
            "Guideline summaries require the full CPIC record; always consult clinpgx.org before any use."
        )
    except Exception as e:
        return error_result("pgx_cpic", e)

    return _research_warning(result)


register_tool(
    ToolMeta(
        name="pgx_cpic",
        description="Pharmacogenomics: CPIC gene-drug guidelines lookup (e.g. CYP2D6-codeine, VKORC1-warfarin) with CPIC evidence levels.",
        domain="clinical",
        requires_input=["drug"],
        produces="evidence",
        func=_pgx_cpic,
    )
)


# ── Pharmacovigilance: openFDA FAERS ───────────────────────────
def _faers_signal(drug: str = "", reaction: str = "", **kwargs) -> dict[str, Any]:
    """openFDA adverse-event report counts for a drug-reaction pair."""
    result = _result("faers_signal")
    q = kwargs.get("question") or ""

    def grab(pattern: str) -> str:
        m = re.search(pattern, drug or q, re.IGNORECASE)
        return m.group(1).strip() if m else ""

    drug = drug or grab(r"(?:drug|medication)\s+[:=]?\s*([A-Za-z][\w-]+)") or ""
    reaction = reaction or grab(r"(?:reaction|adverse\s+event|side\s+effect)\s+[:=]?\s*([A-Za-z][\w -]+)")
    if not drug or not reaction:
        result["summary"] = "Provide both drug and reaction (e.g. 'drug: metformin, reaction: lactic acidosis')."
        return result

    try:
        import requests

        # quotes in a name would break out of the openFDA field clause
        drug, reaction = clean_query_value(drug), clean_query_value(reaction)
        if not drug or not reaction:
            result["summary"] = "Provide both drug and reaction (e.g. 'drug: metformin, reaction: lactic acidosis')."
            return result

        def count(search: str) -> dict[str, Any]:
            # openFDA answers a query with zero matches with HTTP 404: a valid empty result
            try:
                return get_json("https://api.fda.gov/drug/event.json", params={"search": search, "limit": 1})
            except requests.HTTPError as e:
                if e.response is not None and e.response.status_code == 404:
                    return {}
                raise

        pair_search = (
            f'patient.drug.medicinalproduct:"{drug}" AND '
            f'patient.reaction.reactionmeddrapt:"{reaction}"'
        )
        pair = count(pair_search).get("meta", {}).get("results", {})
        drug_only = count(f'patient.drug.medicinalproduct:"{drug}"').get("meta", {}).get("results", {})

        n_pair = pair.get("total", 0)
        n_drug = drug_only.get("total", 0)
        if not n_drug:
            result["status"] = "none"
            result["summary"] = f"openFDA FAERS holds no report listing '{drug}'."
            return result
        prop = n_pair / n_drug * 100
        result["data"] = {
            "drug": drug,
            "reaction": reaction,
            "reports_with_reaction": n_pair,
            "total_drug_reports": n_drug,
            "reaction_share_pct": round(prop, 3),
        }
        result["status"] = "success"
        result["summary"] = (
            f"FAERS: {n_pair} of {n_drug} reports for '{drug}' list '{reaction}' ({prop:.2f}%)"
        )
        result["warnings"].extend([
            "Reporting proportions are NOT incidence rates; formal signal detection needs full FAERS + PRR/ROR/MHRA methods.",
            "Spontaneous reports are unverified and subject to reporting bias.",
        ])
    except Exception as e:
        return error_result("faers_signal", e)

    return _research_warning(result)


register_tool(
    ToolMeta(
        name="faers_signal",
        description="openFDA FAERS adverse-event counts: how many reports link a drug to a reaction, as share of all reports for that drug. Not incidence.",
        domain="clinical",
        requires_input=["drug"],
        produces="artifact",
        func=_faers_signal,
    )
)


# ── Drug Repurposing: DGIdb ────────────────────────────────────
_DGIDB_GRAPHQL = "https://dgidb.org/api/graphql"


def _drug_repurposing(gene: str = "", **kwargs) -> dict[str, Any]:
    """Known drug-gene interactions from DGIdb for target/repurposing ideas."""
    import requests

    result = _result("drug_repurposing")
    gene = gene or (kwargs.get("question") or "").strip()
    gene = re.sub(r"[^A-Za-z0-9\-]", "", gene).upper()
    if not gene or len(gene) > 12:
        result["summary"] = "Provide a single gene symbol (e.g. EGFR, MTOR)."
        return result

    try:
        query = """
        query($names: [String!]) {
          genes(names: $names) {
            nodes {
              name
              interactions {
                drug { name approved conceptId }
                interactionScore
                interactionTypes { type }
              }
            }
          }
        }"""
        r = requests.post(
            _DGIDB_GRAPHQL,
            json={"query": query, "variables": {"names": [gene]}},
            timeout=25,
            headers={"User-Agent": "LifeScienceBench/1.0"},
        )
        r.raise_for_status()
        nodes = (r.json().get("data", {}).get("genes", {}) or {}).get("nodes", [])
        interactions = []
        if nodes:
            interactions = sorted(
                nodes[0].get("interactions", []),
                key=lambda i: -(i.get("interactionScore") or 0),
            )[:12]
        drugs = [
            {
                "drug": i.get("drug", {}).get("name"),
                "score": round(i.get("interactionScore") or 0, 3),
                "type": next((t["type"] for t in i.get("interactionTypes", []) if t.get("type")), ""),
            }
            for i in interactions
        ]
        result["data"] = {"gene": gene, "interaction_count": len(drugs), "top_interactions": drugs}
        result["status"] = "success" if drugs else "none"
        top3 = ", ".join(d["drug"] for d in drugs[:3]) if drugs else "none known"
        result["summary"] = f"DGIdb[{gene}]: {len(drugs)} interactions; top: {top3}"
        result["warnings"].append("Interaction scores are aggregate evidence, not efficacy guarantees.")
    except Exception as e:
        return error_result("drug_repurposing", e)

    return _research_warning(result)


register_tool(
    ToolMeta(
        name="drug_repurposing",
        description="Drug-gene interactions from DGIdb ranked by score — repurposing candidates for a gene target.",
        domain="clinical",
        requires_input=["gene"],
        produces="evidence",
        func=_drug_repurposing,
    )
)


# ── Disease -> gene links (Open Targets) ───────────────────────
def _disease_gene_links(disease: str = "", **kwargs) -> dict[str, Any]:
    """Genes associated with a disease via Open Targets (genetics-weighted scores)."""
    import requests

    result = _result("disease_gene_links")
    q = kwargs.get("question") or ""
    disease = disease or q.strip()
    disease = re.sub(r"\b(gwas|associations?|genes?|studies|loci|snps?)\b", "", disease,
                     flags=re.IGNORECASE).strip(" ?.,")
    if not disease or len(disease) > 80:
        result["summary"] = "Provide a disease/trait name (e.g. 'breast carcinoma')."
        return result

    try:
        search_q = """
        query($q: String!) {
          search(queryString: $q, entityNames: ["disease"]) {
            hits { id name entity }
          }
        }"""
        r = requests.post(
            _OT_GRAPHQL,
            json={"query": search_q, "variables": {"q": disease}},
            timeout=25,
            headers={"User-Agent": "LifeScienceBench/1.0"},
        )
        r.raise_for_status()
        hits = (r.json().get("data", {}).get("search", {}) or {}).get("hits", [])
        disease_id = next((h["id"] for h in hits if h.get("entity") == "disease"), None)
        if not disease_id:
            result["status"] = "none"
            result["summary"] = f"Open Targets has no disease matching '{disease}'."
            return result

        assoc_q = """
        query($id: String!) {
          disease(efoId: $id) {
            id name
            associatedTargets {
              count rows {
                target { approvedSymbol }
                score
                datatypeScores { id score }
              }
            }
          }
        }"""
        r2 = requests.post(
            _OT_GRAPHQL,
            json={"query": assoc_q, "variables": {"id": disease_id}},
            timeout=25,
            headers={"User-Agent": "LifeScienceBench/1.0"},
        )
        r2.raise_for_status()
        d = r2.json()["data"]["disease"]
        rows = (d.get("associatedTargets") or {}).get("rows", [])[:10]
        genes = [
            {
                "gene": row["target"]["approvedSymbol"],
                "overall_score": round(row["score"], 4),
                "genetic_evidence": next(
                    (round(ds["score"], 3) for ds in row.get("datatypeScores", []) if ds["id"] == "genetic_association"),
                    None,
                ),
            }
            for row in rows
        ]
        result["data"] = {
            "efo_id": d["id"],
            "disease": d["name"],
            "total_associated_targets": (d.get("associatedTargets") or {}).get("count"),
            "top_genes": genes,
        }
        result["status"] = "success"
        top3 = ", ".join(g["gene"] for g in genes[:3])
        result["summary"] = f"Open Targets [{d['name']}]: top genes - {top3}"
    except Exception as e:
        return error_result("disease_gene_links", e)

    return _research_warning(result)


register_tool(
    ToolMeta(
        name="disease_gene_links",
        description="Gene-disease associations from Open Targets: ranked genes for a disease with overall and genetic-evidence scores.",
        domain="clinical",
        requires_input=["disease"],
        produces="evidence",
        func=_disease_gene_links,
    )
)


# ── Clinical Trials search ─────────────────────────────────────
def _trial_search(condition: str = "", intervention: str = "", max_results: int = 10, **kwargs) -> dict[str, Any]:
    """Search ClinicalTrials.gov API v2 for currently recruiting studies."""
    result = _result("trial_search")
    q = kwargs.get("question") or ""
    condition = condition or ""
    if not condition:
        cond_m = re.search(r"(?:in|for|with)\s+([A-Z][\w -]{3,60})", q)
        condition = cond_m.group(1).strip() if cond_m else q.strip(" ?.")
    if not condition:
        result["summary"] = "Provide a condition/disease to search trials."
        return result

    try:
        params = {
            "query.cond": condition,
            "pageSize": str(min(max_results, 20)),
            "filter.overallStatus": "RECRUITING",
            "fields": "NCTId|BriefTitle|OverallStatus|Condition|InterventionName|EnrollmentCount|StartDate",
        }
        if intervention:
            params["query.intr"] = intervention
        raw = get_text("https://clinicaltrials.gov/api/v2/studies", params=params)
        import json as _json
        data = _json.loads(raw)
        studies = data.get("studies", [])

        def field(s: dict, name: str):
            proto = s.get("protocolSection", {})
            mod = {
                "NCTId": proto.get("identificationModule", {}).get("nctId"),
                "BriefTitle": proto.get("identificationModule", {}).get("briefTitle"),
                "OverallStatus": proto.get("statusModule", {}).get("overallStatus"),
                "Condition": "; ".join(proto.get("conditionsModule", {}).get("conditions", [])),
                "InterventionName": "; ".join(
                    i.get("name", "") for i in proto.get("armsInterventionsModule", {}).get("interventions", [])
                ),
                "EnrollmentCount": proto.get("designModule", {}).get("enrollmentInfo", {}).get("count"),
                "StartDate": proto.get("statusModule", {}).get("startDateStruct", {}).get("date"),
            }.get(name)
            return mod

        trials = []
        for s in studies:
            trials.append({
                "nct_id": field(s, "NCTId"),
                "title": field(s, "BriefTitle"),
                "status": field(s, "OverallStatus"),
                "condition": field(s, "Condition"),
                "interventions": field(s, "InterventionName"),
                "enrollment": field(s, "EnrollmentCount"),
            })
        total = data.get("totalCount") or len(trials)
        result["data"] = {"condition_query": condition, "recruiting_total": total, "trials": trials}
        result["status"] = "success" if trials else "none"
        result["summary"] = (
            f"ClinicalTrials.gov: {total} recruiting studies for '{condition}'"
            + (f"; showing {len(trials)}" if trials else "")
        )
        result["warnings"].append("Eligibility criteria not evaluated — patient matching requires full protocol review.")
    except Exception as e:
        return error_result("trial_search", e)

    return _research_warning(result)


register_tool(
    ToolMeta(
        name="trial_search",
        description="Search ClinicalTrials.gov v2 for RECRUITING studies by condition (optionally intervention): NCT ID, title, status, enrollment.",
        domain="clinical",
        requires_input=["condition"],
        produces="evidence",
        func=_trial_search,
    )
)


# ── Oncology evidence: CIViC ───────────────────────────────────
_CIVIC_GRAPHQL = "https://civicdb.org/api/graphql"


def _oncology_evidence(gene: str = "", variant: str = "", **kwargs) -> dict[str, Any]:
    """Somatic variant clinical evidence from CIViC for a gene (optionally a variant)."""
    import requests

    result = _result("oncology_evidence")
    gene = gene or (kwargs.get("question") or "").strip()
    gene = re.sub(r"[^A-Za-z0-9\-]", "", gene).upper()
    if not gene or len(gene) > 12:
        result["summary"] = "Provide a gene symbol (e.g. EGFR, BRAF) and optionally a variant name."
        return result

    try:
        if variant:
            gene_q = """
            query($symbol: String!, $vname: String!) {
              gene(entrezSymbol: $symbol) {
                name description
                variants(name: $vname, first: 5) { nodes { id name } }
              }
            }"""
            variables = {"symbol": gene, "vname": variant}
        else:
            gene_q = """
            query($symbol: String!) {
              gene(entrezSymbol: $symbol) {
                name description
                variants(first: 12) { nodes { id name } }
              }
            }"""
            variables = {"symbol": gene}
        r = requests.post(
            _CIVIC_GRAPHQL,
            json={"query": gene_q, "variables": variables},
            timeout=30,
            headers={"User-Agent": "LifeScienceBench/1.0"},
        )
        r.raise_for_status()
        payload = r.json()
        if payload.get("errors"):
            result["status"] = "error"
            result["summary"] = f"CIViC GraphQL error: {payload['errors'][0].get('message', '')[:150]}"
            return _research_warning(result)
        gnode = (payload.get("data", {}) or {}).get("gene", {}) or {}
        if not gnode:
            result["status"] = "none"
            result["summary"] = f"CIViC has no gene entry for '{gene}'."
            return result

        ev_q = """
        query($vid: Int!) {
          evidenceItems(variantId: $vid, first: 5, status: ACCEPTED) {
            nodes {
              name
              description
              evidenceLevel
              evidenceDirection
              evidenceType
              significance
              disease { name }
              therapies { name }
            }
          }
        }"""

        def _fmt_items(nodes):
            out = []
            for ev in nodes[:5]:
                if ev.get("status") and ev.get("status").lower() != "accepted":
                    continue
                out.append({
                    "evidence_id": ev.get("name"),
                    "statement": (ev.get("description") or "")[:220],
                    "level": ev.get("evidenceLevel"),
                    "direction": ev.get("evidenceDirection"),
                    "type": ev.get("evidenceType"),
                    "significance": ev.get("significance"),
                    "disease": (ev.get("disease") or {}).get("name"),
                    "therapies": [t.get("name") for t in ev.get("therapies", [])],
                })
            return out

        if variant:
            vlist = ((gnode.get("variants") or {}).get("nodes", []))
            target_v = next(iter(vlist), None)
            if not target_v or not target_v.get("id"):
                result["status"] = "none"
                result["summary"] = f"CIViC has no variant '{variant}' listed for {gene}."
                return _research_warning(result)
            rv = requests.post(
                _CIVIC_GRAPHQL,
                json={"query": ev_q, "variables": {"vid": int(target_v["id"])}},
                timeout=30,
                headers={"User-Agent": "LifeScienceBench/1.0"},
            )
            rv.raise_for_status()
            items = _fmt_items(((rv.json().get("data", {}) or {}).get("evidenceItems", {}) or {}).get("nodes", []))
            variants_out = [{"variant": target_v["name"], "evidence": items}]
            n_evidence = len(items)
        else:
            variants_out = []
            n_evidence = 0
            for v in (gnode.get("variants") or {}).get("nodes", []):
                vid = v.get("id")
                if not vid:
                    continue
                rv = requests.post(
                    _CIVIC_GRAPHQL,
                    json={"query": ev_q, "variables": {"vid": int(vid)}},
                    timeout=30,
                    headers={"User-Agent": "LifeScienceBench/1.0"},
                )
                rv.raise_for_status()
                items = _fmt_items(((rv.json().get("data", {}) or {}).get("evidenceItems", {}) or {}).get("nodes", []))
                n_evidence += len(items)
                variants_out.append({"variant": v.get("name", ""), "evidence": items})
                if len(variants_out) >= 5:
                    break

        result["data"] = {
            "gene": gnode.get("name"),
            "description": (gnode.get("description") or "")[:400],
            "variants": variants_out,
            "accepted_evidence_items": n_evidence,
        }
        result["status"] = "success" if variants_out else "none"
        first_v = variants_out[0] if variants_out else None
        top_therapy = ""
        if first_v and first_v["evidence"]:
            therapies = first_v["evidence"][0].get("therapies") or []
            top_therapy = f" ({', '.join(therapies[:2])})" if therapies else ""
        result["summary"] = (
            f"CIViC[{gene}]: {len(variants_out)} annotated variant(s), {n_evidence} accepted evidence items"
            + (f"; e.g. {first_v['variant']}{top_therapy}" if first_v else "")
        )
        result["warnings"].append(
            "Evidence summaries are truncated; consult full CIViC records and OncoKB/ESMO tiers before clinical use."
        )
    except Exception as e:
        return error_result("oncology_evidence", e)

    return _research_warning(result)


register_tool(
    ToolMeta(
        name="oncology_evidence",
        description="CIViC somatic-variant clinical evidence by gene (optionally filtered to one variant): evidence levels A-D, direction, disease, therapies.",
        domain="clinical",
        requires_input=["gene"],
        produces="evidence",
        func=_oncology_evidence,
    )
)
