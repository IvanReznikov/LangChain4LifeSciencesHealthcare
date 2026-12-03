"""
LangGraph LifeScienceBench - Health-system API tools.

API credits:
- RxNav / RxNorm / Drug-Interaction APIs: National Library of Medicine (free, no key)
- openFDA enforcement (recalls): FDA
- PanelApp: Genomics England (open panel curation)
- OpenPrescribing: Bennett Institute for Applied Data Science, Univ. of Oxford

Research support only.
"""

import re
from typing import Any

from .registry import ToolMeta, register_tool
from ._http import get_json, error_result, clean_query_value


def _result(tool: str) -> dict[str, Any]:
    return {"tool": tool, "status": "abstain", "summary": "", "data": {}, "warnings": []}


def _banner(res: dict[str, Any]) -> dict[str, Any]:
    res.setdefault("warnings", []).append("Drug-data lookup - clinical decisions need qualified review.")
    return res


# ── RxNorm resolve ─────────────────────────────────────────────
def _rxnorm_resolve(name: str = "", **kwargs) -> dict[str, Any]:
    """Resolve a drug name to its RxNorm RxCUI + core properties."""
    result = _result("rxnorm_resolve")
    drug = (name or (kwargs.get("question") or "").strip()).strip().lower()
    drug = re.sub(r"[^a-z0-9\- ]", "", drug)
    if not drug:
        result["summary"] = "Provide a drug name to resolve to an RxCUI."
        return result

    try:
        ids = get_json(
            "https://rxnav.nlm.nih.gov/REST/rxcui.json",
            params={"name": drug},
        ).get("idGroup", {}).get("rxnormId", [])
        if not ids:
            result["status"] = "none"
            result["summary"] = f"RxNorm has no RxCUI for '{drug}'."
            return result
        rxcui = ids[0]
        props = get_json(f"https://rxnav.nlm.nih.gov/REST/rxcui/{rxcui}/properties.json")
        p = props.get("properties", {})
        result["data"] = {
            "query": drug,
            "rxcui": rxcui,
            "name": p.get("name"),
            "synonym": p.get("synonym"),
            "tty": p.get("tty"),
        }
        result["status"] = "success"
        result["summary"] = f"RxNorm '{drug}' -> {rxcui} ({p.get('tty')}) {p.get('name')}"
    except Exception as e:
        return error_result("rxnorm_resolve", e)

    return _banner(result)


register_tool(
    ToolMeta(
        name="rxnorm_resolve",
        description="Resolve a drug name to RxNorm RxCUI + name/TTY properties - the key needed by most other Rx APIs.",
        domain="healthcare",
        requires_input=["name"],
        produces="evidence",
        func=_rxnorm_resolve,
    )
)


# ── Drug-drug interactions (FDA label based) ───────────────────
def _drug_interaction_check(drug_a: str = "", drug_b: str = "", limit_labels: int = 5, **kwargs) -> dict[str, Any]:
    """Cross-reference FDA labeling: does drug B appear in drug A's drug-interactions section?

    Note: NLM retired the public RxNav interaction/list endpoint, so this uses the
    authoritative structured product labeling served by openFDA instead.
    """
    import requests as _rq

    result = _result("drug_interaction_check")
    a = (drug_a or "").strip()
    b = (drug_b or "").strip()
    if not a or not b:
        result["summary"] = "Provide two drugs: drug_a and drug_b."
        return result

    try:
        resp = _rq.get(
            "https://api.fda.gov/drug/label.json",
            params={"search": f'openfda.brand_name:"{clean_query_value(a)}"', "limit": min(int(limit_labels), 20)},
            timeout=45,
        )
        if resp.status_code == 404:
            result["status"] = "none"
            result["summary"] = f"No FDA label found for '{a}'."
            return _banner(result)
        resp.raise_for_status()
        results = resp.json().get("results", [])

        b_l = b.lower()
        mentions = []
        checked = 0
        for lab in results:
            checked += 1
            texts = lab.get("drug_interactions") or []
            joined = " ".join(t if isinstance(t, str) else str(t) for t in texts)
            if b_l in joined.lower():
                idx = joined.lower().find(b_l)
                excerpt = joined[max(0, idx - 160): idx + 260]
                brand = next(iter((lab.get("openfda") or {}).get("brand_name", [])), a)
                mentions.append({
                    "label_brand": brand,
                    "excerpt": re.sub(r"\s+", " ", excerpt).strip(),
                })
            if len(mentions) >= 3:
                break

        result["data"] = {
            "pair": [a.lower(), b.lower()],
            "labels_checked": checked,
            "labels_mentioning_b": len(mentions),
            "mentions": mentions,
        }
        result["status"] = "success" if mentions else "none"
        if mentions:
            m0 = mentions[0]["excerpt"]
            result["summary"] = (
                f"{b} is referenced in {len(mentions)}/{checked} '{a}' label(s) "
                f"drug-interactions sections. Excerpt: {m0[:120]}"
            )
        else:
            result["summary"] = (
                f"'{b}' not mentioned in the {checked} checked '{a}' label "
                f"drug-interactions section(s) - absence of mention != absence of interaction."
            )
        result["warnings"].extend([
            "Label-text cross-reference only - not a curated interaction database.",
            "Check both directions and dedicated resources before clinical use.",
        ])
    except Exception as e:
        return error_result("drug_interaction_check", e)

    return _banner(result)


register_tool(
    ToolMeta(
        name="drug_interaction_check",
        description="Label-based drug-drug interaction cross-check via openFDA: does drug B appear in drug A's FDA-label drug_interactions section?",
        domain="healthcare",
        requires_input=["drug_a", "drug_b"],
        produces="evidence",
        func=_drug_interaction_check,
    )
)


# ── openFDA enforcement / recalls ──────────────────────────────
def _openfda_recalls(product_term: str = "", status: str = "", limit: int = 8, **kwargs) -> dict[str, Any]:
    """FDA enforcement/recall reports matching a product term."""
    result = _result("openfda_recalls")
    term = (product_term or kwargs.get("question") or "").strip().strip('"')
    if not term:
        result["summary"] = "Provide a product search term (e.g. 'metformin')."
        return result

    try:
        import requests as _rq
        # both values sit inside openFDA field clauses: a quote must not break out of them
        term = clean_query_value(term)
        search_parts = ['product_description:"%s"' % term]
        if status:
            search_parts.append('status:"%s"' % clean_query_value(status))
        resp = _rq.get(
            "https://api.fda.gov/drug/enforcement.json",
            params={"search": " AND ".join(search_parts), "limit": min(int(limit), 100)},
            timeout=40,
        )
        if resp.status_code == 404:
            result["status"] = "none"
            result["summary"] = "No FDA recall records matching '%s'." % term
            return result
        resp.raise_for_status()
        payload = resp.json()
        total = payload.get("meta", {}).get("results", {}).get("total", len(payload.get("results", [])))
        recalls = [{
            "product": (r.get("product_description") or "")[:140],
            "reason": (r.get("reason_for_recall") or "")[:160],
            "class": r.get("classification"),
            "status": r.get("status"),
            "date": r.get("report_date"),
            "firm": r.get("recalling_firm"),
        } for r in payload.get("results", [])][: int(limit)]
        result["data"] = {"term": term, "total_reports": total, "recalls": recalls}
        result["status"] = "success"
        first = "; latest %s class %s" % (recalls[0]["date"], recalls[0]["class"]) if recalls else ""
        result["summary"] = "FDA recalls '%s': %d record(s)%s" % (term, total, first)
    except Exception as e:
        return error_result("openfda_recalls", e)

    return _banner(result)


register_tool(
    ToolMeta(
        name="openfda_recalls",
        description="FDA enforcement-report (recall) search by product term: reason, classification I-III, status, dates, recalling firm.",
        domain="healthcare",
        requires_input=["product_term"],
        produces="evidence",
        func=_openfda_recalls,
    )
)


# ── Genomics England PanelApp ──────────────────────────────────
def _panelapp_panels(panel_name: str = "", include_genes: bool = True, **kwargs) -> dict[str, Any]:
    """Search Genomics England PanelApp panels and list their Green/Amber genes."""
    result = _result("panelapp_panels")
    pname = (panel_name or (kwargs.get("question") or "").strip()).strip()
    if not pname:
        result["summary"] = "Provide a panel keyword (e.g. 'cardiac', 'RASopathy', 'breast')."
        return result

    try:
        data = get_json(
            "https://panelapp.genomicsengland.co.uk/api/v1/panels/",
            params={"name": pname},
        )
        results = data.get("results", [])
        if not results:
            result["status"] = "none"
            result["summary"] = f"No PanelApp panels matching '{pname}'."
            return result

        panel = results[0]
        pid = panel.get("id")
        genes = []
        if include_genes and pid:
            gdata = get_json(f"https://panelapp.genomicsengland.co.uk/api/v1/panels/{pid}/genes/")
            for g in gdata.get("results", [])[:30]:
                conf = str(g.get("confidence_level", ""))
                genes.append({
                    "symbol": ((g.get("gene_data") or {}).get("gene_symbol")),
                    "confidence": ("Green" if conf == "3" else "Amber" if conf == "2" else "Red/other"),
                })

        result["data"] = {
            "panel_id": pid,
            "panel_name": panel.get("name"),
            "version": panel.get("version"),
            "genes_returned": genes,
        }
        result["status"] = "success"
        greens = [g["symbol"] for g in genes if g["confidence"] == "Green"]
        result["summary"] = (
            f"PanelApp [{panel.get('name')}]: {len(genes)} gene(s) fetched, "
            f"{len(greens)} Green ({', '.join(greens[:4])})"
        )
        result["warnings"].append("Panel content evolves; always cite the panel version shown.")
    except Exception as e:
        return error_result("panelapp_panels", e)

    return _banner(result)


register_tool(
    ToolMeta(
        name="panelapp_panels",
        description="Genomics England PanelApp: find curated disease gene panels by keyword with Green/Amber confidence per gene.",
        domain="clinical",
        requires_input=["panel_name"],
        produces="evidence",
        func=_panelapp_panels,
    )
)


# ── NHS OpenPrescribing trends ─────────────────────────────────
def _openprescribing_trends(bnf_code: str = "", org: str = "", limit: int = 12, **kwargs) -> dict[str, Any]:
    """Monthly prescribing items/cost trend for an NHS BNF code via OpenPrescribing."""
    result = _result("openprescribing_trends")
    code = (bnf_code or (kwargs.get("question") or "").strip()).strip()
    if not re.match(r"^[0-9A-Z]{6,15}$", code):
        result["summary"] = (
            "Provide a BNF code (e.g. 0202010B0 for metformin tablets). "
            "Search codes at https://openprescribing.net/bnf/"
        )
        return result

    try:
        params = {"format": "json", "code": code}
        if org:
            params["org"] = org
        data = get_json(
            "https://openprescribing.net/api/1.0/spending_by_code/",
            params=params,
            timeout=45,
        )
        if isinstance(data, dict) and data.get("detail"):
            result["status"] = "none"
            result["summary"] = f"OpenPrescribing rejected the query: {data['detail']}"
            return _banner(result)
        rows = sorted(data, key=lambda r: r.get("date", ""))[-int(limit):]
        total_items = sum(int(float(r.get("items") or 0)) for r in data)
        total_cost = round(sum(float(r.get("actual_cost") or 0) for r in data), 2)
        trend = [{
            "month": r.get("date"),
            "items": r.get("items"),
            "cost_gbp": r.get("actual_cost"),
            "quantity": r.get("quantity"),
        } for r in rows]

        result["data"] = {
            "bnf_code": code,
            "org_filter": org or None,
            "months_returned": len(trend),
            "total_items_all_months": total_items,
            "total_cost_gbp_all_months": total_cost,
            "trend_tail": trend,
        }
        result["status"] = "success" if data else "none"
        last = trend[-1] if trend else {}
        result["summary"] = (
            f"OpenPrescribing {code}: {total_items:,} items / GBP {total_cost:,.0f} "
            f"across {len(data)} months; latest {last.get('month')}"
        )
        result["warnings"].append("England-only NHS primary-care data; BNF codes map to chemical/subsection level.")
    except Exception as e:
        return error_result("openprescribing_trends", e)

    return _banner(result)


register_tool(
    ToolMeta(
        name="openprescribing_trends",
        description="NHS OpenPrescribing: monthly items/cost trends for a BNF code (pharmacoepidemiology, policy research; England only).",
        domain="healthcare",
        requires_input=["bnf_code"],
        produces="artifact",
        func=_openprescribing_trends,
    )
)
