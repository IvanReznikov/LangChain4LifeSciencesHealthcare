"""
LangGraph LifeScienceBench — Discovery & Lookup Tools.
huggingscience.co index browsing plus high-frequency researcher APIs:
Ensembl xrefs, MyGene.info, OLS ontologies, STRING, JASPAR, Reactome,
ClinVar, gnomAD, Monarch Initiative.
"""

import json
import re
from typing import Any

from .registry import ToolMeta, register_tool
from ._http import get_json, get_text, error_result, quote_path


def _result(tool: str) -> dict[str, Any]:
    return {"tool": tool, "status": "abstain", "summary": "", "data": {}, "warnings": []}


# ── huggingscience.co topic index ──────────────────────────────
_HS_TOPICS = [
    "biology", "biotechnology", "chemistry", "genomics", "medicine",
    "benchmark", "materials-science", "climate", "ecology", "conservation",
    "earth-science", "energy", "engineering", "physics", "astronomy",
    "mathematics", "scientific-reasoning",
]


def _hs_browse(topic: str = "", query: str = "", limit: int = 10, **kwargs) -> dict[str, Any]:
    """Browse the huggingscience.co curated AI-for-science index (datasets per topic)."""
    result = _result("hs_browse")
    q = kwargs.get("question") or ""
    topic = (topic or "").strip().lower()
    if not topic and not query:
        result["data"] = {
            "about": "Curated catalog of scientific datasets/models at huggingscience.co",
            "topics": _HS_TOPICS,
        }
        result["status"] = "success"
        result["summary"] = f"huggingscience.co topics: {', '.join(_HS_TOPICS[:8])}..."
        return result
    if not topic:
        keyword_map = {
            "biology": ["single-cell", "cell", "antibody", "protein", "drug", "imaging", "microbiome", "perturbation"],
            "genomics": ["genome", "dna", "gene", "sequencing", "splice"],
            "medicine": ["clinical", "patient", "disease", "health", "medical", "pathology"],
            "biotechnology": ["assay", "biotech", "synthetic", "developability"],
            "chemistry": ["molecule", "reaction", "compound", "retrosynthesis", "smiles"],
        }
        scores = {}
        ql = (query + " " + q).lower()
        for t, kws in keyword_map.items():
            scores[t] = sum(1 for kw in kws if kw in ql)
            if t in ql:
                scores[t] += 2
        match = max(scores, key=lambda k: scores[k]) if any(scores.values()) else None
        if not match:
            result["summary"] = (
                f"Could not map '{query}' to a topic. Available: {', '.join(_HS_TOPICS)}"
            )
            return result
        topic = match

    try:
        md = get_text(f"https://huggingscience.co/topics/{quote_path(topic)}.md", timeout=30)
    except Exception as e:
        return error_result("hs_browse", e)

    entries = []
    blocks = re.split(r"^### ", md, flags=re.M)[1:]
    for b in blocks:
        lines = b.strip().splitlines()
        if not lines:
            continue
        rid = lines[0].strip()
        entry = {
            "id": rid,
            "type": "",
            "tags": [],
            "hf_url": "",
            "description": "",
        }
        desc_lines = []
        for line in lines[1:]:
            line = line.strip()
            m_type = re.match(r"\*\*Type\*\*:\s*(.+)", line)
            m_tags = re.match(r"\*\*Tags\*\*:\s*(.+)", line)
            m_hf = re.match(r"\*\*HuggingFace\*\*:\s*(\S+)", line)
            if m_type:
                entry["type"] = m_type.group(1).strip()
            elif m_tags:
                entry["tags"] = [t.strip() for t in m_tags.group(1).split(",")]
            elif m_hf:
                entry["hf_url"] = m_hf.group(1).strip()
            elif line and not line.startswith(("-", "#", ">")):
                desc_lines.append(line)
        entry["description"] = " ".join(desc_lines)[:280]
        entries.append(entry)

    if query:
        ql = query.lower()
        terms = [t for t in re.split(r"[,\s]+", ql) if len(t) > 2]
        scored = []
        for e in entries:
            hay = " ".join([e["id"], e["type"], " ".join(e["tags"]), e["description"]]).lower()
            score = sum(hay.count(t) for t in terms)
            if score:
                scored.append((score, e))
        scored.sort(key=lambda x: -x[0])
        filtered = [e for _, e in scored]
        n_total = len(entries)
    else:
        filtered = entries
        n_total = len(entries)

    n_show = min(max(int(limit), 1), 25)
    result["data"] = {
        "topic": topic,
        "total_entries": n_total,
        "matched": len(filtered),
        "entries": filtered[:n_show],
    }
    result["status"] = "success" if filtered else "none"
    first = f"; top: {filtered[0]['id']}" if filtered else ""
    result["summary"] = (
        f"huggingscience[{topic}]: {n_total} resources"
        + (f", {len(filtered)} match '{query}'" if query else "")
        + first
    )
    return result


register_tool(
    ToolMeta(
        name="hs_browse",
        description="Browse huggingscience.co curated AI-for-science index: list life-science datasets by topic (biology, genomics, medicine...) with keyword filter.",
        domain="infra",
        requires_input=["topic"],
        produces="evidence",
        func=_hs_browse,
    )
)


# ── Ensembl symbol -> ID ───────────────────────────────────────
def _ensembl_xref(symbol: str = "", species: str = "human", **kwargs) -> dict[str, Any]:
    """Resolve a gene symbol to Ensembl IDs and cross-references."""
    result = _result("ensembl_xref")
    sym = (symbol or (kwargs.get("question") or "").strip()).strip()
    sym = re.sub(r"[^A-Za-z0-9\-]", "", sym)
    if not sym or len(sym) > 15:
        result["summary"] = "Provide a gene symbol (e.g. TP53, BRCA1)."
        return result

    try:
        xrefs = []
        import time as _time
        for attempt in range(2):
            try:
                xrefs = get_json(
                    f"https://rest.ensembl.org/xrefs/symbol/{quote_path(species)}/{sym}",
                    params={"content-type": "application/json"},
                    timeout=(10, 90),
                )
                break
            except Exception:
                if attempt == 0:
                    _time.sleep(3)
                    continue
                raise
        if not isinstance(xrefs, list) or not xrefs:
            result["status"] = "none"
            result["summary"] = f"No Ensembl xref for symbol '{sym}' ({species})."
            return result

        genes = [x for x in xrefs if x.get("type") == "gene"]
        primary = next(iter(genes), None)
        out = {
            "query_symbol": sym,
            "species": species,
            "ensembl_gene_id": (primary or {}).get("id"),
            "description": (primary or {}).get("description"),
            "all_xrefs": [
                {"db": x.get("dbname"), "id": x.get("primary_id"), "display": x.get("display_id")}
                for x in xrefs[:20]
            ],
        }
        result["data"] = out
        result["status"] = "success"
        result["summary"] = f"{sym} -> Ensembl {(primary or {}).get('id')} | {len(xrefs)} cross-refs"
    except Exception as e:
        return error_result("ensembl_xref", e)

    return result


register_tool(
    ToolMeta(
        name="ensembl_xref",
        description="Resolve a gene symbol to its Ensembl gene ID plus cross-references (HGNC, RefSeq, UniProt...). First step for most genomic API calls.",
        domain="genomics",
        requires_input=["symbol"],
        produces="artifact",
        func=_ensembl_xref,
    )
)


# ── MyGene.info batch annotation ───────────────────────────────
def _mygene_lookup(genes: str = "", species: str = "human", **kwargs) -> dict[str, Any]:
    """Batch gene metadata via MyGene.info (Entrez ID, summary, location, aliases)."""
    import requests

    result = _result("mygene_lookup")
    text = genes or kwargs.get("question") or ""
    gene_list = [g.strip() for g in re.split(r"[,\s;\n]+", text.strip()) if g.strip()]
    gene_list = [g for g in dict.fromkeys(gene_list) if len(g) <= 20][:25]
    if not gene_list:
        result["summary"] = "Provide gene symbols (comma-separated, up to 25)."
        return result

    try:
        scopes = "symbol,alias,entrezgene,uniprot"
        r = requests.post(
            "https://mygene.info/v3/query",
            data={
                "q": "\n".join(gene_list),
                "scopes": scopes,
                "fields": "name,symbol,summary,genomic_pos,entrezgene,type_of_gene,alias",
                "species": "human" if species == "human" else species,
                "dotfield": "false",
            },
            timeout=30,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        r.raise_for_status()
        payload = r.json()
        hits = payload.get("hits") if isinstance(payload, dict) else payload
        hits = hits or []

        resolved = []
        for h in hits:
            src = h.get("query")
            gp = h.get("genomic_pos") or {}
            if isinstance(gp, list):
                gp = next((g for g in gp if g.get("assembly") == "GRCh38"), gp[0] if gp else {})
            resolved.append({
                "query": src,
                "matched_symbol": h.get("symbol"),
                "entrez_id": h.get("entrezgene"),
                "name": h.get("name"),
                "gene_type": h.get("type_of_gene"),
                "location": f"chr{gp.get('chr')}:{gp.get('start')}-{gp.get('end')}" if gp.get("chr") else "",
                "summary_first_sentence": ((h.get("summary") or "").split(". ")[0] + ".") if h.get("summary") else "",
            })
        found_symbols = {r_["matched_symbol"] for r_ in resolved if r_["matched_symbol"]}
        missing = [g for g in gene_list if g.upper() not in {s.upper() for s in found_symbols}]

        result["data"] = {"requested": gene_list, "resolved": resolved, "not_found": missing}
        result["status"] = "success"
        result["summary"] = f"MyGene: {len(resolved)}/{len(gene_list)} symbols resolved" + (f"; missing: {', '.join(missing[:5])}" if missing else "")
    except Exception as e:
        return error_result("mygene_lookup", e)

    return result


register_tool(
    ToolMeta(
        name="mygene_lookup",
        description="Batch gene annotation via MyGene.info: Entrez ID, official name, location, type, one-sentence summary for up to 25 symbols.",
        domain="genomics",
        requires_input=["genes"],
        produces="artifact",
        func=_mygene_lookup,
    )
)


# ── EBI OLS ontology search ────────────────────────────────────
_OLS_ONTOLOGIES = ["hp", "mondo", "efo", "chebi", "go", "ordo", "hancestro", "doid"]


def _ols_term_search(term: str = "", ontology: str = "", limit: int = 8, **kwargs) -> dict[str, Any]:
    """Search biomedical ontologies (HPO/MONDO/EFO/CHEBI/GO/DOID) via EBI OLS4."""
    result = _result("ols_term_search")
    q = term or (kwargs.get("question") or "").strip(" ?.")
    if not q:
        result["summary"] = f"Provide a search term and optionally ontology ({', '.join(_OLS_ONTOLOGIES)})."
        return result

    try:
        params = {"q": q, "queryFields": "label,synonym", "size": str(min(int(limit), 20))}
        ont = (ontology or "").strip().lower()
        if ont:
            params["ontology"] = ont
        data = get_json("https://www.ebi.ac.uk/ols4/api/search", params=params)
        docs = data.get("response", {}).get("docs", [])
        terms_out = []
        for d in docs[: int(limit)]:
            label = d.get("label", "")
            syns = [s for s in (d.get("synonym") or []) if isinstance(s, str)][:3]
            terms_out.append({
                "iri": d.get("iri"),
                "label": label,
                "short_form": d.get("short_form"),
                "ontology": d.get("ontology_prefix") or d.get("ontologyId"),
                "definition": next(iter(d.get("definition", "") or []), "") if isinstance(d.get("definition"), list) else (d.get("definition") or ""),
                "synonyms": syns,
                "is_obsolete": bool(d.get("is_obsolete")),
            })
        result["data"] = {"term_query": q, "ontology_filter": ont or None, "terms": terms_out}
        result["status"] = "success" if terms_out else "none"
        top = f"{terms_out[0]['label']} [{terms_out[0]['ontology']}] {terms_out[0]['short_form']}" if terms_out else "-"
        result["summary"] = f"OLS '{q}': {len(terms_out)} term(s); top: {top}"
    except Exception as e:
        return error_result("ols_term_search", e)

    return result


register_tool(
    ToolMeta(
        name="ols_term_search",
        description="Search biomedical ontologies via EBI OLS4: HPO phenotypes, MONDO/EFO diseases, CHEBI chemicals, GO terms - IRIs, definitions, synonyms.",
        domain="clinical",
        requires_input=["term"],
        produces="evidence",
        func=_ols_term_search,
    )
)


# ── STRING protein interaction partners ────────────────────────
def _string_interactions(protein: str = "", species: int = 9606, limit: int = 10, **kwargs) -> dict[str, Any]:
    """Interaction partners for a protein via the STRING API."""
    result = _result("string_interactions")
    prot = (protein or (kwargs.get("question") or "").strip()).strip()
    prot = re.sub(r"[^A-Za-z0-9\-]", "", prot)
    if not prot:
        result["summary"] = "Provide a gene/protein symbol (e.g. TP53)."
        return result

    try:
        base = "https://version-12-0.string-db.org/api/tsv"
        ids_text = get_text(
            f"{base}/get_string_ids",
            params={"identifiers": prot, "species": str(species), "limit": "3", "caller_identity": "LifeScienceBench"},
        )
        id_rows = [dict(zip(ids_text.splitlines()[0].split("\t"), l.split("\t"))) for l in ids_text.strip().splitlines()[1:]]
        if not id_rows:
            result["status"] = "none"
            result["summary"] = f"STRING has no identifier matching '{prot}' (species {species})."
            return result
        string_id = id_rows[0].get("stringId")

        net_text = get_text(
            f"{base}/network",
            params={"identifiers": string_id, "species": str(species), "limit": str(min(int(limit), 25)), "caller_identity": "LifeScienceBench"},
        )
        lines = net_text.strip().splitlines()
        header = lines[0].split("\t")
        net = [dict(zip(header, l.split("\t"))) for l in lines[1:]]

        partners = []
        seen = set()
        for r in net:
            a, b = r.get("preferredName_A"), r.get("preferredName_B")
            score_raw = r.get("score", "0")
            try:
                score = float(score_raw)
            except ValueError:
                score = 0.0
            other = b if a and b and a.upper() == prot.upper() else a
            if not other or other.upper() == prot.upper() or other in seen:
                continue
            seen.add(other)
            partners.append({"partner": other, "score": round(score, 3)})
        partners.sort(key=lambda x: -x["score"])

        result["data"] = {"protein": prot, "string_id": string_id, "partners": partners}
        result["status"] = "success"
        top3 = ", ".join(p["partner"] for p in partners[:3])
        result["summary"] = f"STRING[{prot}]: top partners - {top3}"
        result["warnings"].append("Scores are combined confidence, not causal directionality.")
    except Exception as e:
        return error_result("string_interactions", e)

    return result


register_tool(
    ToolMeta(
        name="string_interactions",
        description="STRING physical/functional interaction partners for a protein symbol with confidence scores (human default).",
        domain="biology",
        requires_input=["protein"],
        produces="evidence",
        func=_string_interactions,
    )
)


# ── JASPAR TF motif lookup ─────────────────────────────────────
def _jaspar_motif(tf_name: str = "", taxon: str = "", **kwargs) -> dict[str, Any]:
    """Find transcription factor PWM profiles in JASPAR."""
    result = _result("jaspar_motif")
    tf = (tf_name or (kwargs.get("question") or "").strip()).strip()
    if not tf:
        result["summary"] = "Provide a TF name (e.g. TP53, FOXA1) to fetch JASPAR motifs."
        return result

    try:
        params = {"name": tf}
        if taxon.lower() in ("vertebrates", "vertebrate"):
            params["tax_group"] = "vertebrates"
        elif taxon.lower() in ("plants", "plant"):
            params["tax_group"] = "plants"
        profiles = get_json("https://jaspar.elixir.no/api/v1/matrix/", params=params)
        results = profiles.get("results", [])
        out = []
        for m in results[:8]:
            out.append({
                "matrix_id": m.get("matrix_id"),
                "name": m.get("name"),
                "tfbs_flexibility": m.get("flexibility"),
                "tax_group": next(iter(m.get("tax_group", [])), ""),
                "url": m.get("url"),
            })
        result["data"] = {"tf_query": tf, "profiles_found": len(results), "profiles": out}
        result["status"] = "success" if out else "none"
        top = f"; top: {out[0]['matrix_id']} ({out[0]['name']})" if out else ""
        result["summary"] = f"JASPAR '{tf}': {len(results)} profile(s){top}"
    except Exception as e:
        return error_result("jaspar_motif", e)

    return result


register_tool(
    ToolMeta(
        name="jaspar_motif",
        description="JASPAR transcription-factor binding motif profiles by TF name: matrix IDs, taxonomy group, PFM URLs.",
        domain="genomics",
        requires_input=["tf_name"],
        produces="artifact",
        func=_jaspar_motif,
    )
)


# ── Reactome pathway over-representation ───────────────────────
def _reactome_pathways(genes: str = "", include_disease: bool = True, **kwargs) -> dict[str, Any]:
    """Over-represented Reactome pathways for a gene list (official AnalysisService)."""
    import requests

    result = _result("reactome_pathways")
    text = genes or kwargs.get("question") or ""
    gene_list = [g.strip() for g in re.split(r"[,\s;\n]+", text.strip()) if g.strip()]
    gene_list = [g for g in dict.fromkeys(gene_list) if len(g) <= 15][:200]
    if len(gene_list) < 2:
        result["summary"] = "Provide at least 2 gene symbols for Reactome pathway analysis."
        return result

    try:
        r = requests.post(
            "https://reactome.org/AnalysisService/identifiers/projection?includeDisease=" + str(include_disease).lower(),
            headers={"Content-Type": "text/plain"},
            data="\n".join(gene_list),
            timeout=90,
        )
        r.raise_for_status()
        data = r.json()
        pathways = []
        for pw in (data.get("pathways") or [])[:10]:
            pathways.append({
                "stId": pw.get("stId"),
                "name": pw.get("name"),
                "entities_found": pw.get("found"),
                "entities_total": pw.get("total"),
                "ratio": round(pw.get("ratio", 0), 5),
                "pvalue": pw.get("entities", {}).get("pValue"),
                "fdr": pw.get("entities", {}).get("fdr"),
            })
        result["data"] = {
            "n_input_genes": len(gene_list),
            "n_identified": data.get("identifiers", {}).get("found"),
            "pathways_top10": pathways,
            "token_for_diagram": data.get("token"),
        }
        result["status"] = "success" if pathways else "none"
        top = f"; top: {pathways[0]['name']}" if pathways else ""
        mapped = data.get("identifiers", {}).get("found") or (
            max((pw.get("entities_found") or 0) for pw in pathways), 
        )[0] if pathways else 0
        result["summary"] = (
            f"Reactome: {mapped}/{len(gene_list)} genes mapped{top}"
        )
    except Exception as e:
        return error_result("reactome_pathways", e)

    return result


register_tool(
    ToolMeta(
        name="reactome_pathways",
        description="Reactome pathway over-representation for a gene list via AnalysisService (FDR-ranked, disease pathways included, diagram token returned).",
        domain="transcriptomics",
        requires_input=["genes"],
        produces="artifact",
        func=_reactome_pathways,
    )
)


# ── ClinVar variant lookup ─────────────────────────────────────
def _clinvar_variant(query: str = "", **kwargs) -> dict[str, Any]:
    """ClinVar clinical assertions for a variant (HGVS, rsID or gene+name)."""
    result = _result("clinvar_variant")
    term = (query or (kwargs.get("question") or "").strip()).strip()
    if not term:
        result["summary"] = (
            "Provide a variant as rsID (rs113488022), HGVS (NM_000546.6:c.743G>A), "
            "or gene symbol + change."
        )
        return result

    def _search(t: str):
        return get_json(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            params={"db": "clinvar", "term": t, "retmode": "json", "retmax": "5"},
        )

    try:
        es = _search(term)
        ids = es.get("esearchresult", {}).get("idlist", [])
        total = int(es.get("esearchresult", {}).get("count", 0))
        if not ids and ":" in term and "[" not in term:
            gene_part, change_part = term.split(":", 1)
            fallback = f"{gene_part}[cvgenename] AND {change_part}[hgvs]"
            es2 = _search(fallback)
            ids = es2.get("esearchresult", {}).get("idlist", [])
            total = int(es2.get("esearchresult", {}).get("count", 0))
        if not ids and re.fullmatch(r"[A-Za-z][A-Za-z0-9]+", term):
            es3 = _search(f"{term}[cvgenename] AND pathogenic")
            ids = es3.get("esearchresult", {}).get("idlist", [])
            total = int(es3.get("esearchresult", {}).get("count", 0))
        if not ids:
            result["status"] = "none"
            result["summary"] = f"ClinVar returned no records for '{term}'."
            return result

        summary = get_json(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
            {"db": "clinvar", "id": ",".join(ids[:5]), "retmode": "json"},
        ).get("result", {})

        variants = []
        for vid in ids[:5]:
            doc = summary.get(vid, {}) if isinstance(summary, dict) else {}
            cs_doc = doc.get("clinical_significance") or {}
            cs_desc = cs_doc.get("description")
            if isinstance(cs_desc, list):
                cs_desc = ", ".join(str(x) for x in cs_desc)
            genes_doc = doc.get("genes", {})
            gene_symbols = (
                [g.get("gene_symbol") for g in genes_doc.get("gene", []) if isinstance(g, dict)]
                if isinstance(genes_doc, dict)
                else []
            )
            pheno_doc = doc.get("phenotype_set", {}) or {}
            phenotypes = []
            if isinstance(pheno_doc, dict):
                for p in pheno_doc.get("phenotype", [])[:4]:
                    phenotypes.append(p.get("trait_name") if isinstance(p, dict) else str(p))
            rcv_list = (doc.get("rcv_list", {}) or {}).get("rcv", [])
            variants.append({
                "clinvar_id": vid,
                "title": (doc.get("title") or "")[:160],
                "rcv_accessions": [r.get("rcv") for r in rcv_list[:4] if isinstance(r, dict)],
                "clinical_significance": cs_desc or "",
                "genes": gene_symbols,
                "phenotypes": phenotypes,
            })
        result["data"] = {"query_used": term, "total_hits": total, "variants": variants}
        result["status"] = "success"
        first = variants[0]
        result["summary"] = (
            f"ClinVar[{first['title'][:60]}]: {first['clinical_significance']} | "
            f"phenotypes: {', '.join(p for p in first['phenotypes'][:2])}"
        )
        result["warnings"].append(
            "Clinical significance reflects submitter assertions; review star ratings and last-evaluated dates."
        )
    except Exception as e:
        return error_result("clinvar_variant", e)

    return result


register_tool(
    ToolMeta(
        name="clinvar_variant",
        description="ClinVar clinical significance, RCV accessions, genes and phenotypes for a variant by rsID, HGVS or gene+change.",
        domain="clinical",
        requires_input=["query"],
        produces="evidence",
        func=_clinvar_variant,
    )
)


# ── gnomAD allele frequency ────────────────────────────────────
def _gnomad_frequency(variant_id: str = "", **kwargs) -> dict[str, Any]:
    """Population allele frequencies for a GRCh38 variant via the gnomAD GraphQL API."""
    import requests

    result = _result("gnomad_frequency")
    vid = (variant_id or kwargs.get("question") or "").strip().lower().replace(",", "-").replace(" ", "")
    m = re.search(r"\b(chrom)?(\d{1,2}|x|y)-(\d+)-([acgt]+)-([acgt]+)\b", vid)
    if not m:
        result["summary"] = (
            "Provide a GRCh38 variant like '17-7676594-T-C' (chrom-pos-ref-alt). "
            "Convert chr23 to x/y; gnomAD v4 is GRCh38."
        )
        return result
    chrom, pos, ref, alt = m.group(2), int(m.group(3)), m.group(4).upper(), m.group(5).upper()
    canonical_vid = f"{chrom}-{pos}-{ref}-{alt}"

    try:
        query = """
        query($vid: String!) {
          variant(dataset: gnomad_r4, variantId: $vid) {
            variantId
            reference_genome
            genome { ac af an homozygote_count }
            exome { ac af an }
            flags
          }
        }"""
        r = requests.post(
            "https://gnomad.broadinstitute.org/api",
            json={"query": query, "variables": {"vid": canonical_vid}},
            timeout=30,
            headers={"User-Agent": "LifeScienceBench/1.0"},
        )
        r.raise_for_status()
        payload = r.json()
        if payload.get("errors"):
            msg = (payload["errors"][0].get("message") or "").lower()
            if "not found" in msg:
                result["status"] = "none"
                result["summary"] = f"Variant {canonical_vid} not observed in gnomAD v4."
                return result
            result["status"] = "error"
            result["summary"] = f"gnomAD API error: {payload['errors'][0].get('message', '')[:150]}"
            return result
        v = ((payload.get("data") or {}).get("variant")) or {}
        if not v:
            result["status"] = "none"
            result["summary"] = f"Variant {canonical_vid} not found in gnomAD v4."
            return result

        def fmt(d):
            if not d:
                return None
            return {
                "ac": d.get("ac"), "an": d.get("an"),
                "af": float(d.get("af")) if d.get("af") is not None else None,
                "hom_alt": d.get("homozygote_count"),
            }

        genome, exome = fmt(v.get("genome")), fmt(v.get("exome"))
        max_af = max([d["af"] for d in (genome, exome) if d and d["af"] is not None], default=0.0)
        result["data"] = {
            "variant_id": v.get("variantId") or canonical_vid,
            "genome_freq": genome,
            "exome_freq": exome,
            "max_af_any_seqr": max_af,
            "flags": v.get("flags", []),
        }
        result["status"] = "success"
        result["summary"] = (
            f"gnomAD {canonical_vid}: max AF {max_af:.2e} "
            + (f"(genome AN {genome['an']})" if genome and genome.get("an") else "(not in gnomAD tables)" if max_af == 0 else "")
        )
        result["warnings"].append(
            "AF interpretation depends on ancestry subgroups; check population-specific fields for clinical use."
        )
    except Exception as e:
        return error_result("gnomad_frequency", e)

    return result


register_tool(
    ToolMeta(
        name="gnomad_frequency",
        description="gnomAD v4 population allele frequency (AC/AN/AF/homozygotes, exome+genome) for a GRCh38 SNV/indel like '7-140453136-A-T'.",
        domain="genomics",
        requires_input=["variant_id"],
        produces="artifact",
        func=_gnomad_frequency,
    )
)


# ── Monarch Initiative phenotype associations ──────────────────
def _monarch_phenotype(term: str = "", target: str = "gene", limit: int = 10, **kwargs) -> dict[str, Any]:
    """Search phenotype/disease terms and list associated genes via Monarch Initiative."""
    result = _result("monarch_phenotype")
    q = term or (kwargs.get("question") or "").strip(" ?.")
    tgt = target.strip().lower()
    category = {"gene": "biolink:Gene", "disease": "biolink:Disease", "phenotype": "biolink:PhenotypicFeature"}.get(tgt)
    if not q:
        result["summary"] = (
            "Provide a phenotype text (e.g. 'aortic root dilatation'), HPO ID (HP:0002616), "
            "or disease name; target=gene|disease|phenotype."
        )
        return result

    try:
        search_params = {"q": q, "limit": "8"}
        if tgt == "phenotype":
            search_params["category"] = "biolink:PhenotypicFeature"
        elif q.upper().startswith("HP:") and re.match(r"HP:\d{7}", q.upper()):
            search_params["q"] = q
        search = get_json(
            "https://api.monarchinitiative.org/v3/api/search",
            params=search_params,
        )
        items = search.get("items", []) or []
        if not items:
            result["status"] = "none"
            result["summary"] = f"Monarch found no entities for '{q}'."
            return result

        entity = next((i for i in items if i.get("id")), None)
        entity_id = entity.get("id")

        try:
            assoc = get_json(
                "https://api.monarchinitiative.org/v3/api/association",
                params={"entity": entity_id, "limit": str(min(int(limit), 20))},
            )
            assoc_items = assoc.get("items", []) or []
        except Exception:
            assoc_items = []

        associations = []
        for a in assoc_items[: int(limit)]:
            subj_id = a.get("subject") if isinstance(a.get("subject"), str) else (a.get("subject") or {}).get("id")
            obj_id = a.get("object") if isinstance(a.get("object"), str) else (a.get("object") or {}).get("id")
            subj_is_entity = subj_id == entity_id
            other_id = obj_id if subj_is_entity else subj_id
            other_name = (a.get("object_label") if subj_is_entity else a.get("subject_label")) or other_id
            associations.append({
                "id": other_id,
                "name": other_name,
                "category": a.get("object_category") if subj_is_entity else a.get("subject_category"),
                "relation": (a.get("predicate") or "").replace("biolink:", ""),
            })

        result["data"] = {
            "matched_entity": {"id": entity_id, "name": entity.get("name"), "category": entity.get("category")},
            "other_matches": [{"id": i.get("id"), "name": i.get("name")} for i in items[1:5]],
            "target": tgt,
            "associations": associations,
        }
        result["status"] = "success" if associations else "none"
        top3 = ", ".join(a["name"] or a["id"] for a in associations[:3])
        result["summary"] = (
            f"Monarch [{entity.get('name')}]: {len(associations)} {tgt} association(s)"
            + (f"; e.g. {top3}" if associations else "")
        )
    except Exception as e:
        return error_result("monarch_phenotype", e)

    return result


register_tool(
    ToolMeta(
        name="monarch_phenotype",
        description="Monarch Initiative: resolve a phenotype/HPO term then list associated genes or diseases (rare-disease prioritization).",
        domain="clinical",
        requires_input=["term"],
        produces="evidence",
        func=_monarch_phenotype,
    )
)
