"""
LangGraph LifeScienceBench — RAG Tools.
Dependency-free hybrid retrieval over the local corpus.
Uses vendored bench functions (no external lifesciencebench dependency).
"""

from typing import Any
import re

from ._bench_vendor import (
    ingest,
    list_corpus_documents,
    parse,
    passage_text,
    passage_weights,
    retrieve_hybrid,
)
from .registry import ToolMeta, register_tool
from .knowledge_tools import make_knowledge_tool, LITERATURE_PROMPT
from langgraph_app.config import MAX_RETRIEVAL_CHUNKS


# ── Tool 10: Hybrid Retrieval ──────────────────────────────────
def _hybrid_retrieval(
    question: str = "", k: int = MAX_RETRIEVAL_CHUNKS, **kwargs
) -> dict[str, Any]:
    """Retrieve relevant document chunks using hybrid TF-IDF + character n-gram scoring."""
    result: dict[str, Any] = {
        "tool": "hybrid_retrieval",
        "status": "abstain",
        "summary": "",
        "data": {"chunks": []},
        "warnings": [],
    }

    if not question:
        result["summary"] = "No question provided for retrieval."
        return result

    try:
        chunks = retrieve_hybrid(question, k=k)
        # Show the sentence(s) that answer the question, not the first 300 characters of the chunk
        weights = passage_weights()
        result["data"]["chunks"] = []
        for e in chunks:
            excerpt, matched = passage_text(e.chunk, e.excerpt, question, weights)
            result["data"]["chunks"].append({
                "citation": e.citation,
                "document": e.document,
                "chunk": e.chunk,
                "excerpt": excerpt,
                "matched_terms": matched,
                "score": e.score,
            })
        result["data"]["total_chunks"] = len(chunks)

        if chunks:
            result["status"] = "success"
            docs_found = len(set(c["document"] for c in result["data"]["chunks"]))
            result["summary"] = (
                f"Retrieved {len(chunks)} chunk(s) from {docs_found} document(s)"
            )
        elif not list_corpus_documents():
            result["status"] = "abstain"
            result["summary"] = "Local evidence corpus is empty - add documents on the Corpus page first."
        else:
            result["status"] = "none"
            result["summary"] = (
                "No local evidence retrieved. Substantive claims withheld."
            )
    except Exception as e:
        result["status"] = "error"
        result["summary"] = f"Retrieval error: {str(e)}"

    return result


register_tool(
    ToolMeta(
        name="hybrid_retrieval",
        description="Retrieve relevant scientific text chunks from the local corpus using hybrid TF-IDF + character n-gram scoring. Returns cited evidence.",
        domain="rag",
        requires_input=["question"],
        produces="evidence",
        func=_hybrid_retrieval,
    )
)


# ── Tool 11: Corpus Ingest ─────────────────────────────────────
def _corpus_ingest(
    text: str = "", filename: str = "uploaded_document.txt", **kwargs
) -> dict[str, Any]:
    """Ingest a text document into the local corpus for later retrieval."""
    result: dict[str, Any] = {
        "tool": "corpus_ingest",
        "status": "abstain",
        "summary": "",
        "data": {},
        "warnings": [],
    }

    if not text:
        result["summary"] = "No text provided for ingestion."
        return result

    try:
        # parse/validate first so failed documents never reach the corpus directory
        manifest = parse(filename, text)
        stored_name = ingest(filename, text)

        result["data"] = {
            "stored_as": stored_name,
            "manifest_kind": manifest.get("kind", "unknown"),
            "sha256": manifest.get("sha256", ""),
        }
        result["status"] = "success"
        result["summary"] = f"Ingested document as '{stored_name}'"
    except Exception as e:
        result["status"] = "error"
        result["summary"] = f"Skipped '{filename}': {e}"
        result["warnings"].append(f"Document skipped, nothing written to corpus: {e}")

    return result


register_tool(
    ToolMeta(
        name="corpus_ingest",
        description="Ingest a text document into the local corpus for retrieval. Provide the document text and an optional filename.",
        domain="rag",
        requires_input=["text", "filename"],
        produces="evidence",
        func=_corpus_ingest,
    )
)


# ── Tool: Literature Knowledge (LLM-powered, ALWAYS fires) ───
register_tool(
    make_knowledge_tool(
        domain="literature",
        tool_name="literature_knowledge",
        description="Answer ANY literature question: landmark papers, systematic review strategy, critical appraisal, evidence grading — open-ended. Always runs.",
        domain_label="Scientific Literature",
        system_prompt=LITERATURE_PROMPT,
    )
)


# ── Quick Wins: Literature Search (Europe PMC) ─────────────────
# Words that carry nothing once a whole question is turned into a search expression
_QUERY_STOP = frozenset(
    """
    what which who whom whose when where why how are is was were been being am do does did done have has had having
    can could should would will shall may might must about for from with without into onto over under between among
    through during before after above below our their his her its your my this that these those there here any some
    many much more most few less least all both each every other another such same own than then them they we you it
    not no nor and or but if because while whilst please tell show shown list summarize summarise compare versus vs
    report reports reported reporting say says said note notes internal also just only very really new recent latest known
    using use used based regarding per within across against upon out up down off at by in on to of the a an as
    supports support supported published evidence study studies research analysis result results data paper papers
    literature review reviews clinical trial trials patient patients cohort effect effects design approaches approach
    """
    .split()
)


def _term_match(term: str, acronym: bool = False) -> str:
    """Europe PMC does not stem, so both simple number forms of a term are searched."""
    forms = {term}
    if not acronym:  # ARDS or DNA have no plural form worth matching
        if len(term) > 3 and term.endswith("ies"):
            forms.add(term[:-3] + "y")
        elif len(term) > 3 and term.endswith("s") and not term.endswith("ss"):
            forms.add(term[:-1])
        elif len(term) > 2 and term.endswith("y"):
            forms.add(term[:-1] + "ies")
        else:
            forms.add(term + "s")
    if len(forms) == 1:
        return f"TITLE_ABS:{term}"
    return "(" + " OR ".join(f"TITLE_ABS:{form}" for form in sorted(forms)) + ")"


def _focused_query(question: str, max_terms: int = 8) -> str:
    """Turn a natural-language question into a precise search expression.

    Sent verbatim, a sentence makes Europe PMC AND every word ("what", "our" and "notes"
    included), which returns a handful of loosely related papers or nothing at all.  The
    question's content terms are ANDed instead, restricted to titles and abstracts.
    """
    terms: list[tuple[str, str]] = []  # (lower-case term, token as written)
    for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]+", question):
        low = token.lower()
        if low not in _QUERY_STOP and low not in (t for t, _ in terms):
            terms.append((low, token))
    return " AND ".join(
        _term_match(term, token.isupper() and len(token) <= 5) for term, token in terms[:max_terms]
    )


def _is_sentence(text: str) -> bool:
    """A question or statement rather than a keyword query (the registry aliases `query` to
    the question, so a sentence can arrive in either argument)."""
    words = re.findall(r"[A-Za-z0-9\-]+", text)
    return len(words) >= 7 and sum(word.lower() in _QUERY_STOP for word in words) >= 2


def _lit_search(query: str = "", limit: int = 8, **kwargs) -> dict[str, Any]:
    """Search Europe PMC (PubMed + preprints + citations metadata).

    A keyword ``query`` is sent as given (fielded syntax is allowed).  A whole question or
    sentence is turned into a focused expression first.
    """
    from ._http import get_json, error_result

    result: dict[str, Any] = {
        "tool": "lit_search", "status": "abstain", "summary": "", "data": {}, "warnings": [],
    }
    raw = (query or kwargs.get("question") or "").strip()
    focus = _is_sentence(raw)
    expression = _focused_query(raw) if focus else raw
    if not expression:
        result["summary"] = "Provide a literature search query."
        return result
    sort = "CITED desc" if focus else None

    def _search(expr: str) -> dict[str, Any]:
        params: dict[str, Any] = {
            "query": expr, "format": "json", "pageSize": str(min(limit, 25)), "resultType": "lite",
        }
        if sort:
            params["sort"] = sort
        return get_json("https://www.ebi.ac.uk/europepmc/webservices/rest/search", params=params)

    try:
        data = _search(expression)
        hits = data.get("resultList", {}).get("result", [])
        scope = "titles and abstracts"
        if not hits and focus:
            # no title or abstract mentions every term: try the full text once
            expression = expression.replace("TITLE_ABS:", "")
            data = _search(expression)
            hits = data.get("resultList", {}).get("result", [])
            scope = "full text"
        papers = [
            {
                "title": h.get("title"),
                "authors": h.get("authorString"),
                "journal": h.get("journalTitle"),
                "year": h.get("pubYear"),
                "pmid": h.get("pmid") or None,
                "doi": h.get("doi") or None,
                "type": h.get("pubType"),
                "cited_by": int(h["citedByCount"]) if h.get("citedByCount") else 0,
                "is_open_access": h.get("isOpenAccess") == "Y",
            }
            for h in hits
        ]
        result["data"] = {"query": expression, "hit_count": data.get("hitCount"), "papers": papers}
        if focus:
            result["data"].update({"question": raw, "scope": scope, "sort": "most-cited first"})
        result["status"] = "success" if papers else "none"
        if papers:
            top = papers[0]
            where = f" in {scope} (most-cited first)" if focus else ""
            result["summary"] = (
                f"Europe PMC: {data.get('hitCount')} hits{where}; top: {top['year']} '{(top['title'] or '')[:80]}'"
            )
        else:
            result["summary"] = f"No Europe PMC results for '{expression}'."
    except Exception as e:
        return error_result("lit_search", e)

    return result


register_tool(
    ToolMeta(
        name="lit_search",
        description="Search scientific literature via Europe PMC: titles, authors, journals, years, PMIDs/DOIs, citation counts. Supports fielded queries; a whole question is reduced to its content terms.",
        domain="rag",
        requires_input=["question"],
        produces="evidence",
        func=_lit_search,
    )
)


# ── Quick Wins: Bioconcept Tagging (PubTator3) ─────────────────
def _bioconcept_tagging(pmid: str = "", **kwargs) -> dict[str, Any]:
    """Tag genes/diseases/chemicals/species/variants in an article via PubTator3."""
    from ._http import get_text, error_result

    result: dict[str, Any] = {
        "tool": "bioconcept_tagging", "status": "abstain", "summary": "", "data": {}, "warnings": [],
    }
    pmid = pmid or next(iter(re.findall(r"\b(\d{6,9})\b", kwargs.get("question") or "")), "")
    if not pmid:
        result["summary"] = "Provide a PubMed ID (PMID) to annotate with PubTator3 bioconcepts."
        return result

    try:
        import json as _json

        raw = get_text(
            "https://www.ncbi.nlm.nih.gov/research/pubtator-api/publications/export/biocjson",
            params={"pmids": pmid},
        )
        concepts: dict[str, dict[str, int]] = {}
        mentions: list[dict[str, Any]] = []
        docs = _json.loads(raw).get("PubTator3", [])
        for doc in docs:
            for passage in doc.get("passages", []):
                for ann in passage.get("annotations", []):
                    ctype = ann.get("infons", {}).get("type", "unknown")
                    text_ = ann.get("text", "")
                    loc = next(iter(ann.get("locations", [{}])), {})
                    concepts.setdefault(ctype, {})
                    concepts[ctype][text_] = concepts[ctype].get(text_, 0) + 1
                    if len(mentions) < 40:
                        mentions.append({"type": ctype, "text": text_, "offset": loc.get("offset")})
        if not concepts:
            result["status"] = "none"
            result["summary"] = f"PubTator3 returned no annotations for PMID {pmid}."
            return result
        by_type = {k: sorted(v.items(), key=lambda x: -x[1]) for k, v in concepts.items()}
        result["data"] = {"pmid": pmid, "concept_counts": {k: len(v) for k, v in by_type.items()}, "top_concepts_by_type": {k: v[:10] for k, v in by_type.items()}, "mentions_sample": mentions}
        result["status"] = "success"
        headline = "; ".join(f"{k}: {len(v)}" for k, v in by_type.items())
        result["summary"] = f"PubTator3[{pmid}] -> {headline}"
    except Exception as e:
        return error_result("bioconcept_tagging", e)

    return result


register_tool(
    ToolMeta(
        name="bioconcept_tagging",
        description="PubTator3 bioconcept tagging for a PMID: extract gene/disease/chemical/species/variant mentions with positions.",
        domain="rag",
        requires_input=["pmid"],
        produces="evidence",
        func=_bioconcept_tagging,
    )
)
