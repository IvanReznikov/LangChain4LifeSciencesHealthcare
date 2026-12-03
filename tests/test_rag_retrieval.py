"""Local evidence-corpus retrieval: chunking, precision of the match, query-focused passages."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from langgraph_app.bootstrap import bootstrap

bootstrap()
from langgraph_app import graph as graph_mod  # noqa: E402
from langgraph_app.service import app  # noqa: E402
from langgraph_app.tools import _bench_vendor as bv  # noqa: E402
from langgraph_app.tools.rag_tools import _hybrid_retrieval  # noqa: E402

client = TestClient(app)

KRAS = """# Journal club: KRAS G12C inhibitors in NSCLC

Type: internal journal-club note prepared by the reading group.

## Why KRAS G12C is addressable

The G12C substitution leaves a cysteine in the switch-II pocket of KRAS. Sotorasib (AMG 510) and
adagrasib (MRTX849) bind that cysteine covalently and are approved for previously treated
KRAS G12C-mutated non-small-cell lung cancer.

## Adagrasib: KRYSTAL-1

Dy et al., N Engl J Med 2023;388:33-42 (n = 116): objective response rate 42.9%, median duration
of response 8.5 months, median PFS 6.5 months and median OS 12.6 months in previously treated patients.
"""

FLOW = """# Journal club: semaglutide in diabetic kidney disease (FLOW)

Type: internal journal-club note prepared by the nephrology reading group.

## Results

In 3,533 patients with type 2 diabetes and chronic kidney disease, semaglutide reduced the primary
composite kidney outcome (hazard ratio 0.76; 95% CI 0.66-0.88). The trial was stopped early for efficacy.
"""

OPIOID = """# SOP-QI-011: opioid surveillance dashboard

Type: standard operating procedure for population-level surveillance.

## 3. Dashboard rules

- Report each regimen as total MME/day with its CDC risk band.
- Regimens at 50 MME/day or more are listed for weekly review by the medication-safety pharmacist.
- Concurrent benzodiazepine prescribing is flagged separately.
"""


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    monkeypatch.setattr(bv, "CORPUS", tmp_path)
    bv._chunk_cache = None
    bv.ingest("kras.md", KRAS)
    bv.ingest("flow.md", FLOW)
    bv.ingest("opioid.md", OPIOID)
    yield tmp_path
    bv._chunk_cache = None


def docs(question):
    return [e.document for e in bv.retrieve_hybrid(question)]


# ── chunking ──────────────────────────────────────────────────────────────────

def test_chunks_keep_headings_with_their_paragraph_and_repeat_the_title():
    text = "# Title of the note\n\n" + "\n\n".join(
        f"## Section {i}\n\n" + "\n".join(f"Line {i}.{j} of body text that is about eighty characters long for the test." for j in range(6))
        for i in range(8)
    )
    chunks = bv._windows(text)
    assert len(chunks) > 2
    for n, chunk in enumerate(chunks):
        lines = chunk.splitlines()
        assert lines[0] == "# Title of the note"
        assert not lines[-1].startswith("#"), f"chunk {n} ends with an orphan heading"
        assert all(len(chunk) <= 1000 for _ in [0])
        if n:
            assert lines[1].startswith("## Section")  # never opens mid-paragraph
    assert "".join(c.split("\n", 1)[1] for c in chunks[1:]).count("Line 7.5") == 1  # nothing lost


def test_overlong_paragraph_is_cut_on_line_boundaries():
    para = "\n".join(f"word{i:03d} " + "x" * 90 for i in range(40))  # 40 lines, ~100 chars each
    pieces = bv._split_long(para, 900)
    assert len(pieces) == 5 and all(len(p) <= 900 for p in pieces)
    assert sum(len(p.splitlines()) for p in pieces) == 40
    assert all(piece.splitlines()[0].startswith("word") for piece in pieces)  # lines stay whole

    chunks = bv._windows("# T\n\n" + para)
    assert all(c.startswith("# T\n") for c in chunks)
    assert "".join(c.split("\n", 1)[1].replace("\n", "") for c in chunks) == para.replace("\n", "")


def test_single_line_document_still_chunks():
    chunks = bv._windows("x" * 2500)
    assert [len(c) for c in chunks] == [900, 900, 700]


# ── precision ─────────────────────────────────────────────────────────────────

def test_question_filler_words_and_generic_terms_do_not_match(corpus):
    assert set(docs("What does our local evidence corpus say about KRAS G12C inhibitors?")) == {"kras.md"}
    assert set(docs("Which GLP-1 trial reported kidney outcomes in patients with type 2 diabetes?")) == {"flow.md"}
    assert set(docs("What do our internal notes say about weekly MME review?")) == {"opioid.md"}


def test_plural_and_singular_are_one_concept(corpus):
    # "patients" is the only shared word with the FLOW note: not evidence for a KRAS question
    assert docs("adagrasib response in patients") == ["kras.md"]
    assert bv._content("patients trials analyses") == {"analyse"}  # generic paper words carry no topic
    assert bv._content("What does our notes say") == set()


def test_topic_absent_from_the_corpus_returns_nothing(corpus):
    assert bv.retrieve_hybrid("What does the corpus say about CRISPR guide design?") == []
    assert bv.retrieve_hybrid("") == []


def test_headings_are_labels_but_a_plain_title_is_content(corpus, tmp_path):
    # "FLOW" occurs only in the heading of flow.md, which is repeated on every chunk: not evidence
    assert bv.retrieve_hybrid("FLOW") == []
    # a plain first line is kept as the opening chunk's text, and only there
    bv.ingest("plain.txt", "Codename XQB-7 study notes\n\nBody text about pharmacokinetics in rats.\n\nMore body text here.")
    assert [e.citation for e in bv.retrieve_hybrid("XQB-7")] == ["plain.txt:0"]
    assert [e.citation for e in bv.retrieve_hybrid("pharmacokinetics rats")] == ["plain.txt:0"]


# ── query-focused passage ─────────────────────────────────────────────────────

def test_passage_is_the_sentence_that_answers(corpus):
    chunk = next(e for e in bv.retrieve_hybrid("What MME threshold triggers the weekly pharmacy review?")).excerpt
    passage, matched = bv.key_passage(chunk, "What MME threshold triggers the weekly pharmacy review?", bv.passage_weights())
    assert passage.startswith("Regimens at 50 MME/day or more are listed for weekly review")  # no bullet marker
    assert "Journal club" not in passage and "#" not in passage
    assert "mme" in matched and "weekly" in matched  # real words, not folded keys

    kras = next(e for e in bv.retrieve_hybrid("adagrasib response rate")).excerpt
    passage, _ = bv.key_passage(kras, "adagrasib response rate", bv.passage_weights())
    assert passage.startswith("Adagrasib: KRYSTAL-1 Dy et al.") and "42.9%" in passage  # heading travels with its text

    assert bv.key_passage("# T\n\nUnrelated text about boats.", "adagrasib") is None
    # no answering sentence: the head of the body is shown, never the heading line
    assert bv.passage_text(1, "# A heading\nBody first. Body second.", "zzz") == ("Body first. Body second.", [])
    assert bv.passage_text(0, "# A heading\nBody first.", "zzz")[0] == "Body first."


# ── tool + API ────────────────────────────────────────────────────────────────

def test_tool_reports_passages_and_an_empty_corpus(corpus):
    res = _hybrid_retrieval("What does our local evidence corpus say about KRAS G12C inhibitors?")
    assert res["status"] == "success" and [c["document"] for c in res["data"]["chunks"]] == ["kras.md"]
    top = res["data"]["chunks"][0]
    assert top["citation"] == "kras.md:0" and top["chunk"] == 0
    assert "KRAS" in top["excerpt"] and "kras" in {m.lower() for m in top["matched_terms"]}
    assert len(top["excerpt"]) <= bv._PASSAGE_LIMIT + 1 and not top["excerpt"].startswith("#")
    assert top["excerpt"].startswith(("Why KRAS", "The G12C", "Sotorasib"))  # a sentence, not the title
    assert _hybrid_retrieval("What does the corpus say about CRISPR guide design?")["status"] == "none"
    assert _hybrid_retrieval()["status"] == "abstain"

    r = client.post("/api/corpus/search", json={"query": "weekly pharmacy review"}).json()
    assert [c["document"] for c in r["chunks"]] == ["opioid.md"]
    assert r["chunks"][0]["passage"].startswith("Regimens at 50 MME/day") and "weekly" in r["chunks"][0]["matched_terms"]


def test_empty_corpus_abstains_with_a_hint(tmp_path, monkeypatch):
    monkeypatch.setattr(bv, "CORPUS", tmp_path)
    bv._chunk_cache = None
    res = _hybrid_retrieval("anything about aspirin")
    assert res["status"] == "abstain" and "Corpus page" in res["summary"]


def test_chunk_cache_follows_ingest_and_delete(corpus):
    assert {n for n, _, _ in bv._chunks()} == {"kras.md", "flow.md", "opioid.md"}
    cached = bv._chunks()
    assert bv._chunks() is cached  # unchanged corpus: no re-read
    bv.ingest("late.md", "# Late note\n\nAspirin inhibits COX-1 and COX-2 enzymes.")
    assert bv._chunks() is not cached and {n for n, _, _ in bv._chunks()} >= {"late.md"}
    assert docs("aspirin COX enzymes") == ["late.md"]
    assert bv.delete_corpus_document("late.md")
    assert docs("aspirin COX enzymes") == []


def test_list_items_are_quoted_without_their_bullet_marker(corpus):
    chunk = next(e for e in bv.retrieve_hybrid("weekly pharmacy review")).excerpt
    passage, _ = bv.key_passage(chunk, "What MME threshold triggers the weekly pharmacy review?", bv.passage_weights())
    assert not passage.startswith("-") and "weekly review" in passage


def test_graph_report_quotes_the_passages(corpus, monkeypatch, no_live=None):
    monkeypatch.setattr(graph_mod, "_MAX_LIVE_CALLS_PER_TEAM", 0)
    body = client.post(
        "/runs/graph",
        json={"question": "What does our local evidence corpus say about adagrasib response rates?"},
    ).json()
    assert body["status"] == "success" and "hybrid_retrieval" in body["manifest"]["tools_used"]
    evidence = body["markdown"].split("## Retrieved Evidence")[1].split("## ")[0]
    assert "**kras.md** (chunk 0)" in evidence and "flow.md" not in evidence and "opioid.md" not in evidence
    assert "Adagrasib: KRYSTAL-1 Dy et al." in evidence and "42.9%" in evidence
