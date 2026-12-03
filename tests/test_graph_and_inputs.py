"""Compiled StateGraph, SVG renderer, structured inputs, team tool planning and the graph-mode API path."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest
from fastapi.testclient import TestClient

from langgraph_app.bootstrap import bootstrap

bootstrap()
from langgraph_app import graph as graph_mod  # noqa: E402
from langgraph_app.graph import (  # noqa: E402
    _offline_route_teams,
    _team_tool_plan,
    get_graph_topology,
)
from langgraph_app.graph_view import layout, render_svg  # noqa: E402
from langgraph_app.inputs import detect_tool_inputs, extract_sequences  # noqa: E402
from langgraph_app.service import app  # noqa: E402
from langgraph_app.tools.registry import (  # noqa: E402
    LIVE_API_TOOLS,
    get_agent_tool_map,
    get_tool,
    tool_parameter_schema,
)

client = TestClient(app)
SVG = "{http://www.w3.org/2000/svg}"
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
CORPUS_QUESTION = "What does our local evidence corpus say about Boltz-2 binding affinity?"


# ── topology of the compiled graph ────────────────────────────────────────────

EXPECTED_NODES = {
    "__start__", "discover", "router", "supervisor_plan", "execute_teams",
    "after_execute_router", "supervisor_review", "discuss", "report", "__end__",
}
EXPECTED_EDGES = {
    ("__start__", "discover", "question", False),
    ("discover", "router", "registry", False),
    ("router", "execute_teams", "teams selected", True),
    ("router", "supervisor_plan", "auto route", True),
    ("supervisor_plan", "execute_teams", "plan", True),
    ("execute_teams", "after_execute_router", "results", False),
    ("after_execute_router", "report", "blocked", True),
    ("after_execute_router", "supervisor_review", "ok", True),
    ("supervisor_review", "discuss", "synthesis", False),
    ("discuss", "report", "review", False),
    ("report", "__end__", "report", False),
}


def test_topology_is_the_compiled_graph_with_labelled_edges():
    topo = get_graph_topology()
    assert {n["id"] for n in topo["nodes"]} == EXPECTED_NODES
    assert all(n["label"] and n["kind"] in {"start", "end", "router", "llm", "process", "output"} for n in topo["nodes"])
    edges = {(e["source"], e["target"], e["label"], e["conditional"]) for e in topo["edges"]}
    assert edges == EXPECTED_EDGES
    # no blank edge: every compiled edge carries a label the UI can show
    compiled = graph_mod.get_graph().get_graph()
    assert all(e["label"] for e in topo["edges"]) and len(topo["edges"]) == len(compiled.edges)

    lines = topo["mermaid"].splitlines()
    assert lines[0] == "flowchart LR"
    assert sum(1 for ln in lines if "-.->" in ln or ".->" in ln) == 5  # conditional edges are dotted
    assert "router{Router}" in topo["mermaid"] and "supervisor_plan[[Supervisor Plan]]" in topo["mermaid"]


# ── SVG renderer ──────────────────────────────────────────────────────────────

def _svg(markup: str) -> ET.Element:
    return ET.fromstring(markup)


def _edges(root: ET.Element) -> list[ET.Element]:
    return [p for p in root.iter(f"{SVG}path") if "lg-edge" in p.get("class", "")]


def test_svg_is_well_formed_and_every_node_and_edge_has_a_dom_hook():
    topo = get_graph_topology()
    root = _svg(render_svg())
    assert root.tag == f"{SVG}svg" and root.get("class") == "lg-graph"
    css = root.find(f"{SVG}style").text  # the stylesheet travels with the SVG
    # dark rules must match both an ancestor theme (workbench <html>) and the <svg> root (?theme=dark)
    assert '[data-theme="dark"] .lg-graph, .lg-graph[data-theme="dark"]).lg-graph' in css
    assert css.count("lg-graph[data-theme=\"dark\"])") == 15 and "\n[data-theme" not in css
    assert {g.get("data-node") for g in root.iter(f"{SVG}g") if g.get("data-node")} == EXPECTED_NODES
    paths = _edges(root)
    assert {p.get("data-edge") for p in paths} == {f"{s}>{t}" for s, t, _, _ in EXPECTED_EDGES}
    assert all(p.get("d", "").startswith("M ") for p in paths)
    assert sum("conditional" in p.get("class", "") for p in paths) == 5
    labels = [t.text for t in root.iter(f"{SVG}text") if t.get("class") == "lg-edge-label"]
    assert sorted(labels) == sorted({lbl for _, _, lbl, _ in EXPECTED_EDGES if lbl})
    assert not any("active" in p.get("class", "") for p in paths)  # nothing visited yet


def test_visited_path_lights_only_edges_that_were_traversed():
    auto_route = ["__start__", "discover", "router", "supervisor_plan", "execute_teams",
                  "after_execute_router", "supervisor_review", "discuss", "report", "__end__"]
    root = _svg(render_svg(visited=auto_route))
    active = {p.get("data-edge") for p in _edges(root) if "active" in p.get("class", "")}
    assert active == {
        "__start__>discover", "discover>router", "router>supervisor_plan", "supervisor_plan>execute_teams",
        "execute_teams>after_execute_router", "after_execute_router>supervisor_review",
        "supervisor_review>discuss", "discuss>report", "report>__end__",
    }
    assert "router>execute_teams" not in active  # the bypass the run did not take
    assert {g.get("data-node") for g in root.iter(f"{SVG}g") if "visited" in g.get("class", "")} == set(auto_route)
    assert all(p.get("marker-end") == "url(#lg-arrow-active)" for p in _edges(root) if p.get("data-edge") in active)

    # user-selected teams skip the supervisor; a blocked run skips the review board
    direct = ["__start__", "discover", "router", "execute_teams", "after_execute_router",
              "supervisor_review", "discuss", "report", "__end__"]
    assert "router>execute_teams" in {p.get("data-edge") for p in _edges(_svg(render_svg(visited=direct))) if "active" in p.get("class", "")}
    blocked = ["__start__", "discover", "router", "supervisor_plan", "execute_teams", "after_execute_router", "report", "__end__"]
    blocked_active = {p.get("data-edge") for p in _edges(_svg(render_svg(visited=blocked))) if "active" in p.get("class", "")}
    assert "after_execute_router>report" in blocked_active and "after_execute_router>supervisor_review" not in blocked_active


def test_visited_nodes_without_a_real_edge_between_them_light_nothing():
    root = _svg(render_svg(visited=["router", "report"]))
    assert not any("active" in p.get("class", "") for p in _edges(root))


def test_theme_stamped_on_the_svg_root_and_layout_bounds():
    dark = _svg(render_svg(theme="dark"))
    assert dark.get("data-theme") == "dark" and dark.get("class") == "lg-graph"
    light = render_svg()
    assert _svg(light).get("data-theme") is None  # no attribute: inherits the page theme
    assert "</defs>\n<g class=\"lg-edges\">" in light
    topo = get_graph_topology()
    for per_row in (3, 5, 8, 12):
        lay = layout(topo, per_row=per_row)
        for n in lay["nodes"]:
            assert n["x"] >= 0 and n["x"] + n["w"] <= lay["width"], (per_row, n["id"])
            assert n["y"] >= 0 and n["y"] + n["h"] <= lay["height"], (per_row, n["id"])
        for e in lay["edges"]:
            assert 0 <= e["label_x"] <= lay["width"] and 0 <= e["label_y"] <= lay["height"], (per_row, e)
    assert layout(topo, per_row=5)["rows"] == 2  # ten stages fold into two serpentine rows


# ── structured input detection ────────────────────────────────────────────────

def test_declared_short_sequence_is_detected_and_typed():
    q = "Design primers for sequence: ATGTGCTAAGCTTGCATGCCTGCAGGTCGAC"
    assert extract_sequences(q) == {"dna": "ATGTGCTAAGCTTGCATGCCTGCAGGTCGAC"}
    assert detect_tool_inputs(q)["sequence_kind"] == "dna"

    pep = "Perform biophysical QC on peptide: MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGET"
    assert detect_tool_inputs(pep)["sequence_kind"] == "protein"

    fasta = ">sp|P01108|G5E9U5 MYC_HUMAN\nMTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLVEIL"
    assert detect_tool_inputs(fasta)["fasta_text"] == fasta


def test_plain_language_is_not_a_sequence():
    for q in (
        "Which primer design approach should I use for AT-rich templates?",
        "Design SpCas9 CRISPR guide RNAs for the human genome",
        "Protein sequence: Please use the canonical human sequence.",
    ):
        assert "sequence" not in detect_tool_inputs(q), q


def test_smiles_detection_requires_structural_syntax():
    assert detect_tool_inputs(f"Analyze aspirin SMILES: {ASPIRIN}")["smiles"] == ASPIRIN
    assert detect_tool_inputs(f"Analyze aspirin SMILES: {ASPIRIN}")["smiles_list"] == ASPIRIN
    # biomedical acronyms that happen to parse as SMILES never trigger chemistry tools
    chat = "Compare SNP, PBS, CNS, CSF and CHF biomarkers between NanoString and PCR panels"
    assert "smiles" not in detect_tool_inputs(chat)
    assert extract_sequences("Protein sequence: Please use the canonical human sequence.") == {}


def test_explicit_attachments_win_over_question_text():
    got = detect_tool_inputs("Analyze aspirin SMILES: " + ASPIRIN, {"smiles": "c1ccccc1"})
    assert got["smiles"] == "c1ccccc1" and got["smiles_list"] == "c1ccccc1"


def test_fhir_bundle_in_question_text():
    bundle = '{"resourceType": "Bundle", "entry": [{"resource": {"resourceType": "Patient"}}]}'
    assert detect_tool_inputs(f"QC this record: {bundle}")["fhir_text"] == bundle


# ── team tool planning ────────────────────────────────────────────────────────

def _skip(team, question, inputs=None):
    return {s["tool"]: s["reason"] for s in _team_tool_plan(team, question, inputs or {})[1]}


def test_plan_runs_relevant_offline_tools_and_skips_live_ones_that_are_not():
    run, skip = _team_tool_plan("literature_review", CORPUS_QUESTION, {})
    assert "hybrid_retrieval" in run and "lit_search" in run  # pinned: the point of the team
    skip = {s["tool"]: s["reason"] for s in skip}
    assert skip["corpus_ingest"].startswith("needs text")
    assert "abstract_fetch" in skip and "not relevant" in skip["abstract_fetch"]
    assert len([t for t in run if t in LIVE_API_TOOLS]) <= graph_mod._MAX_LIVE_CALLS_PER_TEAM


def test_plan_requires_structured_inputs_the_tool_cannot_derive():
    q = "Design primers for sequence: ATGTGCTAAGCTTGCATGCCTGCAGGTCGAC"
    assert "primer_design" not in _team_tool_plan("biology", q, {})[0]
    run = _team_tool_plan("biology", q, {"sequence": "ATGTGCTAAGCTTGCATGCCTGCAGGTCGAC"})[0]
    assert "primer_design" in run
    skip = _skip("biology", q, {"sequence": "ATGTGCTAAGCTTGCATGCCTGCAGGTCGAC"})
    assert skip["omics_qc"] == "needs csv_text" and skip["fasta_parser"] == "needs fasta_text"


def test_live_api_calls_are_capped_per_team():
    words = " ".join(
        t.replace("_", " ") for t in sorted(LIVE_API_TOOLS & set(get_agent_tool_map().get("medical", [])))
    )
    run, skip = _team_tool_plan("medical", f"Research question mentioning {words}", {})
    live = [t for t in run if t in LIVE_API_TOOLS]
    assert len(live) == graph_mod._MAX_LIVE_CALLS_PER_TEAM
    assert any("cap reached" in s["reason"] for s in skip)
    assert "medical_safety_gate" not in run  # runs once per graph, never inside a team


def test_generic_words_do_not_pull_in_structure_prediction():
    run, _ = _team_tool_plan("biology", "Which sequence quality metrics should I report?", {})
    assert "structure_predict" not in run
    assert graph_mod._stem("primers") == "primer" and graph_mod._stem("class") == "class"


def test_every_planned_tool_is_registered_and_callable():
    for team in get_agent_tool_map():
        run, skip = _team_tool_plan(team, CORPUS_QUESTION, {})
        for t in run:
            assert get_tool(t) is not None and get_tool(t).func is not None, (team, t)
        for s in skip:
            assert get_tool(s["tool"]) is not None, (team, s)
            req = tool_parameter_schema(get_tool(s["tool"]))["required"]
            assert not (s["reason"].startswith("needs ") and not req), (team, s)


# ── offline routing ───────────────────────────────────────────────────────────

def test_offline_routes_a_corpus_question_to_the_retrieval_team_first():
    teams, thought = _offline_route_teams(CORPUS_QUESTION, {})
    assert teams[0] == "literature_review" and "Offline" in thought
    assert _offline_route_teams("What does the literature say about KRAS G12C inhibitors in lung cancer?", {})[0][0] == "literature_review"
    assert "chemistry" in _offline_route_teams(f"Analyze aspirin SMILES: {ASPIRIN}", {})[0]
    assert "biology" in _offline_route_teams("Design primers for sequence: ATGTGCTAAGCTTGCATGCCTGCAGGTCGAC", {})[0]
    assert "medical" in _offline_route_teams("Calculate eGFR and MELD for a synthetic case (dose check)", {})[0]
    assert _offline_route_teams("Tell me something interesting", {})[0] == ["literature_review"]


# ── service: graph-mode trace, visited path and graph endpoints ───────────────

@pytest.fixture
def no_live_calls(monkeypatch):
    """Keep the API tests hermetic: every public-API tool is skipped by the per-team cap."""
    monkeypatch.setattr(graph_mod, "_MAX_LIVE_CALLS_PER_TEAM", 0)


def test_graph_run_is_traced_per_node(no_live_calls):
    r = client.post("/runs/graph", json={"question": "SMILES: CCO", "active_agents": ["chemistry"]})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "success"
    nodes = [s["node"] for s in body["trace"] if s.get("node")]
    assert nodes == ["discover", "router", "execute_teams", "after_execute_router", "supervisor_review", "discuss", "report"]
    assert all(s.get("phase") for s in body["trace"] if s.get("node"))
    visited = body["manifest"]["visited_nodes"]
    assert visited == ["__start__", *nodes, "__end__"]
    assert visited not in (None, []) and body["manifest"]["mode"] == "graph"

    r2 = client.post("/runs/graph", json={"question": "SMILES: CCO"})  # auto route -> supervisor plans
    nodes2 = [s["node"] for s in r2.json()["trace"] if s.get("node")]
    assert nodes2[2] == "supervisor_plan"


def test_blocked_graph_run_stops_at_the_check_gate(no_live_calls):
    r = client.post("/runs/graph", json={"question": "Diagnose this patient and prescribe amoxicillin 500mg"})
    body = r.json()
    assert body["status"] == "blocked"
    visited = body["manifest"]["visited_nodes"]
    assert visited == ["__start__", "discover", "router", "supervisor_plan", "execute_teams",
                       "after_execute_router", "report", "__end__"]
    by_node = {s["node"]: s for s in body["trace"] if s.get("node")}
    assert "supervisor_review" not in by_node and "discuss" not in by_node
    gate = next(s for s in body["trace"] if s.get("node") == "execute_teams" and "medical_safety_gate" in (s.get("tools") or []))
    assert gate["status"] == "blocked"
    assert by_node["after_execute_router"]["status"] == "blocked" and "blocked" in by_node["after_execute_router"]["message"]
    assert body["trace"][-1]["status"] == "blocked" and "safety gate" in body["trace"][-1]["message"]


def test_graph_endpoints_expose_topology_svg_and_last_run(no_live_calls):
    client.post("/runs/graph", json={"question": "SMILES: CCO", "active_agents": ["chemistry"]})
    api = client.get("/api/langgraph").json()
    assert {n["id"] for n in api["topology"]["nodes"]} == EXPECTED_NODES
    assert api["mermaid"].startswith("flowchart LR")
    visited = api["last_graph_run"]["visited_nodes"]
    assert visited[0] == "__start__" and visited[-1] == "__end__"
    lit = {p.get("data-edge") for p in _edges(_svg(api["svg"])) if "active" in p.get("class", "")}
    assert lit == {f"{a}>{b}" for a, b in zip(visited, visited[1:])}  # every hop of the last run, nothing else

    dark = client.get("/api/langgraph.svg", params={"theme": "dark"})
    assert dark.status_code == 200 and "image/svg+xml" in dark.headers["content-type"]
    assert dark.text.lstrip().startswith("<svg")  # standalone file: no wrapper, well-formed XML
    assert _svg(dark.text).get("data-theme") == "dark"
    assert _svg(client.get("/api/langgraph.svg").text).get("data-theme") == "light"
    # the theme is whitelisted before rendering: nothing else can reach the markup
    odd = client.get("/api/langgraph.svg", params={"theme": 'x"><script>alert(1)</script>'})
    assert _svg(odd.text).get("data-theme") == "light" and "script" not in odd.text

    page = client.get("/graph")
    assert page.status_code == 200
    assert 'data-node="after_execute_router"' in page.text and "after_execute_router&gt;report" in page.text
    assert "<script src=\"http" not in page.text  # self-contained page: no CDN dependency


def test_corpus_question_in_graph_mode_retrieves_ingested_evidence(no_live_calls):
    fname = "_pytest_corpus_boltz2.md"
    text = (
        "# Boltz-2 binding affinity notes\n\n"
        "Boltz-2 predicts protein-ligand binding affinity (IC50) and outperforms FEP baselines "
        "with a spearman correlation of 0.62 on the Merk mgm benchmark set."
    )
    try:
        assert client.post("/api/corpus/ingest", json={"filename": fname, "text": text}).status_code == 200
        body = client.post("/runs/graph", json={"question": CORPUS_QUESTION}).json()
        assert body["status"] == "success"
        # the teams that actually ran, not the (empty) workbench selection
        assert body["manifest"]["agents_used"] == ["literature_review"] and body["manifest"]["tools_used"]
        assert "hybrid_retrieval" in body["manifest"]["tools_used"]
        assert "spearman" in body["markdown"].lower()
    finally:
        assert client.delete(f"/api/corpus/{fname}").status_code == 200


def test_node_details_record_what_each_node_did(no_live_calls):
    """The Architecture inspector and the exported manifest show every node's work."""
    import json

    body = client.post("/runs/graph", json={"question": CORPUS_QUESTION}).json()
    nd = body["manifest"]["node_details"]
    assert {
        "__start__", "__end__", "discover", "router", "supervisor_plan", "execute_teams",
        "after_execute_router", "supervisor_review", "discuss", "report",
    } <= set(nd)
    assert nd["discover"]["agents_available"] == 32 and nd["discover"]["tools_available"] == 134
    assert nd["router"]["decision"] == "supervisor_plan" and "supervisor decides" in nd["router"]["reason"]
    assert nd["supervisor_plan"]["selected_agents"] == ["literature_review"]
    assert "Offline deterministic routing" in nd["supervisor_plan"]["thought"]
    assert nd["supervisor_plan"]["teams"][0]["domain"] == "literature"

    executed = nd["execute_teams"]
    assert executed["safety_gate"] == {"status": "passed"}
    team = executed["teams"][0]
    assert team["agent"] == "literature_review" and team["status"] == "success"
    tool = next(t for t in team["tools"] if t["tool"] == "hybrid_retrieval")
    assert tool["status"] == "success" and tool["domain"] == "rag" and isinstance(tool["elapsed_ms"], int)
    assert tool["args"]["question"] == CORPUS_QUESTION and '"chunks"' in tool["data"]
    # a large payload is clipped to a JSON preview that says how much was left out
    data = tool["data"]
    assert len(data) <= 2560 and (len(data) < 2500 or data.endswith("characters]"))
    assert executed["tools_run"] == len(team["tools"])

    assert nd["after_execute_router"]["decision"] == "supervisor_review"
    assert "literature_review" in nd["supervisor_review"]["teams_reviewed"]
    assert nd["discuss"]["reviewers"] == ["Domain Scientist", "Methods & Statistics Critic", "Data Quality Reviewer"]
    assert "Research Question" in nd["report"]["sections"] and nd["report"]["report"].startswith("# ")
    assert nd["__end__"]["visited"][-1] == "report" and "hybrid_retrieval" in nd["__end__"]["tools_used"]
    assert set(nd["__start__"]) == {"question", "inputs", "selected_agents"}
    json.dumps(body["manifest"])  # export-safe

    # a reload still finds the record: the stored manifest is served with the graph
    last = client.get("/api/langgraph").json()["last_graph_run"]
    assert last["run_id"] == body["run_id"] and last["node_details"] == nd

    # a blocked run records what the gate matched and where the router sent it
    blocked = client.post("/runs/graph", json={"question": "Should I double my metformin dose?"}).json()
    details = blocked["manifest"]["node_details"]
    assert details["execute_teams"]["safety_gate"]["status"] == "blocked"
    assert details["execute_teams"]["safety_gate"]["category"] == "individualized_dosing"
    assert details["after_execute_router"]["decision"] == "report"
    assert "supervisor_review" not in details and "discuss" not in details


def test_blocked_response_quotes_the_matched_phrase_and_theme_reaches_molecule_svgs():
    body = client.post("/runs", json={"question": "Should I take ibuprofen 600mg three times a day for my back pain?"}).json()
    assert body["status"] == "blocked" and "**Matched request:**" in body["markdown"]
    assert "individual_treatment_decision" in body["markdown"]
    safety = [s for s in body["trace"] if s.get("phase") == "safety"]
    assert len(safety) == 1 and "matched: Should I take ibuprofen" in safety[0]["detail"]
    assert body["trace"][-1]["status"] == "blocked"

    dark = client.get("/api/chem/svg", params={"smiles": ASPIRIN, "theme": "dark"})
    assert dark.status_code == 200 and 'data-palette="dark"' in dark.text
    assert 'data-palette="light"' in client.get("/api/chem/svg", params={"smiles": ASPIRIN}).text
    tool = client.post(
        "/api/tools/druglikeness_panel/run",
        json={"args": {"smiles_list": ASPIRIN}, "theme": "dark"},
    ).json()
    assert all('data-palette="dark"' in p["svg"] for p in tool["svg_previews"]) and tool["svg_previews"]
    assert client.post("/api/tools/druglikeness_panel/run", json={"args": {"smiles_list": ASPIRIN}}).json()["svg_previews"][0]["svg"].count('data-palette="light"') == 1


# ── word-boundary keyword triggers ────────────────────────────────────────────

def test_mentions_matches_whole_words_not_substrings():
    from langgraph_app.inputs import mentions

    assert mentions("Design PCR primers for this coding fragment", "primer", "rag")      # "fragment" is not "rag"
    assert not mentions("Design PCR primers for this coding fragment", "rag")
    assert not mentions("general considerations for generating counts", "gene")            # "general" is not "gene"
    assert mentions("Which genes are expressed in the tumour?", "gene", "expression")     # prefix still matches
    assert mentions("Is aspirin a PAINS alert trigger?", "pains")


def test_primer_question_does_not_trigger_corpus_retrieval(no_live_calls):
    body = client.post(
        "/runs",
        json={"question": "Design PCR primers for this coding fragment: sequence: " + "ACGT" * 30},
    ).json()
    assert "hybrid_retrieval" not in body["manifest"]["tools_used"]
    assert "primer_design" in body["manifest"]["tools_used"]


def test_blocked_card_quotes_the_whole_clause():
    body = client.post("/runs", json={"question": "Should I double my metformin dose?"}).json()
    assert "**Matched request:** _Should I double my metformin dose_" in body["markdown"]
