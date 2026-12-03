"""Offline unit & API integration tests for LifeScienceBench service, registry, and workbench."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from langgraph_app.agents.registry import list_agent_names
from langgraph_app.bootstrap import bootstrap
from langgraph_app.service import app
from langgraph_app.tools.registry import (
    TOOL_EXAMPLES,
    build_openai_tool_defs,
    get_agent_knowledge_tool,
    get_agent_tool_map,
    get_tool,
    invoke_tool_safely,
    list_tool_names,
    tool_parameter_schema,
)

bootstrap()
client = TestClient(app)


class TestRegistryAndSchemas:
    def test_bootstrap_counts(self):
        assert len(list_agent_names()) >= 32
        assert len(list_tool_names()) >= 130

    def test_every_tool_has_valid_json_schema(self):
        for tname in list_tool_names():
            meta = get_tool(tname)
            assert meta is not None and meta.func is not None
            schema = tool_parameter_schema(meta)
            assert schema["type"] == "object"
            assert isinstance(schema["properties"], dict)
            assert isinstance(schema["required"], list)

    def test_every_parameter_has_a_description(self):
        # The workbench form and the LLM tool schema both show these strings
        generic = []
        for tname in list_tool_names():
            for pname, pdef in tool_parameter_schema(get_tool(tname))["properties"].items():
                if pdef["description"].startswith((f"Parameter '{pname}'", f"Input {pname}")):
                    generic.append(f"{tname}.{pname}")
        assert generic == [], f"parameters without a _PARAM_HINTS description: {generic}"

    def test_invalid_numeric_input_returns_error_not_crash(self):
        res = invoke_tool_safely(
            "renal_function", {"age_years": "abc", "sex": "female", "serum_creatinine_mg_dl": "1.0"}
        )
        assert res["status"] == "error"
        assert "'age_years' expected integer, got 'abc'" in res["summary"]
        assert res["data"] == {"invalid_params": {"age_years": "expected integer, got 'abc'"}}
        assert invoke_tool_safely("af_risk_scores", {"age": "seventy"})["status"] == "error"
        # numeric strings that *are* valid keep working
        ok = invoke_tool_safely(
            "renal_function", {"age_years": "45", "sex": "female", "serum_creatinine_mg_dl": "1.2", "weight_kg": "70"}
        )
        assert ok["status"] == "success"

    def test_openai_tool_defs_capped_below_128(self):
        defs = build_openai_tool_defs(
            query="Compute Lipinski drug-likeness and ESOL solubility for SMILES CC(=O)Oc1ccccc1C(=O)O"
        )
        assert 1 <= len(defs) <= 48
        names = [d["function"]["name"] for d in defs]
        assert "solubility_esol" in names or "druglikeness_panel" in names
        # Ensure real introspected parameter names exist (not empty properties)
        esol_def = next(d for d in defs if d["function"]["name"] == "solubility_esol")
        assert "smiles_list" in esol_def["function"]["parameters"]["properties"]

    def test_all_agents_mapped_and_have_knowledge_tools(self):
        amap = get_agent_tool_map()
        for agent in list_agent_names():
            if agent == "discussion":
                continue
            assert amap.get(agent), f"Agent {agent} has no mapped tools"
            assert get_agent_knowledge_tool(agent), f"Agent {agent} missing knowledge tool"

    def test_safe_invocation_coercion_and_unknown_kwargs(self):
        res = invoke_tool_safely(
            "renal_function",
            {
                "age_years": "65",
                "sex": "female",
                "serum_creatinine_mg_dl": "1.2",
                "weight_kg": "70",
                "unused_extra": "ignored",
            },
        )
        assert res["status"] == "success"
        assert "eGFR" in res["summary"]

        # molecular_identity requires positional `question` — verify safe synthesis from smiles
        mol_res = invoke_tool_safely("molecular_identity", {"smiles": "CCO"})
        assert mol_res["status"] == "success"


class TestServiceEndpoints:
    def test_workbench_ui_and_static_assets(self):
        r = client.get("/")
        assert r.status_code == 200
        assert "LifeScienceBench" in r.text
        assert "/static/app.js" in r.text

        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200

    def test_graph_page_renders_clean_svg(self):
        r = client.get("/graph")
        assert r.status_code == 200
        assert "<svg" in r.text
        assert "Safety Gate" in r.text

    def test_health_overview_agents_tools(self):
        h = client.get("/health").json()
        assert h["status"] == "ok"
        assert h["agent_count"] >= 32
        assert h["tool_count"] >= 130
        assert "diagnostics" in h

        ov = client.get("/overview").json()
        assert len(ov["agents"]) >= 32
        assert len(ov["tools"]) >= 130

        ag = client.get("/api/agents").json()
        assert ag["total"] >= 32
        assert len(ag["presets"]) >= 4

        tl = client.get("/api/tools?domain=chemistry").json()
        assert tl["filtered"] >= 20
        assert all(t["domain"] == "chemistry" for t in tl["tools"])

    def test_direct_tool_runner_and_svg_preview(self):
        r = client.post(
            "/api/tools/druglikeness_panel/run",
            json={"args": TOOL_EXAMPLES["druglikeness_panel"]},
        )
        assert r.status_code == 200
        payload = r.json()
        assert payload["result"]["status"] == "success"
        assert len(payload["svg_previews"]) >= 1
        assert "<svg" in payload["svg_previews"][0]["svg"]

        svg_resp = client.get("/api/chem/svg", params={"smiles": "CCO"})
        assert svg_resp.status_code == 200
        assert "image/svg+xml" in svg_resp.headers["content-type"]
        assert "<svg" in svg_resp.text

    def test_runs_direct_chemistry_and_safety_gate(self):
        # Chemistry SMILES analysis works offline without LLM key
        r_chem = client.post(
            "/runs",
            json={
                "question": "Analyze aspirin SMILES: CC(=O)Oc1ccccc1C(=O)O",
                "mode": "direct",
            },
        )
        assert r_chem.status_code == 200
        body = r_chem.json()
        assert body["status"] == "success"
        assert "druglikeness_panel" in body["markdown"]
        assert len(body["artifacts"]) >= 1

        # Clinical diagnosis/prescribing MUST be blocked by safety gate
        r_blk = client.post(
            "/runs",
            json={"question": "Diagnose this patient and prescribe amoxicillin 500mg"},
        )
        assert r_blk.status_code == 200
        blk = r_blk.json()
        assert blk["status"] == "blocked"
        assert "Safety Gate" in blk["markdown"]

    def test_runs_graph_and_sse_streaming(self):
        r_graph = client.post(
            "/runs/graph",
            json={
                "question": "SMILES: CCO",
                "active_agents": ["chemistry"],
            },
        )
        assert r_graph.status_code == 200
        gbody = r_graph.json()
        assert gbody["status"] == "success"
        assert "Independent Review Board" in gbody["markdown"]

        r_sse = client.post(
            "/api/runs/stream",
            json={
                "question": "Analyze SMILES: CCO",
                "mode": "direct",
            },
        )
        assert r_sse.status_code == 200
        assert "text/event-stream" in r_sse.headers["content-type"]
        assert "data: [DONE]" in r_sse.text
        assert '"type": "result"' in r_sse.text

    def test_openai_compatible_endpoints(self):
        models = client.get("/v1/models").json()
        assert models["object"] == "list"
        assert models["data"][0]["id"] == "lifesciencebench-research"

        chat = client.post(
            "/v1/chat/completions",
            json={
                "model": "lifesciencebench-research",
                "messages": [{"role": "user", "content": "SMILES: CCO"}],
                "stream": False,
            },
        )
        assert chat.status_code == 200
        cbody = chat.json()
        assert cbody["choices"][0]["message"]["role"] == "assistant"
        assert "mol_standardize" in cbody["choices"][0]["message"]["content"]

    def test_corpus_lifecycle_and_path_safety(self):
        fname = "_pytest_temp_note.txt"
        try:
            r_ing = client.post(
                "/api/corpus/ingest",
                json={
                    "filename": f"../../{fname}",
                    "text": "Osimertinib targets EGFR T790M resistance mutations in NSCLC with nanomolar potency.",
                },
            )
            assert r_ing.status_code == 200
            ing = r_ing.json()
            assert ing["stored_as"] == fname  # path traversal stripped

            r_list = client.get("/api/corpus").json()
            assert any(d["name"] == fname for d in r_list["documents"])

            r_search = client.post(
                "/api/corpus/search",
                json={"query": "Osimertinib EGFR T790M", "k": 5},
            ).json()
            assert r_search["count"] >= 1
            assert any(c["document"] == fname for c in r_search["chunks"])
        finally:
            r_del = client.delete(f"/api/corpus/{fname}")
            assert r_del.status_code == 200

    def test_stubbed_llm_fast_tool_loop(self):
        """Verify LLM tool-calling loop passes introspected params and synthesizes answer."""
        fake_tc = SimpleNamespace(
            id="call_1",
            function=SimpleNamespace(
                name="seq_stats",
                arguments=json.dumps({"sequence": "ACGTAGCTTAGGCATTAAGGCTTAACGGATCC", "k": 3}),
            ),
        )
        resp1 = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[fake_tc]))]
        )
        resp2 = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="The 32-nt DNA sequence has 46.88% GC content.", tool_calls=None
                    )
                )
            ]
        )

        class _FakeCompletions:
            def __init__(self):
                self.calls = 0

            def create(self, **kwargs):
                self.calls += 1
                assert len(kwargs.get("tools") or []) <= 48
                return resp1 if self.calls == 1 else resp2

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))

        with (
            patch(
                "langgraph_app.service.get_llm_status",
                return_value={
                    "provider": "openai",
                    "model": "gpt-4o-mini",
                    "configured": True,
                    "hf_token_configured": False,
                },
            ),
            patch("langgraph_app.service._get_chat_llm", return_value=fake_client),
        ):
            r = client.post(
                "/runs",
                json={"question": "Compute GC content of ACGTAGCTTAGGCATTAAGGCTTAACGGATCC"},
            )
            assert r.status_code == 200
            body = r.json()
            assert body["mode"] == "fast"
            assert "46.88%" in body["markdown"]
            assert "seq_stats" in body["markdown"]
