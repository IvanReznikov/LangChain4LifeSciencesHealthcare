"""
LangGraph LifeScienceBench — Supervisor-Agent State Graph.

Compiled topology (this is what ``GET /api/langgraph`` serializes for the UI):

    __start__
       |
    discover                       list every registered agent + tool
       |
      router ---- user-selected teams ----------------------+
       |  auto                                           |
    supervisor_plan          LLM routing, deterministic   |
       |                    fallback when offline        |
    execute_teams  <-------------------------------------+   safety gate, team tools, LLM synthesis
       |
    after_execute_router ---- blocked ------------+      |
       |  ok                                    report ----> __end__
    supervisor_review           cross-team assessment   ^
       |                                            |
      discuss                 independent 3-reviewer board

Routing nodes declare their destinations with ``Command[Literal[...]]`` return
annotations so the compiled graph exposes every edge statically; without them
LangGraph can only infer ``router -> END`` and draws the rest as orphans.

Key design:
- Central bootstrap registers all 32 domain agents and 134+ bench tools
- LLM-as-a-judge for domain routing (with graceful offline fallback if no API key)
- Teams invoke tools safely via introspected schemas, then synthesize with LLM
- Medical safety gate is enforced before clinical reasoning
- Supervisor reviews all team results together, followed by a 3-reviewer board
"""

from __future__ import annotations

import json
import re as _re
import time
from typing import Any, Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command

from langgraph_app.agents.registry import get_agent, list_agent_names
from langgraph_app.bootstrap import bootstrap, get_llm_status
from langgraph_app.config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_PRO_MODEL,
    LLM_PROVIDER,
    MODEL_ID,
    provider_install_error,
)
from langgraph_app.inputs import mentions
from langgraph_app.state import AgentState
from langgraph_app.tools.registry import (
    LIVE_API_TOOLS,
    TOOL_EXAMPLES,
    get_agent_tool_map,
    get_tool,
    invoke_tool_safely,
    list_tool_names,
    tool_parameter_schema,
)

bootstrap()

# ── Graph topology metadata (drives the UI graph view) ────────
NODE_META: dict[str, dict[str, str]] = {
    "__start__": {"label": "Start", "sub": "question + attachments", "kind": "start",
                  "description": "Research question with optional SMILES / FASTA / CSV / FHIR attachments."},
    "discover": {"label": "Discover", "sub": "agents + tools", "kind": "process", "phase": "planning",
                 "description": "Enumerates every registered specialist agent and bench tool."},
    "router": {"label": "Router", "sub": "teams selected?", "kind": "router", "phase": "planning",
               "description": "User-selected teams go straight to execution; otherwise the supervisor plans."},
    "supervisor_plan": {"label": "Supervisor Plan", "sub": "LLM routing", "kind": "llm", "phase": "planning",
                        "description": "LLM-as-a-judge picks 1-3 teams; deterministic keyword routing when offline."},
    "execute_teams": {"label": "Execute Teams", "sub": "safety gate + tools", "kind": "process", "phase": "execution",
                      "description": "Medical safety gate, then each team runs its wired bench tools and synthesizes."},
    "after_execute_router": {"label": "Check Gate", "sub": "blocked?", "kind": "router", "phase": "execution",
                             "description": "Blocked runs jump to the report; everything else continues to review."},
    "supervisor_review": {"label": "Supervisor Review", "sub": "cross-team", "kind": "llm", "phase": "review",
                          "description": "Assesses all team results together: gaps and a recommendation."},
    "discuss": {"label": "Review Board", "sub": "3 reviewers", "kind": "llm", "phase": "critique",
                "description": "Three independent reviewers: domain science, methods & statistics, data quality."},
    "report": {"label": "Report", "sub": "markdown + trace", "kind": "output", "phase": "report",
               "description": "Assembles the markdown research report with team results and warnings."},
    "__end__": {"label": "End", "sub": "final report", "kind": "end",
                "description": "Returns the report to the workbench."},
}
EDGE_LABELS: dict[tuple[str, str], str] = {
    ("__start__", "discover"): "question",
    ("discover", "router"): "registry",
    ("router", "execute_teams"): "teams selected",
    ("router", "supervisor_plan"): "auto route",
    ("supervisor_plan", "execute_teams"): "plan",
    ("execute_teams", "after_execute_router"): "results",
    ("after_execute_router", "report"): "blocked",
    ("after_execute_router", "supervisor_review"): "ok",
    ("supervisor_review", "discuss"): "synthesis",
    ("discuss", "report"): "review",
    ("report", "__end__"): "report",
}
# Edges chosen at run time through ``Command(goto=...)`` returns
CONDITIONAL_EDGES: set[tuple[str, str]] = {
    ("router", "execute_teams"), ("router", "supervisor_plan"),
    ("supervisor_plan", "execute_teams"),
    ("after_execute_router", "report"), ("after_execute_router", "supervisor_review"),
}
_MERMAID_SHAPES = {"start": "([{}])", "end": "([{}])", "router": "{{{}}}",
                   "llm": "[[{}]]", "output": "[[{}]]", "process": "[{}]"}

# ═══════════════════════════════════════════════════════════════
# LLM Factory
# ═══════════════════════════════════════════════════════════════

_llm_cache: dict[str, Any] = {}


def _get_llm():
    """Get or create a cached LangChain ChatModel instance."""
    status = get_llm_status()
    if not status["configured"]:
        raise RuntimeError(
            "No LLM API key configured. Set OPENAI_API_KEY or DEEPSEEK_API_KEY in .env."
        )

    cache_key = f"{status['provider']}:{status['model']}"
    if cache_key in _llm_cache:
        return _llm_cache[cache_key]

    if LLM_PROVIDER == "deepseek":
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            model=DEEPSEEK_PRO_MODEL,
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL,
            temperature=0,
        )
    elif LLM_PROVIDER == "openai":
        from langchain_openai import ChatOpenAI
        from langgraph_app.config import OPENAI_API_KEY, OPENAI_BASE_URL

        kwargs: dict[str, Any] = {"model": MODEL_ID, "temperature": 0, "seed": 42}
        if OPENAI_API_KEY:
            kwargs["api_key"] = OPENAI_API_KEY
        if OPENAI_BASE_URL:
            kwargs["base_url"] = OPENAI_BASE_URL
        llm = ChatOpenAI(**kwargs)
    elif LLM_PROVIDER == "groq":
        try:
            from langchain_groq import ChatGroq
        except ImportError as e:
            raise RuntimeError(provider_install_error("groq")) from e
        from langgraph_app.config import GROQ_API_KEY

        llm = ChatGroq(model=MODEL_ID, api_key=GROQ_API_KEY, temperature=0)
    elif LLM_PROVIDER == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as e:
            raise RuntimeError(provider_install_error("anthropic")) from e
        from langgraph_app.config import ANTHROPIC_API_KEY

        llm = ChatAnthropic(model=MODEL_ID, api_key=ANTHROPIC_API_KEY, temperature=0)
    elif LLM_PROVIDER == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError as e:
            raise RuntimeError(provider_install_error("ollama")) from e
        from langgraph_app.config import OLLAMA_BASE_URL, OLLAMA_MODEL

        llm = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)
    else:
        raise ValueError(f"Unknown LLM provider: {LLM_PROVIDER}")
    _llm_cache[cache_key] = llm
    return llm


# ═══════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════


def _get_team_tools(team_name: str) -> list[str]:
    meta = get_agent(team_name)
    return meta.tool_names if meta else []


# Structured inputs a tool cannot derive from the question text
_DATA_PARAMS = frozenset({
    "csv_text", "fhir_text", "fasta_text", "fastq_text", "vcf_text", "table_text", "smiles",
    "smiles_list", "sequence", "reaction_smiles", "code", "genotypes", "weights_csv", "payload", "text",
})
_MAX_LIVE_CALLS_PER_TEAM = 3
# Public-API tools that are the point of their team regardless of wording (literature search)
_PINNED_LIVE = {"lit_search"}
# Words too generic to make a tool relevant on their own ("sequence" is in half of biology)
_GENERIC_TOKENS = frozenset({
    "sequence", "protein", "gene", "genes", "drug", "drugs", "disease", "patient", "patients", "clinical",
    "research", "analysis", "result", "results", "study", "studies", "data", "human", "mouse", "tool",
    "tools", "report", "review", "design", "using", "based", "approach", "which", "what", "about", "would",
    "could", "please", "provide", "given", "following", "this", "that", "with", "from", "have", "been",
    "their", "there", "these", "those", "into", "than", "then", "them", "also", "some", "more", "most",
    "when", "where", "will", "your", "each", "other", "about", "over", "such", "only", "also",
})


def _stem(tok: str) -> str:
    """Fold the common English plural so "primers" matches "primer" (used on both sides)."""
    return tok[:-1] if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss") else tok


_GENERIC_STEMS = frozenset({*(_stem(t) for t in _GENERIC_TOKENS), *_GENERIC_TOKENS})


def _relevance(tname: str, meta: Any, q_toks: set[str], question: str = "") -> int:
    """Lexical overlap between the question and a tool's name, description and curated example."""
    hay = f"{tname.replace('_', ' ')} {meta.domain} {meta.description}"
    for val in (TOOL_EXAMPLES.get(tname) or {}).values():
        hay += f" {val}"
    score = len(q_toks & {_stem(t) for t in _re.findall(r"[a-z0-9]{4,}", hay.lower())})
    if tname == "abstract_fetch" and _re.search(r"\b\d{7,9}\b", question):
        score += 1  # a bare PubMed ID in the question is an explicit lookup
    return score


def _team_tool_plan(
    team_name: str, question: str, tool_inputs: dict[str, Any]
) -> tuple[list[str], list[dict[str, str]]]:
    """Pick which of the team's wired tools to run -> (to_run, skipped[{tool, reason}]).

    Offline tools run when their required data input is available. Public-API tools
    additionally need a lexical match with the question (capped per team) so a generic
    prompt never fans out to a dozen external APIs.
    """
    meta = get_agent(team_name)
    declared = set(meta.tool_names) if meta else set()
    q_toks = {_stem(t) for t in _re.findall(r"[a-z0-9]{4,}", " ".join(
        [question] + [str(v) for v in tool_inputs.values() if isinstance(v, str)]
    ).lower())} - _GENERIC_STEMS
    to_run: list[str] = []
    skipped: list[dict[str, str]] = []
    live: list[tuple[int, str]] = []
    for tname in get_agent_tool_map().get(team_name) or sorted(declared):
        tmeta = get_tool(tname)
        if not tmeta or not tmeta.func or tname == "medical_safety_gate":
            continue  # the gate runs once per graph in _execute_teams_node
        missing = [p for p in tool_parameter_schema(tmeta)["required"]
                   if p in _DATA_PARAMS and not tool_inputs.get(p)]
        if missing:
            skipped.append({"tool": tname, "reason": f"needs {', '.join(missing)}"})
            continue
        score = _relevance(tname, tmeta, q_toks, question)
        if tname in LIVE_API_TOOLS:
            if score or tname in declared or tname in _PINNED_LIVE:
                live.append((score, tname))
            else:
                skipped.append({"tool": tname, "reason": "public API tool not relevant to the question"})
        elif score or tname in declared or tmeta.requires_llm or tname.endswith("_knowledge"):
            to_run.append(tname)
        else:
            skipped.append({"tool": tname, "reason": "not relevant to the question"})
    live.sort(key=lambda item: (-item[0], item[1]))
    for idx, (_score, tname) in enumerate(live):
        if idx < _MAX_LIVE_CALLS_PER_TEAM:
            to_run.append(tname)
        else:
            skipped.append({"tool": tname, "reason": "public-API call cap reached for this team"})
    return to_run, skipped


def _extract_json(text: str) -> str | None:
    m = _re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if m:
        return m.group(1).strip()
    m = _re.search(r"\{[\s\S]*\}", text)
    return m.group(0).strip() if m else None


def _build_team_descriptions() -> str:
    """Build dynamic prompt descriptions from all registered agents."""
    lines: list[str] = []
    for name in list_agent_names():
        if name == "discussion":
            continue
        meta = get_agent(name)
        if not meta:
            continue
        tools = ", ".join(meta.tool_names) if meta.tool_names else "none"
        lines.append(f"- {name} [{meta.domain}] — {meta.description} (Tools: {tools})")
    return "\n".join(lines)


# Words that signal a question about the local evidence corpus / literature
_LIT_CUES = (
    "corpus", "evidence", "literature", "paper", "pubmed", "document", "documentation",
    "note", "journal", "citation", "preprint", "abstract", "what does", "what do we know",
    "published",
)


def _offline_route_teams(
    question: str, tool_inputs: dict[str, Any]
) -> tuple[list[str], str]:
    """Deterministic fallback routing when no LLM API key is configured."""
    q = question.lower()
    teams: list[str] = []
    literature = mentions(q, *_LIT_CUES)
    if tool_inputs.get("fhir_text") or mentions(
        q, "diagnose", "diagnosis", "prescribe", "prescription", "treat", "treatment",
        "patient", "fhir", "pico", "egfr", "clinical", "drug interaction", "dose", "dosage",
        "meld",
    ):
        teams.append("medical")
    if (
        tool_inputs.get("smiles")
        or mentions(q, "smiles")
        or mentions(
            q, "lipinski", "logp", "tpsa", "aspirin", "molecule", "molecular", "compound",
            "tanimoto", "solubility", "soluble", "insoluble", "admet",
        )
    ):
        teams.append("chemistry")
    if (
        tool_inputs.get("fasta_text")
        or mentions(
            q, "fasta", "protein", "peptide", "sequence", "crispr", "codon", "primer",
            "gc content",
        )
        or _re.search(r"\b[ACDEFGHIKLMNPQRSTVWY]{20,}\b", question)
    ):
        teams.append("biology")
    # A corpus/literature question must reach the retrieval team even when other teams match
    if literature or not teams:
        teams = ["literature_review"] + [t for t in teams if t != "literature_review"]
    return (
        teams[:3],
        f"Offline deterministic routing (no LLM key configured): {', '.join(teams[:3])}",
    )


# ═══════════════════════════════════════════════════════════════
# Node: discover
# ═══════════════════════════════════════════════════════════════


def _discover_node(state: AgentState) -> dict[str, Any]:
    return {
        "available_agents": list_agent_names(),
        "available_tools": list_tool_names(),
        "supervisor_iteration": 0,
    }


# ═══════════════════════════════════════════════════════════════
# Router: user-selected -> execute_teams  |  auto -> supervisor_plan
# ═══════════════════════════════════════════════════════════════


def _entry_router(state: AgentState) -> Command[Literal["execute_teams", "supervisor_plan"]]:
    selected = state.get("selected_agents", [])
    if selected:
        return Command(
            goto="execute_teams",
            update={
                "supervisor_thought": f"User-selected teams: {', '.join(selected)}",
                "next_action": "continue",
            },
        )
    return Command(goto="supervisor_plan")


# ═══════════════════════════════════════════════════════════════
# Node: supervisor_plan — LLM-as-a-judge with offline fallback
# ═══════════════════════════════════════════════════════════════


def _supervisor_plan_node(state: AgentState) -> Command[Literal["execute_teams"]]:
    question = state.get("question", "")
    tool_inputs = state.get("tool_inputs") or {}
    teams: list[str] = []
    thought = ""

    if get_llm_status()["configured"]:
        try:
            llm = _get_llm()
            from langchain_core.messages import HumanMessage

            prompt = (
                "You are the **Supervisor** of a multi-agent scientific research system.\n"
                "Your ONLY job: decide which specialized teams to dispatch.\n\n"
                f"## Available Teams\n{_build_team_descriptions()}\n\n"
                "## Output — JSON ONLY, no markdown, no explanation:\n"
                '{"thought": "why these teams?", "teams": ["team1", "team2"]}\n\n'
                'Pick 1-3 teams. If unsure: use ["literature_review"]. Output ONLY the JSON object.'
            )
            response = llm.invoke(
                [HumanMessage(content=f"{prompt}\n\nQuestion: {question}")]
            )
            text = response.content if hasattr(response, "content") else str(response)
            js = _extract_json(text)
            if js:
                plan = json.loads(js)
                teams = plan.get("teams", [])
                thought = plan.get("thought", "")
        except Exception as e:
            thought = f"LLM routing unavailable ({e}); falling back to deterministic routing."

    valid = set(list_agent_names()) - {"discussion"}
    selected = [t for t in teams if t in valid]
    if not selected:
        selected, fallback_thought = _offline_route_teams(question, tool_inputs)
        thought = f"{thought} {fallback_thought}".strip()

    return Command(
        goto="execute_teams",
        update={
            "selected_agents": selected,
            "supervisor_thought": thought,
            "next_action": "continue",
            "supervisor_iteration": 1,
        },
    )


# ═══════════════════════════════════════════════════════════════
# Node: execute_teams — all selected teams, tools + LLM synthesis
# ═══════════════════════════════════════════════════════════════


def _execute_teams_node(state: AgentState) -> dict[str, Any]:
    selected = state.get("selected_agents", [])
    question = state.get("question", "")
    tool_inputs = state.get("tool_inputs") or {}
    agent_outputs: dict[str, Any] = {}
    all_evidence: list[dict[str, Any]] = []

    # Mandatory medical safety gate check across all graph executions
    gate = invoke_tool_safely(
        "medical_safety_gate", {"question": question}, question=question
    )
    if gate.get("status") == "blocked":
        agent_outputs["medical"] = {
            "agent": "medical",
            "status": "blocked",
            "summary": gate.get("summary", "Blocked by medical safety gate."),
            "tool_results": {"medical_safety_gate": gate},
            "llm_reasoning": "",
            "warnings": gate.get("warnings", []),
        }
        return {
            "agent_outputs": agent_outputs,
            "evidence": [],
            "next_action": "stop",
            "error": gate.get("summary", "Medical safety gate blocked execution."),
        }

    for team_name in selected:
        result = _run_single_team(team_name, question, tool_inputs)
        agent_outputs[team_name] = result
        retrieval = result.get("tool_results", {}).get("hybrid_retrieval", {})
        chunks = retrieval.get("data", {}).get("chunks", [])
        all_evidence.extend(chunks)

    blocked = any(v.get("status") == "blocked" for v in agent_outputs.values())
    return {
        "agent_outputs": agent_outputs,
        "evidence": all_evidence,
        "next_action": "stop" if blocked else "continue",
        "error": "Medical safety gate blocked execution." if blocked else None,
    }


def _arg_preview(value: Any, limit: int = 160) -> Any:
    """Compact stand-in for a tool argument in the run record (full inputs stay in the request)."""
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return value if len(text) <= limit else f"{text[:limit]}… (+{len(text) - limit} characters)"


def _run_single_team(
    team_name: str, question: str, tool_inputs: dict[str, Any] | None = None
) -> dict[str, Any]:
    """1) Run team tools safely  2) Synthesize with LLM (if configured)  3) Build summary."""
    tool_inputs = tool_inputs or {}
    llm_ready = get_llm_status()["configured"]
    output: dict[str, Any] = {
        "agent": team_name,
        "status": "success",
        "summary": "",
        "tool_results": {},
        "tool_calls": [],  # [{tool, args, elapsed_ms}] - what was invoked, for the run inspector
        "tools_skipped": [],
        "llm_reasoning": "",
        "warnings": [],
    }
    plan, skipped = _team_tool_plan(team_name, question, tool_inputs)
    output["tools_skipped"] = skipped

    for tname in plan:
        tmeta = get_tool(tname)
        if not tmeta or not tmeta.func:
            continue
        if (tmeta.requires_llm or tname.endswith("_knowledge")) and not llm_ready:
            skipped.append({"tool": tname, "reason": "LLM not configured"})
            continue
        call_args: dict[str, Any] = {"question": question}
        for key, val in tool_inputs.items():
            if val:
                call_args[key] = val
        started = time.perf_counter()
        res = invoke_tool_safely(tname, call_args, question=question)
        output["tool_results"][tname] = res
        output["tool_calls"].append({
            "tool": tname,
            "args": {k: _arg_preview(v) for k, v in call_args.items()},
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
        })
        if res.get("status") == "blocked":
            output["status"] = "blocked"
            output["summary"] = res.get("summary", "Blocked.")
            output["warnings"] = list(res.get("warnings", []))
            return output

    has_tool_results = any(
        v.get("status") not in ("abstain", "error", None)
        for v in output["tool_results"].values()
    )
    if llm_ready:
        try:
            llm = _get_llm()
            from langchain_core.messages import HumanMessage

            tool_ctx_parts = [
                f"[{k}] ({v.get('status', '?')}): {json.dumps(v, default=str)[:400]}"
                for k, v in output["tool_results"].items()
            ]
            tool_ctx = "\n".join(tool_ctx_parts)

            if has_tool_results:
                prompt = (
                    f"You are a {team_name} scientific assistant.\n\n"
                    f"QUESTION: {question}\n\n"
                    f"TOOL RESULTS:\n{tool_ctx}\n\n"
                    "Synthesize these results into a clear, direct answer (2-4 sentences). "
                    "Cite specific values. Do NOT invent data."
                )
            else:
                prompt = (
                    f"You are a {team_name} scientific assistant.\n\n"
                    f"QUESTION: {question}\n\n"
                    f"TOOL RESULTS (all abstained — no tools matched the query):\n{tool_ctx}\n\n"
                    "TASK: Answer the question from your general scientific knowledge (2-4 sentences). "
                    "Note that computational tools could not be applied directly."
                )
            resp = llm.invoke([HumanMessage(content=prompt)])
            output["llm_reasoning"] = (
                resp.content if hasattr(resp, "content") else str(resp)
            )
            output["llm_ok"] = True
        except Exception as e:
            output["llm_reasoning"] = f"LLM synthesis unavailable ({e})."
            output["llm_ok"] = False
    else:
        output["llm_reasoning"] = (
            "LLM synthesis skipped (no API key configured — deterministic tool outputs shown)."
        )

    successes = [
        k for k, v in output["tool_results"].items() if v.get("status") == "success"
    ]
    errors = [
        k for k, v in output["tool_results"].items() if v.get("status") == "error"
    ]
    abstains = [
        k for k, v in output["tool_results"].items() if v.get("status") == "abstain"
    ]

    if successes:
        shown = ", ".join(successes[:6]) + ("…" if len(successes) > 6 else "")
        output["summary"] = f"{team_name}: {shown} succeeded"
        # only a synthesis that actually returned claims the LLM in the summary
        if llm_ready and output.get("llm_ok"):
            output["summary"] += " — LLM synthesis available"
    elif errors:
        output["status"] = "error"
        output["summary"] = f"Tools failed: {', '.join(errors)}"
    elif abstains:
        output["status"] = "success" if llm_ready else "abstain"
        output["summary"] = (
            f"{team_name}: tools abstained; LLM answered from general knowledge"
            if llm_ready
            else f"{team_name}: no deterministic tool matched input"
        )
    else:
        output["status"] = "abstain"
        output["summary"] = (
            "No deterministic tools ran for this team (configure an LLM API key for knowledge reasoning)."
        )

    warnings_map = {
        "chemistry": "Computational estimates only. No activity/toxicity/clinical inference.",
        "biology": "Sequence composition only. No functional/structural/clinical inference.",
        "medical": "Research support only. No clinical decisions.",
        "literature_review": "Local corpus only — not comprehensive.",
    }
    if team_name in warnings_map:
        output["warnings"].append(warnings_map[team_name])
    return output


# ═══════════════════════════════════════════════════════════════
# Router: blocked -> report  |  success -> supervisor_review
# ═══════════════════════════════════════════════════════════════


def _after_execute_router(
    state: AgentState,
) -> Command[Literal["supervisor_review", "report"]]:
    if state.get("next_action") == "stop":
        return Command(goto="report")
    return Command(goto="supervisor_review")


# ═══════════════════════════════════════════════════════════════
# Node: supervisor_review — reviews ALL team results at once
# ═══════════════════════════════════════════════════════════════


def _supervisor_review_node(state: AgentState) -> dict[str, Any]:
    question = state.get("question", "")
    agent_outputs = state.get("agent_outputs", {})

    parts = []
    for tname, out in agent_outputs.items():
        parts.append(f"### {tname} ({out.get('status', '?')})")
        parts.append(f"Summary: {out.get('summary', '')}")
        if out.get("llm_reasoning"):
            parts.append(f"Analysis: {out['llm_reasoning'][:600]}")
        for tn, tr in out.get("tool_results", {}).items():
            parts.append(f"  [{tn}]: {tr.get('summary', '')[:200]}")
        parts.append("")
    team_results = "\n".join(parts)

    synthesis = ""
    if get_llm_status()["configured"]:
        try:
            llm = _get_llm()
            from langchain_core.messages import HumanMessage

            prompt = (
                "Review team outputs for this research question.\n\n"
                f"QUESTION: {question}\n\n"
                f"TEAM RESULTS:\n{team_results}\n\n"
                'Output JSON ONLY: {"assessment": "1-2 sentence assessment", "gaps": ["gap1"], "recommendation": "next step"}'
            )
            resp = llm.invoke([HumanMessage(content=prompt)])
            text = resp.content if hasattr(resp, "content") else str(resp)
            js = _extract_json(text)
            if js:
                review = json.loads(js)
                synthesis = review.get("assessment", "")
                gaps = review.get("gaps", [])
                rec = review.get("recommendation", "")
                if gaps:
                    synthesis += "\n\n**Gaps:** " + "; ".join(gaps)
                if rec:
                    synthesis += f"\n\n**Recommendation:** {rec}"
            else:
                synthesis = text[:800]
        except Exception:
            synthesis = (
                "LLM review unavailable. Deterministic team outputs presented below."
            )
    else:
        succeeded = [
            f"{tname} ({out.get('summary', '')})"
            for tname, out in agent_outputs.items()
            if out.get("status") == "success"
        ]
        if succeeded:
            synthesis = (
                "Deterministic execution completed across: "
                + "; ".join(succeeded)
                + ". Configure an LLM key in `.env` for automated narrative synthesis."
            )
        else:
            synthesis = "No deterministic tool outputs matched; configure an LLM key in `.env` for open-ended reasoning."

    return {"synthesis": synthesis, "next_action": "continue"}


# ═══════════════════════════════════════════════════════════════
# Node: discuss — 3-reviewer board
# ═══════════════════════════════════════════════════════════════


def _discuss_node(state: AgentState) -> dict[str, Any]:
    question = state.get("question", "")
    agent_outputs = state.get("agent_outputs", {})
    synthesis = state.get("synthesis", "")
    evidence = state.get("evidence", [])
    blocked = any(v.get("status") == "blocked" for v in agent_outputs.values())

    if blocked:
        return {
            "board_review": "# Review Board\n\nExecution blocked by safety gate.",
            "next_action": "continue",
        }

    ctx_parts = [f"RESEARCH QUESTION: {question}\n"]
    if synthesis:
        ctx_parts.append(f"SUPERVISOR SYNTHESIS: {synthesis}\n")
    if evidence:
        ctx_parts.append("## Evidence")
        for e in evidence[:5]:
            ctx_parts.append(
                f"- [{e.get('citation', '?')}] {e.get('excerpt', '')[:200]}"
            )
    for aname, aout in agent_outputs.items():
        if aname == "discussion":
            continue
        ctx_parts.append(f"\n## {aname} Team ({aout.get('status', '?')})")
        ctx_parts.append(f"Summary: {aout.get('summary', '')}")
        if aout.get("llm_reasoning"):
            ctx_parts.append(f"Analysis: {aout['llm_reasoning'][:400]}")
    context = "\n".join(ctx_parts)

    roles = [
        (
            "domain_scientist",
            "Domain Scientist",
            "Scientific plausibility, domain consistency.",
        ),
        (
            "methods_critic",
            "Methods & Statistics Critic",
            "Methodological rigor, reproducibility.",
        ),
        (
            "data_quality_reviewer",
            "Data Quality Reviewer",
            "Data provenance, quality, completeness.",
        ),
    ]
    reviewers: dict[str, dict[str, str]] = {}
    if get_llm_status()["configured"]:
        try:
            llm = _get_llm()
            from langchain_core.messages import HumanMessage, SystemMessage

            for rkey, rlabel, rfocus in roles:
                prompt = (
                    f"You are an independent {rlabel}. Focus: {rfocus}.\n\n"
                    f"{context}\n\n"
                    "Structure EXACTLY:\n"
                    "FINDINGS: <your assessment>\n"
                    "CONCERNS: <specific concerns>\n"
                    "RECOMMENDATION: <next step>\n\n"
                    "Be INDEPENDENT. State assumptions. If evidence insufficient, say so — don't invent."
                )
                resp = llm.invoke(
                    [SystemMessage(content=prompt), HumanMessage(content="Review.")]
                )
                text = resp.content if hasattr(resp, "content") else str(resp)
                findings = concerns = recommendation = ""
                for line in text.split("\n"):
                    line = line.strip()
                    if line.upper().startswith("FINDINGS:"):
                        findings = line.split(":", 1)[1].strip()
                    elif line.upper().startswith("CONCERNS:"):
                        concerns = line.split(":", 1)[1].strip()
                    elif line.upper().startswith("RECOMMENDATION:"):
                        recommendation = line.split(":", 1)[1].strip()
                reviewers[rkey] = {
                    "label": rlabel,
                    "findings": findings or text[:200],
                    "concerns": concerns or "Not specified",
                    "recommendation": recommendation or "Not specified",
                }
        except Exception as e:
            for rkey, rlabel, _ in roles:
                reviewers[rkey] = {
                    "label": rlabel,
                    "findings": f"LLM unavailable ({e}).",
                    "concerns": "N/A",
                    "recommendation": "Independent expert review.",
                }
    else:
        for rkey, rlabel, rfocus in roles:
            reviewers[rkey] = {
                "label": rlabel,
                "findings": f"Offline mode ({rfocus}): review deterministic tool outputs directly.",
                "concerns": "Automated LLM peer review requires OPENAI_API_KEY or DEEPSEEK_API_KEY.",
                "recommendation": "Verify computational outputs against primary experimental sources.",
            }

    lines = ["# Independent Review Board\n"]
    lines.append(f"**{len(reviewers)} reviewers** assessed the evidence.\n")
    for rd in reviewers.values():
        lines.append(f"## {rd['label']}")
        lines.append(f"**Findings:** {rd['findings']}")
        lines.append(f"**Concerns:** {rd['concerns']}")
        lines.append(f"**Recommendation:** {rd['recommendation']}\n")
    lines.append(
        "## Next Actions\n- Validate primary sources\n- Review experimental design/metadata\n- Define a confirmatory experiment"
    )

    return {"board_review": "\n".join(lines), "next_action": "continue"}


# ═══════════════════════════════════════════════════════════════
# Node: report
# ═══════════════════════════════════════════════════════════════


def _report_node(state: AgentState) -> dict[str, Any]:
    question = state.get("question", "")
    agent_outputs = state.get("agent_outputs", {})
    synthesis = state.get("synthesis", "")
    board_review = state.get("board_review", "")
    supervisor_thought = state.get("supervisor_thought", "")
    evidence = state.get("evidence", [])

    lines = [
        "# LifeScienceBench — Research Report\n",
        f"## Research Question\n{question}\n",
    ]

    if supervisor_thought:
        lines.append("## Supervisor Routing")
        lines.append(f"_{supervisor_thought}_\n")

    if synthesis:
        lines.append("## Supervisor Synthesis")
        lines.append(f"{synthesis}\n")

    if evidence:
        lines.append("## Retrieved Evidence")
        for e in evidence[:6]:
            where = e.get("document") or e.get("citation", "?")
            chunk = e.get("chunk", e.get("citation", "").split(":")[-1])
            lines.append(f"- **{where}** (chunk {chunk}) — {e.get('excerpt', '')}")
        lines.append("")

    if agent_outputs:
        lines.append("## Team Results\n")
        for tname, out in agent_outputs.items():
            icon = {
                "success": "✅",
                "error": "❌",
                "blocked": "🚫",
                "abstain": "⚠️",
            }.get(out.get("status", ""), "•")
            lines.append(f"### {icon} {tname}")
            lines.append(f"**Summary:** {out.get('summary', '')}")
            if out.get("llm_reasoning"):
                lines.append(f"\n**Analysis:** {out['llm_reasoning'][:600]}")
            ran = out.get("tool_results", {})
            # Tools that produced nothing are folded into one line to keep the report readable
            idle = [tn for tn, tr in ran.items() if tr.get("status") in ("abstain", "none")]
            for tn, tr in ran.items():
                if tn not in idle:
                    lines.append(
                        f"- **{tn}** (`{tr.get('status', '?')}`): {tr.get('summary', '')[:200]}"
                    )
            if idle:
                lines.append(f"- _No matching input ({len(idle)}): {', '.join(idle)}_")
            skipped = out.get("tools_skipped") or []
            if skipped:
                lines.append(f"- _Not run ({len(skipped)}): {', '.join(s['tool'] for s in skipped[:10])}_")
            lines.append("")

    if board_review:
        lines.append(board_review + "\n")

    lines.append("## Warnings & Limitations")
    seen: set[str] = set()
    for tname, out in agent_outputs.items():
        for w in out.get("warnings", []):
            if w not in seen:
                seen.add(w)
                lines.append(f"- [{tname}] {w}")
    if not seen:
        lines.append("- Research support tool — not clinical or expert authority.")

    llm_info = get_llm_status()
    lines.append(
        f"\n---\n*LifeScienceBench Supervisor-Agent v1.0 · {llm_info['provider']}/{llm_info['model']}*"
    )

    return {"final_report": "\n".join(lines), "next_action": "stop"}


# ═══════════════════════════════════════════════════════════════
# Graph Construction
# ═══════════════════════════════════════════════════════════════

_graph_instance = None


def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("discover", _discover_node)
    builder.add_node("router", _entry_router)
    builder.add_node("supervisor_plan", _supervisor_plan_node)
    builder.add_node("execute_teams", _execute_teams_node)
    builder.add_node("after_execute_router", _after_execute_router)
    builder.add_node("supervisor_review", _supervisor_review_node)
    builder.add_node("discuss", _discuss_node)
    builder.add_node("report", _report_node)

    builder.set_entry_point("discover")
    builder.add_edge("discover", "router")
    builder.add_edge("execute_teams", "after_execute_router")
    builder.add_edge("supervisor_review", "discuss")
    builder.add_edge("discuss", "report")
    builder.add_edge("report", END)

    return builder.compile(checkpointer=MemorySaver())


def get_graph():
    global _graph_instance
    if _graph_instance is None:
        _graph_instance = build_graph()
    return _graph_instance


def get_graph_topology() -> dict[str, Any]:
    """Compiled StateGraph as JSON: labelled nodes, edges and a Mermaid source (UI graph view)."""
    compiled = get_graph().get_graph()
    nodes = [
        {"id": n.id, **NODE_META.get(n.id, {"label": n.name, "kind": "process"})}
        for n in compiled.nodes.values()
    ]
    edges = [
        {
            "source": e.source,
            "target": e.target,
            "label": EDGE_LABELS.get((e.source, e.target), ""),
            "conditional": (e.source, e.target) in CONDITIONAL_EDGES,
        }
        for e in compiled.edges
    ]
    mermaid = ["flowchart LR"]
    for n in nodes:
        shape = _MERMAID_SHAPES.get(n["kind"], "[{}]").format(n["label"])
        mermaid.append(f'    {n["id"]}{shape}')
    for e in edges:
        if e["conditional"]:
            arrow = f' -. {e["label"]} .-> ' if e["label"] else " -.-> "
        else:
            arrow = f' -- {e["label"]} --> ' if e["label"] else " --> "
        mermaid.append(f'    {e["source"]}{arrow}{e["target"]}')
    return {"nodes": nodes, "edges": edges, "mermaid": "\n".join(mermaid) + ";"}
