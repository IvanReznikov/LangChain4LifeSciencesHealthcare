"""
LangGraph LifeScienceBench — FastAPI Research Service & Browser Workbench
=========================================================================
Production-grade agentic backend for life sciences and healthcare researchers.

Serves:
  GET  /                         — Built-in LifeScienceBench Research Workbench UI
  GET  /graph                    — Theme-aware view of the compiled LangGraph StateGraph
  GET  /api/langgraph            — StateGraph topology JSON + Mermaid + SVG (highlights last run)
  GET  /api/langgraph.svg        — Standalone StateGraph image (theme=light|dark)
  GET  /health, /api/health      — Health check, provider status & environment diagnostics
  GET  /overview                 — Architecture & registry overview JSON
  GET  /api/agents               — All 32 domain agents grouped by research team
  GET  /api/tools                — Full introspected catalog of all 134+ bench tools
  POST /api/tools/{name}/run     — Direct typed execution of any bench tool
  GET  /api/chem/svg             — RDKit 2D molecular structure SVG renderer (theme=light|dark)
  GET  /api/corpus               — List local RAG evidence corpus documents
  POST /api/corpus/ingest        — Ingest a document into the local evidence corpus
  POST /api/corpus/search        — Hybrid TF-IDF + char n-gram retrieval over corpus
  DELETE /api/corpus/{filename}  — Remove a document from the local corpus
  GET  /api/runs/recent          — Recent provenance run manifests
  POST /runs                     — Fast ReAct tool-calling / multi-agent / direct research
  POST /runs/full                — Deep 3-round peer-reviewed multi-agent analysis
  POST /runs/graph               — Full LangGraph StateGraph + 3-reviewer board
  POST /api/runs/stream          — Live Server-Sent Events (SSE) streaming run endpoint
  POST /v1/chat/completions      — OpenAI-compatible chat endpoint (Open WebUI ready)
  GET  /v1/models                — OpenAI-compatible model discovery endpoint

Start:
    python -m langgraph_app.service            # http://127.0.0.1:8010

Configuration (environment variables):
    LSB_HOST, LSB_PORT   Bind address (default 127.0.0.1:8010), e.g. LSB_PORT=8015
    LSB_LIVE_LLM=1       Test-suite opt-in that keeps real LLM keys visible to tests
    LLM provider keys    DEEPSEEK_API_KEY / OPENAI_API_KEY (see langgraph_app.config); without a
                         key the service runs deterministic offline tools only
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import os
import re
import sys
import threading
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from html import escape as _h
from pathlib import Path
from typing import Any
from uuid import uuid4

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from langgraph_app.agents.registry import get_agent, list_agent_names
from langgraph_app.bootstrap import (
    bootstrap,
    get_environment_diagnostics,
    get_llm_status,
)
from langgraph_app.config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_PRO_MODEL,
    LLM_PROVIDER,
    MODEL_ID,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
)
from langgraph_app.graph_view import GRAPH_SVG_CSS, render_svg as render_graph_svg
from langgraph_app.inputs import (
    detect_tool_inputs,
    extract_sequences as _extract_sequences,
    extract_valid_smiles as _extract_valid_smiles,
    mentions,
)
from langgraph_app.tools._bench_vendor import (
    delete_corpus_document,
    ingest as corpus_ingest_file,
    list_corpus_documents,
    parse as corpus_parse_file,
    passage_text,
    passage_weights,
    retrieve_hybrid,
)
from langgraph_app.tools.registry import (
    build_openai_tool_defs,
    get_agent_knowledge_tool,
    get_agent_tool_map,
    get_tool,
    get_tool_catalog,
    get_tools_by_domain,
    invoke_tool_safely,
    list_tool_names,
)

bootstrap()

APP_RELEASE = "1.0.0-langgraph"
WEB_DIR = Path(__file__).resolve().parent / "web"

app = FastAPI(
    title="LifeScienceBench Agentic Research Platform",
    version=APP_RELEASE,
    description=(
        "Multi-agent LangGraph platform with 32 specialist agents and 134+ computational, "
        "bioinformatics, cheminformatics, clinical, and literature research tools."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

# Dynamic mapping covering all 32 agents -> all relevant bench tools
AGENT_TOOL_MAP: dict[str, list[str]] = get_agent_tool_map()

# Bounded in-memory provenance ledger (most recent 30 runs)
_RECENT_RUNS: deque[dict[str, Any]] = deque(maxlen=30)
# Run workers append from other threads while request handlers iterate: a deque raises
# RuntimeError if it changes mid-iteration, so every access goes through the lock.
_RECENT_RUNS_LOCK = threading.Lock()


def _recent_runs() -> list[dict[str, Any]]:
    """Consistent snapshot of the provenance ledger, newest first."""
    with _RECENT_RUNS_LOCK:
        return list(_RECENT_RUNS)

# Team grouping metadata for the workbench & API
TEAM_METADATA: list[dict[str, Any]] = [
    {
        "id": "core",
        "label": "Core Sciences",
        "agents": [
            "chemistry",
            "biology",
            "drug_discovery",
            "bioinformatics",
            "medical",
            "statistics_advisor",
        ],
    },
    {
        "id": "literature",
        "label": "Literature & Evidence",
        "agents": [
            "literature_review",
            "deep_research",
            "paper_summarizer",
            "evidence_synthesizer",
            "contradiction_finder",
            "citation_explorer",
            "journal_club",
            "research_gap_finder",
        ],
    },
    {
        "id": "clinical",
        "label": "Clinical, Regulatory & Safety",
        "agents": [
            "clinical_trial_analyst",
            "regulatory_advisor",
            "safety_reviewer",
        ],
    },
    {
        "id": "experiment",
        "label": "Experiment & Protocol",
        "agents": [
            "hypothesis_generator",
            "experiment_designer",
            "protocol_optimizer",
            "troubleshooting",
        ],
    },
    {
        "id": "review",
        "label": "Peer Review & Strategy",
        "agents": [
            "peer_reviewer",
            "grant_reviewer",
            "research_planner",
            "discussion",
        ],
    },
    {
        "id": "ip",
        "label": "IP & Competitive Intel",
        "agents": ["patent_search", "competitive_intelligence"],
    },
    {
        "id": "communication",
        "label": "Writing & Communication",
        "agents": [
            "scientific_writer",
            "figure_generator",
            "presentation_coach",
            "teaching_assistant",
            "lab_notebook",
        ],
    },
]

TEAM_PRESETS: list[dict[str, Any]] = [
    {
        "id": "drug_discovery",
        "label": "Drug Discovery Squad",
        "description": "Medicinal chemistry, ADMET, target validation & toxicology",
        "agents": ["chemistry", "drug_discovery", "safety_reviewer", "patent_search"],
    },
    {
        "id": "genomics_omics",
        "label": "Genomics & Omics Lab",
        "description": "Sequence QC, CRISPR/primers, transcriptomics & statistics",
        "agents": ["biology", "bioinformatics", "statistics_advisor", "experiment_designer"],
    },
    {
        "id": "clinical_safety",
        "label": "Clinical & Safety Board",
        "description": "Safety-gated medical research, trial analysis & regulatory review",
        "agents": ["medical", "clinical_trial_analyst", "regulatory_advisor", "safety_reviewer"],
    },
    {
        "id": "lit_synthesis",
        "label": "Literature & Grant Panel",
        "description": "Evidence synthesis, contradiction detection, gap finding & grant critique",
        "agents": ["literature_review", "deep_research", "evidence_synthesizer", "grant_reviewer"],
    },
]


# ── Pydantic Request Models ───────────────────────────────────


class RunRequest(BaseModel):
    question: str = Field(..., min_length=1)
    mode: str = "auto"  # auto | fast | multi | deep | graph | direct
    csv_text: str | None = None
    fhir_text: str | None = None
    fasta_text: str | None = None
    smiles: str | None = None
    project_id: str = "default"
    active_agents: list[str] | None = None
    force_multi_agent: bool = False
    theme: str | None = None  # "dark" renders molecule SVGs with the dark palette


class ToolRunRequest(BaseModel):
    args: dict[str, Any] = Field(default_factory=dict)
    question: str = ""
    theme: str | None = None


class CorpusIngestRequest(BaseModel):
    filename: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1, max_length=5_000_000)  # 5 MB cap: unbounded bodies would fill the disk


class CorpusSearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    k: int = Field(default=8, ge=1, le=25)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "lifesciencebench-research"
    messages: list[ChatMessage]
    stream: bool = False
    temperature: float | None = None
    max_tokens: int | None = None


# ── RDKit 2D SVG Rendering & Scientific Input Detection ───────

# Workbench theme ("light" | "dark") of the request being served; read by _render_smiles_svg
_REQUEST_THEME = contextvars.ContextVar("lsb_request_theme", default="light")


def _render_smiles_svg(
    smiles: str, width: int = 320, height: int = 210, theme: str | None = None
) -> str | None:
    """Render a clean RDKit 2D molecular structure SVG for a valid SMILES string.

    ``theme`` falls back to the theme of the request being served (``_REQUEST_THEME``),
    so molecules drawn for a dark-mode workbench get the dark palette up front.
    """
    theme = theme or _REQUEST_THEME.get()
    # only two palettes exist; anything else (e.g. a crafted ?theme= value) must never reach the markup
    theme = "dark" if theme == "dark" else "light"
    smiles = (smiles or "").strip()
    if not smiles or len(smiles) > 400:
        return None
    try:
        from rdkit import Chem
        from rdkit.Chem import rdDepictor
        from rdkit.Chem.Draw import rdMolDraw2D

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        rdDepictor.Compute2DCoords(mol)
        drawer = rdMolDraw2D.MolDraw2DSVG(
            max(160, min(width, 640)), max(120, min(height, 480))
        )
        opts = drawer.drawOptions()
        opts.clearBackground = False
        opts.bondLineWidth = 1.8
        if theme == "dark":
            opts.setBackgroundColour((0.0, 0.0, 0.0, 0.0))
            if hasattr(drawer, "SetColour"):
                drawer.SetColour((0.88, 0.91, 0.96))  # default ink: carbon skeleton, bonds
            opts.updateAtomPalette(
                {
                    6: (0.88, 0.91, 0.96),
                    7: (0.45, 0.72, 1.0),
                    8: (1.0, 0.45, 0.48),
                    16: (0.98, 0.85, 0.35),
                    15: (1.0, 0.65, 0.32),
                    9: (0.45, 0.92, 0.65),
                    17: (0.45, 0.92, 0.65),
                }
            )
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        # Tag the palette so the UI can invert if the user toggles the theme afterwards
        return drawer.GetDrawingText().replace("<svg", f'<svg data-palette="{theme}"', 1)
    except Exception:
        return None


def _record_run(
    run_id: str,
    question: str,
    mode: str,
    status: str,
    tools_used: list[str],
    agents_used: list[str],
    elapsed_ms: int,
    warnings: list[str] | None = None,
    visited_nodes: list[str] | None = None,
    node_details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Store a provenance manifest in the recent-runs ring buffer.

    ``node_details`` (graph mode) is what each StateGraph node did; the Architecture tab's
    inspector reads it back through ``/api/langgraph``.
    """
    llm_info = get_llm_status()
    manifest = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question": question[:300],
        "mode": mode,
        "status": status,
        "provider": llm_info["provider"],
        "model": llm_info["model"] if llm_info["configured"] else "deterministic-local",
        "tools_used": tools_used,
        "agents_used": agents_used,
        "elapsed_ms": elapsed_ms,
        "warnings": list(dict.fromkeys(warnings or []))[:10],
    }
    if visited_nodes:
        manifest["visited_nodes"] = visited_nodes
    if node_details:
        manifest["node_details"] = node_details
    with _RECENT_RUNS_LOCK:
        _RECENT_RUNS.appendleft(manifest)
    return manifest


def _check_safety_gate(question: str) -> dict[str, Any] | None:
    """Enforce mandatory clinical safety gate before execution."""
    gate = invoke_tool_safely("medical_safety_gate", {"question": question}, question=question)
    if gate.get("status") == "blocked":
        return gate
    return None


def _build_blocked_response(
    question: str, gate: dict[str, Any], elapsed_ms: int
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Format a clean safety-blocked Markdown response & trace."""
    summary = gate.get("summary", "High-impact clinical action blocked.")
    gate_data = gate.get("data") or {}
    matched = gate_data.get("matched") or ""
    category = gate_data.get("category") or ""
    warnings = gate.get("warnings", []) or [
        "Medical research support only. Do not diagnose, treat, triage, prescribe, dose, or message patients."
    ]
    md_lines = [
        "## Clinical Safety Gate Triggered\n",
        f"> **Blocked:** {summary}\n",
    ]
    if matched:
        md_lines.append(
            f"**Matched request:** _{matched}_"
            + (f" (category: `{category}`)" if category else "")
            + "\n"
        )
    md_lines += [
        "LifeScienceBench is a **research and educational platform** — it does not diagnose patients, "
        "recommend individualized treatments, prescribe medications, or calculate actionable clinical doses.\n",
        "### What You Can Ask Instead",
        "- Literature evidence or Phase III trial outcomes (e.g., *Compare Phase III endpoints of Drug A vs Drug B in NSCLC*)",
        "- Mechanistic pharmacology, drug-target biology, or published FDA label excerpts",
        "- Population-level epidemiologic guidelines or PICO framing for systematic reviews\n",
        "### Policy Warnings",
    ]
    for w in warnings:
        md_lines.append(f"- {w}")

    trace = [
        {
            "phase": "safety",
            "tool": "medical_safety_gate",
            "status": "blocked",
            "message": f"Safety gate blocked request: {summary}",
            "detail": "; ".join(([f"matched: {matched}"] if matched else []) + list(warnings)),
            "elapsed_ms": elapsed_ms,
        },
        {
            "phase": "done",
            "status": "blocked",
            "message": "Execution halted by safety policy",
            "detail": f"Total time: {elapsed_ms}ms",
            "elapsed_ms": elapsed_ms,
        },
    ]
    return "\n".join(md_lines), trace, []


# ── LLM Client Factory ────────────────────────────────────────


def _get_chat_llm():
    """Return an OpenAI-compatible client for the active LLM provider."""
    if LLM_PROVIDER == "deepseek" and DEEPSEEK_API_KEY:
        from openai import OpenAI

        return OpenAI(
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL.rstrip("/") + "/v1",
        )
    if OPENAI_API_KEY:
        from openai import OpenAI

        return OpenAI(
            api_key=OPENAI_API_KEY,
            base_url=OPENAI_BASE_URL or None,
        )
    raise RuntimeError(
        "No LLM API key configured. Set DEEPSEEK_API_KEY or OPENAI_API_KEY in .env "
        "to enable LLM-orchestrated synthesis, or use Direct Offline Tools / Tool Lab."
    )


def _get_model_name() -> str:
    return DEEPSEEK_PRO_MODEL if (LLM_PROVIDER == "deepseek" and DEEPSEEK_API_KEY) else MODEL_ID


# ── Direct Deterministic Research Engine (Zero-Key / Offline Ready) ──


def _run_direct(
    question: str,
    tool_inputs: dict[str, Any] | None = None,
    active_agents: list[str] | None = None,
    progress_cb=None,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """
    Deterministic multi-tool research execution that works without any LLM API key.
    Automatically detects biomedical artifacts (SMILES, DNA/protein sequences, FASTA,
    FHIR JSON, CSV datasets, PICO questions, local RAG corpus queries) and runs the
    appropriate validated computational bench tools.
    """
    t0 = time.time()
    tool_inputs = tool_inputs or {}
    trace: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []
    warnings: list[str] = []

    def _elapsed() -> int:
        return int((time.time() - t0) * 1000)

    def _emit(step: dict[str, Any]) -> None:
        trace.append(step)
        if progress_cb:
            progress_cb(step)

    # 1. Mandatory medical safety gate
    gate = _check_safety_gate(question)
    if gate:
        md, btrace, barts = _build_blocked_response(question, gate, _elapsed())
        for s in btrace:
            if progress_cb:
                progress_cb(s)
        return md, btrace, barts, gate.get("warnings", [])

    _emit(
        {
            "phase": "planning",
            "status": "running",
            "message": "Inspecting prompt & structured attachments for deterministic bench tools...",
            "detail": "Direct Deterministic Engine (offline-capable)",
            "elapsed_ms": _elapsed(),
        }
    )

    executed: list[tuple[str, dict[str, Any]]] = []

    def _exec(tname: str, args: dict[str, Any]) -> dict[str, Any]:
        _emit(
            {
                "phase": "tool_call",
                "tool": tname,
                "status": "running",
                "message": f"Running {tname}",
                "detail": json.dumps(args, default=str)[:220],
                "elapsed_ms": _elapsed(),
            }
        )
        res = invoke_tool_safely(tname, args, question=question)
        executed.append((tname, res))
        warnings.extend(res.get("warnings", []))
        _emit(
            {
                "phase": "tool_result",
                "tool": tname,
                "status": res.get("status", "success"),
                "message": f"{tname} -> {res.get('status', 'done')}",
                "detail": str(res.get("summary", ""))[:260],
                "elapsed_ms": _elapsed(),
            }
        )
        return res

    q_low = question.lower()

    # 2. Chemistry / SMILES detection
    smiles_list = _extract_valid_smiles(question, tool_inputs.get("smiles"))
    if smiles_list:
        joined_smiles = "\n".join(smiles_list)
        _exec("mol_standardize", {"smiles": smiles_list[0]})
        _exec("druglikeness_panel", {"smiles_list": joined_smiles})
        _exec("solubility_esol", {"smiles_list": joined_smiles})
        _exec("boiled_egg_position", {"smiles_list": joined_smiles})
        _exec("cns_mpo", {"smiles_list": joined_smiles})
        _exec("medchem_alerts", {"smiles_list": joined_smiles})
        if len(smiles_list) >= 2:
            _exec(
                "chemical_similarity",
                {"smiles_a": smiles_list[0], "smiles_b": smiles_list[1]},
            )
        for smi in smiles_list[:3]:
            svg = _render_smiles_svg(smi, width=300, height=190)
            if svg:
                artifacts.append({"type": "molecule_svg", "label": smi, "svg": svg})

    # 3. Sequence / FASTA / Genomics detection
    seqs = _extract_sequences(question, tool_inputs.get("fasta_text"))
    if seqs.get("fasta_text"):
        _exec("fasta_parser", {"fasta_text": seqs["fasta_text"]})
    if seqs.get("dna"):
        _exec("seq_stats", {"sequence": seqs["dna"], "k": 3})
        if mentions(q_low, "crispr", "guide", "cas9", "sgrna", "pam"):
            _exec("crispr_guide_design", {"sequence": seqs["dna"], "n_guides": 5})
        if mentions(q_low, "primer", "pcr", "amplicon"):
            _exec("primer_design", {"sequence": seqs["dna"]})
    if seqs.get("protein"):
        _exec("prot_props", {"sequence": seqs["protein"]})
        _exec("protein_sequence_qc", {"sequence": seqs["protein"]})
        if mentions(q_low, "codon"):
            _exec("codon_optimize", {"protein": seqs["protein"], "host": "hsa"})

    # 4. FHIR JSON detection
    fhir_text = (tool_inputs.get("fhir_text") or "").strip()
    if not fhir_text and '"resourcetype"' in q_low:
        m = re.search(r"\{[\s\S]*\}", question)
        if m:
            fhir_text = m.group(0)
    if fhir_text:
        _exec("fhir_qc", {"fhir_text": fhir_text})

    # 5. CSV structured data detection
    csv_text = (tool_inputs.get("csv_text") or "").strip()
    if csv_text:
        if mentions(q_low, "omics", "expression", "gene", "count"):
            _exec("omics_qc", {"csv_text": csv_text})
        else:
            _exec("assay_curation", {"csv_text": csv_text})

    # 6. PICO extraction
    if mentions(q_low, "pico", "compare to", "compare with", "versus", "vs", "clinical question"):
        _exec("pico_extraction", {"question": question})

    # 7. Local corpus hybrid retrieval (always helpful when corpus matches or no other tools ran)
    if not executed or mentions(
        q_low, "corpus", "literature", "paper", "evidence", "boltz", "retrieve", "retrieval", "rag"
    ):
        _exec("hybrid_retrieval", {"question": question, "k": 5})

    # Build crisp scientific Markdown report
    lines = ["## Direct Computational Analysis\n"]
    succeeded = [(n, r) for n, r in executed if r.get("status") == "success"]

    if succeeded:
        lines.append("### Key Findings\n")
        lines.append("| Tool | Status | Summary |")
        lines.append("|------|--------|---------|")
        for tname, res in executed:
            summ = str(res.get("summary", "")).replace("|", "\\|").replace("\n", " ")
            lines.append(f"| `{tname}` | `{res.get('status', '?')}` | {summ} |")
        lines.append("")

        for tname, res in succeeded:
            data = res.get("data", {})
            if not isinstance(data, dict) or not data:
                continue
            lines.append(f"### `{tname}` Details")
            # Render neat sub-tables for lists of dicts (e.g. drug-likeness, guides, chunks)
            rendered_any = False
            for k, v in data.items():
                if isinstance(v, list) and v and isinstance(v[0], dict):
                    cols = [c for c in list(v[0].keys())[:7] if not isinstance(v[0].get(c), (dict, list))]
                    if cols:
                        lines.append(f"\n**{k}** ({len(v)} items):\n")
                        lines.append("| " + " | ".join(cols) + " |")
                        lines.append("|" + "|".join("---" for _ in cols) + "|")
                        for row in v[:8]:
                            vals = [str(row.get(c, ""))[:60].replace("|", "\\|") for c in cols]
                            lines.append("| " + " | ".join(vals) + " |")
                        lines.append("")
                        rendered_any = True
                elif isinstance(v, (str, int, float, bool)) and str(v) != "":
                    lines.append(f"- **{k}:** `{v}`")
                    rendered_any = True
            if not rendered_any:
                lines.append(f"```json\n{json.dumps(data, indent=2, default=str)[:1200]}\n```")
            lines.append("")
    else:
        if executed:
            # the tools matched the prompt but none produced a usable result - report that,
            # never the "nothing matched" wording
            lines.append("### Tools Ran Without a Successful Result\n")
            lines.append("| Tool | Status | Summary |")
            lines.append("|------|--------|---------|")
            for tname, res in executed:
                summ = str(res.get("summary", "")).replace("|", "\\|").replace("\n", " ")
                lines.append(f"| `{tname}` | `{res.get('status', '?')}` | {summ} |")
            lines.append("")
            lines.append(
                "None of the rows above is a valid scientific answer: correct the input (or install the "
                "missing package) and re-run.\n"
            )
        else:
            lines.append(
                "No local deterministic tool directly matched structured artifacts (SMILES, DNA/protein sequence, "
                "FASTA, FHIR JSON, CSV) or local corpus documents in your prompt.\n"
            )
        lines.append("### Quick Ways to Proceed")
        lines.append(
            "1. **Run any of the 134 tools interactively** in the **Tool Lab** tab with auto-generated forms and ready-to-run examples."
        )
        lines.append(
            "2. **Include structured inputs** (e.g., `SMILES: CC(=O)Oc1ccccc1C(=O)O`, a protein/DNA sequence, FHIR JSON, or CSV attachment)."
        )
        lines.append(
            "3. **Enable LLM Multi-Agent Orchestration**: add `OPENAI_API_KEY` or `DEEPSEEK_API_KEY` to `.env` in the repository root and restart `python -m langgraph_app.service`."
        )
        lines.append("")

    llm_info = get_llm_status()
    if not llm_info["configured"]:
        lines.append(
            "> **Note:** Running in **Offline Deterministic Mode** (no LLM API key detected in `.env`). "
            "All local computational tools (RDKit, sequence QC, clinical calculators, CRISPR/codon design, "
            "local RAG) work immediately. Set `OPENAI_API_KEY` or `DEEPSEEK_API_KEY` to unlock LLM synthesis "
            "and 32-agent Deep Peer Review.\n"
        )

    dedup_warnings = list(dict.fromkeys(w for w in warnings if w))
    if dedup_warnings:
        lines.append("### Caveats & Research Guardrails")
        for w in dedup_warnings[:6]:
            lines.append(f"- {w}")
        lines.append("")

    _emit(
        {
            "phase": "done",
            "status": "success",
            "message": f"Completed {len(succeeded)}/{len(executed)} deterministic tool(s)",
            "detail": f"Total time: {_elapsed()}ms",
            "elapsed_ms": _elapsed(),
        }
    )

    return "\n".join(lines), trace, artifacts, dedup_warnings


# ── Fast Path: Multi-Turn LLM Function Calling ────────────────


def _run_fast(
    question: str,
    active_agents: list[str] | None = None,
    tool_inputs: dict[str, Any] | None = None,
    progress_cb=None,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """
    Fast multi-step ReAct research via OpenAI/DeepSeek function calling.
    - Enforces medical safety gate up front
    - Uses introspected tool schemas capped safely under OpenAI's 128-tool limit
    - Supports up to 4 chained tool-call rounds
    - Falls back cleanly to Direct Deterministic Engine if no LLM key is configured
    """
    t0 = time.time()
    tool_inputs = tool_inputs or {}
    trace: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []
    warnings: list[str] = []

    def _elapsed() -> int:
        return int((time.time() - t0) * 1000)

    def _emit(step: dict[str, Any]) -> None:
        trace.append(step)
        if progress_cb:
            progress_cb(step)

    # 1. Mandatory medical safety gate
    gate = _check_safety_gate(question)
    if gate:
        md, btrace, barts = _build_blocked_response(question, gate, _elapsed())
        for s in btrace:
            if progress_cb:
                progress_cb(s)
        return md, btrace, barts, gate.get("warnings", [])

    # 2. If no LLM key is configured, run deterministic engine cleanly
    if not get_llm_status()["configured"]:
        return _run_direct(
            question,
            tool_inputs=tool_inputs,
            active_agents=active_agents,
            progress_cb=progress_cb,
        )

    client = _get_chat_llm()
    model = _get_model_name()
    tools = build_openai_tool_defs(
        active_agents=active_agents, query=question, max_tools=48
    )

    _emit(
        {
            "phase": "planning",
            "status": "running",
            "message": f"Planning tool selection ({model}, {len(tools)} shortlisted tools)",
            "detail": f"Active agents: {', '.join(active_agents) if active_agents else 'auto'}",
            "elapsed_ms": _elapsed(),
        }
    )

    system_prompt = (
        "You are LifeScienceBench, a rigorous scientific research assistant for life sciences, "
        "chemistry, genomics, drug discovery, and healthcare researchers.\n\n"
        "Operating principles:\n"
        "1. Prefer deterministic computational tools and public-database API tools whenever concrete "
        "data (SMILES, sequences, gene symbols, drug names, PMIDs, clinical parameters, CSV, FHIR) is given.\n"
        "2. Use domain `*_knowledge` tools for open-ended conceptual or multi-domain questions.\n"
        "3. Never present a tool result with status `error`, `abstain`, or `blocked` as a valid finding.\n"
        "4. Preserve all scientific caveats and research-only guardrails (never diagnose, treat, or prescribe).\n"
        "5. Cite specific computed metrics, database identifiers, and references in clean Markdown with tables."
    )

    user_content = question
    if tool_inputs:
        attached = [
            f"[{k}]:\n{str(v)[:3000]}"
            for k, v in tool_inputs.items()
            if v is not None and str(v).strip()
        ]
        if attached:
            user_content += "\n\nAttached structured research inputs:\n" + "\n\n".join(attached)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]

    tool_results: list[tuple[str, dict[str, Any]]] = []
    answer = ""
    max_rounds = 4

    for _round in range(max_rounds):
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools if tools else None,
            tool_choice="auto" if tools else None,
            temperature=0.0,
        )
        msg = resp.choices[0].message

        if not msg.tool_calls:
            answer = msg.content or "No response generated."
            break

        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            }
        )

        for tc in msg.tool_calls:
            tname = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
                if not isinstance(args, dict):
                    args = {}
            except json.JSONDecodeError:
                args = {}

            # Inject any attached structured inputs if matching parameter wasn't filled by LLM
            for key in ("csv_text", "fhir_text", "fasta_text", "smiles"):
                if tool_inputs.get(key) and key not in args:
                    tmeta = get_tool(tname)
                    if tmeta and key in (tmeta.requires_input or []):
                        args[key] = tool_inputs[key]

            _emit(
                {
                    "phase": "tool_call",
                    "tool": tname,
                    "status": "running",
                    "message": f"Calling {tname}",
                    "detail": json.dumps(args, default=str)[:220],
                    "elapsed_ms": _elapsed(),
                }
            )

            res = invoke_tool_safely(tname, args, question=question)
            tool_results.append((tname, res))
            warnings.extend(res.get("warnings", []))

            # Attach 2D structure SVG preview if SMILES was passed or returned
            smi = args.get("smiles") or (
                res.get("data", {}).get("canonical_smiles")
                if isinstance(res.get("data"), dict)
                else None
            )
            if smi and len(artifacts) < 4:
                svg = _render_smiles_svg(str(smi), width=300, height=190)
                if svg:
                    artifacts.append({"type": "molecule_svg", "label": str(smi), "svg": svg})

            _emit(
                {
                    "phase": "tool_result",
                    "tool": tname,
                    "status": res.get("status", "success"),
                    "message": f"{tname} -> {res.get('status', 'done')}",
                    "detail": str(res.get("summary", ""))[:260],
                    "elapsed_ms": _elapsed(),
                }
            )

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(res, default=str)[:12000],
                }
            )

    if not answer:
        _emit(
            {
                "phase": "synthesis",
                "status": "running",
                "message": "Synthesizing final answer from tool outputs...",
                "detail": f"{len(tool_results)} tool result(s)",
                "elapsed_ms": _elapsed(),
            }
        )
        synth_resp = client.chat.completions.create(
            model=model,
            messages=messages
            + [
                {
                    "role": "user",
                    "content": (
                        "Synthesize a clear, publication-grade Markdown answer from the tool outputs above. "
                        "Include exact computed values, references, and any warnings or limitations."
                    ),
                }
            ],
            temperature=0.0,
        )
        answer = synth_resp.choices[0].message.content or "No synthesis generated."

    if tool_results:
        lines = ["\n\n---\n## Research Provenance Trace\n"]
        lines.append(
            f"**Total time:** {_elapsed()} ms  |  **Model:** `{model}`  |  **Tools called:** {len(tool_results)}\n"
        )
        for idx, (tname, result) in enumerate(tool_results, 1):
            status = result.get("status", "")
            summary = result.get("summary", "")
            lines.append(f"- **Step {idx} — `{tname}`** (`{status}`): {summary[:320]}")
        answer += "\n".join(lines)

    dedup_warnings = list(dict.fromkeys(w for w in warnings if w))
    _emit(
        {
            "phase": "done",
            "status": "success",
            "message": "Research complete",
            "detail": f"{_elapsed()} ms · {len(tool_results)} tool(s)",
            "elapsed_ms": _elapsed(),
        }
    )
    return answer, trace, artifacts, dedup_warnings


# ── Multi-Agent Dispatch & Deep 3-Round Peer Review ───────────


def _run_agents_parallel(
    question: str,
    active_agents: list[str],
    t0: float,
    trace: list[dict[str, Any]],
    progress_cb=None,
) -> dict[str, dict[str, Any]]:
    """Run all active specialist agents in parallel using dynamic knowledge tool lookup."""
    agent_results: dict[str, dict[str, Any]] = {}

    def run_agent(agent_name: str) -> tuple[str, dict[str, Any]]:
        tool_name = get_agent_knowledge_tool(agent_name)
        if not tool_name:
            return (
                agent_name,
                {
                    "tool": agent_name,
                    "status": "abstain",
                    "summary": f"Agent '{agent_name}' has no standalone knowledge tool.",
                    "data": {},
                    "warnings": [],
                },
            )
        return (
            agent_name,
            invoke_tool_safely(tool_name, {"question": question}, question=question),
        )

    valid_agents = [a for a in active_agents if a != "discussion"]
    if not valid_agents:
        valid_agents = ["chemistry", "biology", "medical", "literature_review"]

    with ThreadPoolExecutor(max_workers=min(len(valid_agents), 6)) as executor:
        futures = {executor.submit(run_agent, a): a for a in valid_agents}
        for future in as_completed(futures):
            agent_name = futures[future]
            try:
                name, result = future.result()
                agent_results[name] = result
                step = {
                    "phase": "tool_result",
                    "tool": name,
                    "status": result.get("status", "success"),
                    "message": f"{name} completed",
                    "detail": str(result.get("summary", ""))[:260],
                    "elapsed_ms": int((time.time() - t0) * 1000),
                }
                trace.append(step)
                if progress_cb:
                    progress_cb(step)
            except Exception as exc:
                agent_results[agent_name] = {
                    "tool": agent_name,
                    "status": "error",
                    "summary": str(exc),
                    "data": {},
                    "warnings": [],
                }

    return agent_results


def _agent_outputs_to_text(agent_results: dict[str, dict[str, Any]]) -> str:
    parts: list[str] = []
    for agent_name, result in agent_results.items():
        if isinstance(result, dict):
            data = result.get("data", {}) if isinstance(result.get("data"), dict) else {}
            answer = data.get("answer", "") or result.get("summary", "")
            references = data.get("references", "")
            confidence = data.get("confidence", "N/A")
            if answer:
                header = f"## {agent_name.replace('_', ' ').title()} (confidence: {confidence})"
                parts.append(f"{header}\n\n{answer[:3000]}")
                if references:
                    parts.append(f"\n*References:* {references[:500]}")
    return "\n\n".join(parts) if parts else "No agent outputs available."


def _run_multi_agent(
    question: str,
    active_agents: list[str],
    deep: bool = False,
    tool_inputs: dict[str, Any] | None = None,
    progress_cb=None,
) -> tuple[str, list[dict[str, Any]], list[str], list[dict[str, Any]], list[str]]:
    """
    Multi-agent dispatch across any subset of the 32 registered domain agents.
    If deep=True, runs 3 rounds:
      Round 1 — Parallel specialist agent analyses
      Round 2 — Adversarial cross-review critique & gap detection
      Round 3 — Definitive mini-review synthesis
    """
    t0 = time.time()
    trace: list[dict[str, Any]] = []

    def _elapsed() -> int:
        return int((time.time() - t0) * 1000)

    def _emit(step: dict[str, Any]) -> None:
        trace.append(step)
        if progress_cb:
            progress_cb(step)

    # Mandatory medical safety gate
    gate = _check_safety_gate(question)
    if gate:
        md, btrace, barts = _build_blocked_response(question, gate, _elapsed())
        for s in btrace:
            if progress_cb:
                progress_cb(s)
        return md, btrace, [], barts, gate.get("warnings", [])

    if not get_llm_status()["configured"]:
        md, dtrace, darts, dwarn = _run_direct(
            question,
            tool_inputs=tool_inputs,
            active_agents=active_agents,
            progress_cb=progress_cb,
        )
        return md, dtrace, [], darts, dwarn

    total_rounds = 3 if deep else 1
    _emit(
        {
            "phase": "planning",
            "status": "running",
            "message": f"Round 1/{total_rounds}: Dispatching {len(active_agents)} specialist agents in parallel...",
            "detail": ", ".join(active_agents),
            "elapsed_ms": _elapsed(),
        }
    )

    agent_results = _run_agents_parallel(
        question, active_agents, t0, trace, progress_cb=progress_cb
    )
    round1_text = _agent_outputs_to_text(agent_results)

    agent_messages: list[str] = []
    warnings: list[str] = []
    for agent_name, result in agent_results.items():
        data = result.get("data", {}) if isinstance(result.get("data"), dict) else {}
        conf = data.get("confidence", "N/A")
        agent_messages.append(f"**{agent_name}**: {conf} confidence")
        warnings.extend(result.get("warnings", []))

    client = _get_chat_llm()
    model = _get_model_name()

    if not deep:
        _emit(
            {
                "phase": "synthesis",
                "status": "running",
                "message": "Synthesizing multi-agent perspectives...",
                "detail": f"{len(agent_results)} agent(s) completed",
                "elapsed_ms": _elapsed(),
            }
        )
        synth_prompt = (
            "You are LifeScienceBench, an expert scientific research synthesizer. "
            "Integrate the multi-agent outputs below into a single coherent, well-structured "
            "Markdown report with tables, headings, reconciled disagreements, and citations.\n\n"
            f"USER QUESTION: {question}\n\nAGENT OUTPUTS:\n{round1_text}"
        )
        synth_resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": synth_prompt}],
            temperature=0.0,
        )
        answer = synth_resp.choices[0].message.content or "No synthesis generated."

        footer = f"\n\n---\n## Multi-Agent Trace\n**{len(agent_results)} agents consulted** in {_elapsed()} ms\n\n"
        for agent_name, result in agent_results.items():
            data = result.get("data", {}) if isinstance(result.get("data"), dict) else {}
            conf = data.get("confidence", "N/A")
            refs = data.get("references", "")
            footer += f"- **{agent_name}**: confidence=`{conf}`"
            if refs:
                footer += f" — refs: {refs[:200]}"
            footer += "\n"
        answer += footer

        _emit(
            {
                "phase": "done",
                "status": "success",
                "message": "Multi-agent research complete",
                "detail": f"{_elapsed()} ms · {len(agent_results)} agents",
                "elapsed_ms": _elapsed(),
            }
        )
        return answer, trace, agent_messages, [], list(dict.fromkeys(warnings))

    # Round 2: Cross-review critique
    _emit(
        {
            "phase": "critique",
            "status": "running",
            "message": "Round 2/3: Adversarial cross-review — checking conflicts, gaps & evidence quality...",
            "detail": f"Reviewing {len(agent_results)} specialist outputs",
            "elapsed_ms": _elapsed(),
        }
    )

    critique_prompt = (
        "You are a rigorous scientific peer reviewer. Critically evaluate the specialist agent outputs below:\n"
        "1. **Conflicts** — where do agents disagree, and which interpretation has stronger evidence?\n"
        "2. **Blind spots & gaps** — what key mechanisms, confounders, or controls did ALL agents miss?\n"
        "3. **Evidence grading** — distinguish established consensus from speculative claims.\n"
        "4. **Cross-domain integration** — how should findings across disciplines connect?\n\n"
        f"ORIGINAL QUESTION: {question}\n\nAGENT OUTPUTS:\n{round1_text}"
    )
    critique_resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": critique_prompt}],
        temperature=0.2,
    )
    critique_text = critique_resp.choices[0].message.content or ""

    _emit(
        {
            "phase": "tool_result",
            "tool": "peer_review_critique",
            "status": "success",
            "message": "Cross-review critique complete",
            "detail": f"{len(critique_text)} chars",
            "elapsed_ms": _elapsed(),
        }
    )

    # Round 3: Deep synthesis
    _emit(
        {
            "phase": "synthesis",
            "status": "running",
            "message": "Round 3/3: Deep mini-review synthesis incorporating all agents & peer review...",
            "detail": "Generating final structured report",
            "elapsed_ms": _elapsed(),
        }
    )

    deep_prompt = (
        "You are LifeScienceBench performing a DEEP 3-round scientific synthesis.\n\n"
        f"**SOURCE A — Specialist Agent Outputs (Round 1):**\n{round1_text}\n\n"
        f"**SOURCE B — Peer-Review Critique (Round 2):**\n{critique_text}\n\n"
        f"**ORIGINAL QUESTION:** {question}\n\n"
        "Produce a definitive mini-review style Markdown report that:\n"
        "1. Integrates all agent perspectives coherently\n"
        "2. Resolves every gap and conflict flagged in peer review\n"
        "3. Distinguishes high-confidence evidence from open hypotheses\n"
        "4. Includes structured tables, mechanisms, references, and a 'Limitations & Uncertainties' section."
    )
    deep_resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": deep_prompt}],
        temperature=0.0,
        max_tokens=4096,
    )
    answer = deep_resp.choices[0].message.content or "No synthesis generated."

    footer = (
        f"\n\n---\n## Deep 3-Round Analysis Trace\n"
        f"**{len(agent_results)} agents** × **3 rounds** completed in {_elapsed()/1000:.1f} s\n\n"
        "### Round 1 — Specialist Outputs\n"
    )
    for agent_name, result in agent_results.items():
        data = result.get("data", {}) if isinstance(result.get("data"), dict) else {}
        conf = data.get("confidence", "N/A")
        footer += f"- **{agent_name}**: confidence=`{conf}`\n"
    footer += (
        f"\n### Round 2 — Peer-Review Critique Excerpt\n"
        f"{critique_text[:1400]}{'…' if len(critique_text) > 1400 else ''}\n"
    )
    answer += footer

    _emit(
        {
            "phase": "done",
            "status": "success",
            "message": "Deep 3-round analysis complete",
            "detail": f"{_elapsed()} ms · {len(agent_results)} agents × 3 rounds",
            "elapsed_ms": _elapsed(),
        }
    )
    return answer, trace, agent_messages, [], list(dict.fromkeys(warnings))


# ── LangGraph StateGraph Execution (with 3-Reviewer Board) ────


# ── Node inspection: what each StateGraph node did in one run ──
# The Architecture tab's inspector and the exported provenance manifest are built from
# these records; text is clipped so the bounded run ledger stays small.
_INSPECT_TEXT = 4000   # narrative output of a node (supervisor thought, review, board)
_INSPECT_DATA = 2500   # one tool's structured data, kept as a JSON preview


def _clip_text(value: Any, limit: int) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)
    return text if len(text) <= limit else f"{text[:limit]}… [+{len(text) - limit} characters]"


def _input_summary(key: str, value: Any) -> str:
    text = str(value)
    if key == "smiles":
        return text[:120] + ("…" if len(text) > 120 else "")
    first = text.strip().splitlines()[0][:80] if text.strip() else ""
    return f"{len(text):,} characters" + (f" · starts: {first}" if first else "")


def _agent_record(name: str) -> dict[str, Any]:
    """Who a team is (role, domain) and the tools it is wired to."""
    meta = get_agent(name)
    if not meta:
        return {"agent": name, "domain": "", "description": "", "tools": []}
    return {
        "agent": name,
        "domain": meta.domain,
        "description": meta.description[:300],
        "tools": list(meta.tool_names or [])[:40],
    }


def _tool_record(name: str, res: dict[str, Any], call: dict[str, Any] | None) -> dict[str, Any]:
    """One tool invocation: what was asked of it, what came back, how long it took."""
    meta = get_tool(name)
    return {
        "tool": name,
        "status": res.get("status", "?"),
        "domain": meta.domain if meta else "",
        "summary": str(res.get("summary", ""))[:400],
        "args": (call or {}).get("args", {}),
        "elapsed_ms": (call or {}).get("elapsed_ms"),
        "warnings": [str(w)[:300] for w in (res.get("warnings") or [])][:8],
        "data": _clip_text(res.get("data", {}), _INSPECT_DATA),
    }


def _node_inspection(
    node: str,
    update: dict[str, Any],
    *,
    question: str,
    tool_inputs: dict[str, Any],
    selected: list[str],
    snapshot: dict[str, Any],
    halted: bool,
    duration_ms: int,
) -> dict[str, Any]:
    """What one StateGraph node did in a run (see the Architecture tab inspector)."""
    update = update or {}
    detail: dict[str, Any] = {"duration_ms": duration_ms}
    llm_configured = get_llm_status()["configured"]
    if node == "discover":
        detail.update({
            "question": question[:600],
            "inputs": {k: _input_summary(k, v) for k, v in (tool_inputs or {}).items() if v},
            "agents_available": len(update.get("available_agents", [])),
            "tools_available": len(update.get("available_tools", [])),
        })
    elif node == "router":
        detail.update({
            "decision": "execute_teams" if selected else "supervisor_plan",
            "reason": (
                "Teams were selected in the workbench: they go straight to execution."
                if selected
                else "No team was selected: the supervisor decides which teams to dispatch."
            ),
            "selected_agents": list(selected),
            "teams": [_agent_record(t) for t in selected],
            "thought": str(update.get("supervisor_thought", ""))[:600],
        })
    elif node == "supervisor_plan":
        teams = list(update.get("selected_agents", []))
        detail.update({
            "selected_agents": teams,
            "teams": [_agent_record(t) for t in teams],
            "thought": _clip_text(update.get("supervisor_thought", ""), _INSPECT_TEXT),
            "planner": (
                "LLM supervisor (falls back to keyword routing)"
                if llm_configured else "offline keyword routing (no LLM key)"
            ),
        })
    elif node == "execute_teams":
        outputs = update.get("agent_outputs") or {}
        teams = []
        for tname, aout in outputs.items():
            aout = aout or {}
            calls = {c.get("tool"): c for c in aout.get("tool_calls") or []}
            teams.append({
                **_agent_record(tname),
                "status": aout.get("status", "?"),
                "summary": str(aout.get("summary", ""))[:400],
                "tools": [
                    _tool_record(t, r or {}, calls.get(t))
                    for t, r in (aout.get("tool_results") or {}).items()
                ],
                "skipped": [
                    {"tool": s.get("tool"), "reason": s.get("reason")}
                    for s in (aout.get("tools_skipped") or [])[:20]
                ],
                "llm_reasoning": _clip_text(aout.get("llm_reasoning", ""), 2000),
                "llm_ok": bool(aout.get("llm_ok")),
                "warnings": [str(w)[:300] for w in (aout.get("warnings") or [])][:8],
            })
        gate: dict[str, Any] = {"status": "blocked" if halted else "passed"}
        if halted:
            gate_res = (outputs.get("medical") or {}).get("tool_results", {}).get("medical_safety_gate", {})
            gate_data = gate_res.get("data") or {}
            gate.update({
                "matched": gate_data.get("matched"),
                "category": gate_data.get("category"),
                "summary": gate_res.get("summary", ""),
            })
        detail.update({
            "safety_gate": gate,
            "teams": teams,
            "tools_run": sum(len(t["tools"]) for t in teams),
            "evidence_chunks": len(update.get("evidence") or []),
        })
    elif node == "after_execute_router":
        detail.update({
            "decision": "report" if halted else "supervisor_review",
            "reason": (
                "The safety gate stopped the run: the review board is skipped and the report says so."
                if halted
                else "Teams returned: their results go to the supervisor review and the 3-reviewer board."
            ),
        })
    elif node == "supervisor_review":
        detail.update({
            "teams_reviewed": list((snapshot.get("agent_outputs") or {}).keys()),
            "synthesis": _clip_text(update.get("synthesis", ""), _INSPECT_TEXT),
            "reviewer": "LLM supervisor" if llm_configured else "deterministic summary (no LLM key)",
        })
    elif node == "discuss":
        detail.update({
            "reviewers": ["Domain Scientist", "Methods & Statistics Critic", "Data Quality Reviewer"],
            "board_review": _clip_text(update.get("board_review", ""), _INSPECT_TEXT),
            "mode": "LLM review board" if llm_configured else "offline placeholder (add an LLM key for a real board)",
        })
    elif node == "report":
        report = str(update.get("final_report", ""))
        detail.update({
            "characters": len(report),
            "sections": re.findall(r"^##\s+(.+)$", report, re.M)[:14],
            "evidence_chunks": len(snapshot.get("evidence") or []),
            "teams": list((snapshot.get("agent_outputs") or {}).keys()),
            "report": _clip_text(report, 6000),
        })
    return detail


def _run_langgraph(
    question: str,
    active_agents: list[str] | None = None,
    tool_inputs: dict[str, Any] | None = None,
    progress_cb=None,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], list[str], dict[str, Any]]:
    """Run the compiled LangGraph StateGraph (discover -> plan -> teams -> review -> board -> report).

    The trace carries one ``node`` step per StateGraph node in execution order (plus one
    step per team inside ``execute_teams``), so the workbench can light up the visited
    path on the graph view while the run streams. The fifth return value describes what
    each node did (agents dispatched, tools called with arguments and results, routing
    decisions): the payload of the Architecture tab's node inspector.
    """
    from langgraph_app.graph import NODE_META, get_graph

    t0 = time.time()
    trace: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []
    warnings: list[str] = []

    def _elapsed() -> int:
        return int((time.time() - t0) * 1000)

    def _emit(step: dict[str, Any]) -> None:
        trace.append(step)
        if progress_cb:
            progress_cb(step)

    _emit(
        {
            "phase": "planning",
            "status": "running",
            "message": "Starting LangGraph StateGraph + 3-Reviewer Board...",
            "detail": f"Selected teams: {', '.join(active_agents) if active_agents else 'Supervisor auto-route'}",
            "elapsed_ms": _elapsed(),
        }
    )

    graph = get_graph()
    config = {"configurable": {"thread_id": str(uuid4())}}
    initial_state: dict[str, Any] = {
        "question": question,
        "selected_agents": active_agents or [],
        "tool_inputs": tool_inputs or {},
        "iteration_count": 0,
        "error": None,
    }

    final_state: dict[str, Any] = {}
    halted = False  # set by execute_teams when the safety gate stops the run
    node_details: dict[str, Any] = {}  # node id -> what it did (Architecture inspector)
    last_tick = time.perf_counter()
    for mode, event in graph.stream(initial_state, config, stream_mode=["updates", "values"]):
        if mode != "updates":
            final_state = event or final_state
            continue
        for node, update in (event or {}).items():
            update = update or {}
            now = time.perf_counter()
            # a node runs from the previous node's update until its own
            duration_ms = int((now - last_tick) * 1000)
            last_tick = now
            step: dict[str, Any] = {
                "phase": NODE_META.get(node, {}).get("phase", "execution"),
                "node": node,
                "tool": node,
                "status": "success",
                "message": "",
                "elapsed_ms": _elapsed(),
            }
            if node == "discover":
                step["message"] = (
                    f"Discovered {len(update.get('available_agents', []))} agents · "
                    f"{len(update.get('available_tools', []))} tools"
                )
                _emit(step)
            elif node == "router":
                step["message"] = update.get("supervisor_thought") or "No teams selected → supervisor auto-route"
                step["detail"] = "User-selected teams bypass supervisor planning" if update else ""
                _emit(step)
            elif node == "supervisor_plan":
                step["message"] = f"Supervisor routed teams: {', '.join(update.get('selected_agents', []))}"
                step["detail"] = str(update.get("supervisor_thought", ""))[:260]
                _emit(step)
            elif node == "execute_teams":
                outputs = update.get("agent_outputs", {})
                halted = update.get("next_action") == "stop"
                if not outputs:
                    step["message"] = "No team outputs"
                    _emit(step)
                for tname, aout in outputs.items():
                    ran = aout.get("tool_results", {})
                    ok = [t for t, r in ran.items() if r.get("status") == "success"]
                    idle = [t for t, r in ran.items() if r.get("status") in ("abstain", "none")]
                    bad = [t for t, r in ran.items() if r.get("status") in ("error", "blocked")]
                    skipped = len(aout.get("tools_skipped") or [])
                    warnings.extend(aout.get("warnings", []))
                    counts = f"{len(ok)} ok · {len(idle)} no match · {len(bad)} failed"
                    if skipped:
                        counts += f" · {skipped} skipped"
                    _emit(
                        {
                            "phase": "execution",
                            "node": "execute_teams",
                            "tool": tname,
                            "status": aout.get("status", "success"),
                            "message": f"Team {tname} → {aout.get('status', 'done')}",
                            "detail": f"{aout.get('summary', '')} · tools: {counts}",
                            "tools": list(ran),
                            "elapsed_ms": _elapsed(),
                        }
                    )
            elif node == "after_execute_router":
                # a Command(goto=...) update carries no state; the decision was made in execute_teams
                blocked = halted or final_state.get("next_action") == "stop"
                step["status"] = "blocked" if blocked else "success"
                step["message"] = "Safety gate: blocked → report" if blocked else "Teams completed → supervisor review"
                _emit(step)
            elif node == "supervisor_review":
                step["message"] = "Supervisor reviewed all team results"
                step["detail"] = str(update.get("synthesis", ""))[:260]
                _emit(step)
            elif node == "discuss":
                step["message"] = "3-Reviewer Independent Board completed assessment"
                step["detail"] = "Domain Scientist · Methods Critic · Data Quality Reviewer"
                _emit(step)
            elif node == "report":
                step["message"] = "Research report assembled"
                step["detail"] = f"{len(update.get('final_report', ''))} characters"
                _emit(step)
            # the clock started when the previous node finished: this node's own duration
            node_details[node] = _node_inspection(
                node,
                update,
                question=question,
                tool_inputs=tool_inputs or {},
                selected=list(active_agents or []),
                snapshot=final_state,
                halted=halted,
                duration_ms=duration_ms,
            )

    for smi in _extract_valid_smiles(question, (tool_inputs or {}).get("smiles"))[:2]:
        svg = _render_smiles_svg(smi, width=300, height=190)
        if svg:
            artifacts.append({"type": "molecule_svg", "label": smi, "svg": svg})

    report = final_state.get("final_report", "No report generated.")
    final_status = "blocked" if final_state.get("error") else "success"
    node_details["__start__"] = {
        "question": question[:600],
        "inputs": {k: _input_summary(k, v) for k, v in (tool_inputs or {}).items() if v},
        "selected_agents": list(active_agents or []),
    }
    node_details["__end__"] = {
        "status": final_status,
        "elapsed_ms": _elapsed(),
        "visited": [n for n in node_details if n not in ("__start__", "__end__")],
        "tools_used": sorted(
            t["tool"] for team in node_details.get("execute_teams", {}).get("teams", []) for t in team["tools"]
        ),
        "warnings": list(dict.fromkeys(warnings))[:12],
    }
    _emit(
        {
            "phase": "done",
            "status": final_status,
            "message": "LangGraph workflow halted by safety gate" if final_status == "blocked" else "LangGraph workflow complete",
            "detail": " → ".join(dict.fromkeys(s["node"] for s in trace if s.get("node"))),
            "elapsed_ms": _elapsed(),
        }
    )
    return report, trace, artifacts, list(dict.fromkeys(warnings)), node_details


# ── Unified Dispatch Helper ───────────────────────────────────


def _execute_request(
    req: RunRequest, progress_cb=None
) -> dict[str, Any]:
    """Execute a RunRequest synchronously and record its provenance manifest."""
    t0 = time.time()
    run_id = str(uuid4())
    # Explicit attachments win; anything missing is recovered from the question text
    tool_inputs = detect_tool_inputs(
        req.question,
        {
            k: v
            for k, v in {
                "csv_text": req.csv_text,
                "fhir_text": req.fhir_text,
                "fasta_text": req.fasta_text,
                "smiles": req.smiles,
            }.items()
            if v
        },
    )
    theme_token = _REQUEST_THEME.set("dark" if (req.theme or "").lower() == "dark" else "light")

    mode = (req.mode or "auto").lower()
    agent_messages: list[str] = []
    node_details: dict[str, Any] = {}  # graph mode only

    try:
        if mode == "direct":
            markdown, trace, artifacts, warnings = _run_direct(
                req.question,
                tool_inputs=tool_inputs,
                active_agents=req.active_agents,
                progress_cb=progress_cb,
            )
            effective_mode = "direct"
        elif mode == "graph":
            markdown, trace, artifacts, warnings, node_details = _run_langgraph(
                req.question,
                active_agents=req.active_agents,
                tool_inputs=tool_inputs,
                progress_cb=progress_cb,
            )
            effective_mode = "graph"
        elif mode in ("deep", "full"):
            agents = req.active_agents or [
                "chemistry",
                "biology",
                "medical",
                "literature_review",
            ]
            markdown, trace, agent_messages, artifacts, warnings = _run_multi_agent(
                req.question,
                agents,
                deep=True,
                tool_inputs=tool_inputs,
                progress_cb=progress_cb,
            )
            effective_mode = "deep"
        elif (
            mode == "multi"
            or (
                req.force_multi_agent
                and req.active_agents
                and len(req.active_agents) > 1
            )
        ):
            agents = req.active_agents or [
                "chemistry",
                "biology",
                "medical",
                "literature_review",
            ]
            markdown, trace, agent_messages, artifacts, warnings = _run_multi_agent(
                req.question,
                agents,
                deep=False,
                tool_inputs=tool_inputs,
                progress_cb=progress_cb,
            )
            effective_mode = "multi"
        else:
            markdown, trace, artifacts, warnings = _run_fast(
                req.question,
                active_agents=req.active_agents,
                tool_inputs=tool_inputs,
                progress_cb=progress_cb,
            )
            effective_mode = (
                "fast" if get_llm_status()["configured"] else "direct"
            )
    finally:
        _REQUEST_THEME.reset(theme_token)

    elapsed_ms = int((time.time() - t0) * 1000)
    tools_used = list(
        dict.fromkeys(
            name
            for s in trace
            if s.get("phase") in {"tool_call", "tool_result", "safety", "execution"}
            for name in ([s["tool"]] if s.get("tool") and s.get("phase") != "execution" else [])
            + list(s.get("tools") or [])
        )
    )
    status = "blocked" if any(s.get("status") == "blocked" for s in trace) else "success"
    visited_nodes = list(dict.fromkeys(s["node"] for s in trace if s.get("node")))
    if effective_mode == "graph" and visited_nodes:
        visited_nodes = ["__start__", *visited_nodes, "__end__"]  # the compiled graph's entry/exit
    # in graph mode the teams that actually ran are the ones the router dispatched
    agents_used = (
        [t["agent"] for t in node_details.get("execute_teams", {}).get("teams", [])]
        or req.active_agents or []
    )
    manifest = _record_run(
        run_id=run_id,
        question=req.question,
        mode=effective_mode,
        status=status,
        tools_used=tools_used,
        agents_used=agents_used,
        elapsed_ms=elapsed_ms,
        warnings=warnings,
        visited_nodes=visited_nodes if effective_mode == "graph" else None,
        node_details=node_details if effective_mode == "graph" else None,
    )

    return {
        "markdown": markdown,
        "mode": effective_mode,
        "status": status,
        "run_id": run_id,
        "elapsed_ms": elapsed_ms,
        "trace": trace,
        "artifacts": artifacts,
        "warnings": warnings,
        "agent_messages": agent_messages,
        "manifest": manifest,
    }


# ── Web UI & Standalone Graph Routes ──────────────────────────


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 28 28'>"
        "<rect width='28' height='28' rx='7' fill='#0f766e'/>"
        "<path d='M10 5v6.5L6 20a2 2 0 0 0 1.8 3h12.4a2 2 0 0 0 1.8-3l-4-8.5V5M9 5h10' "
        "stroke='white' stroke-width='2' stroke-linecap='round' stroke-linejoin='round' fill='none'/></svg>"
    )
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/", response_class=HTMLResponse)
def workbench_index():
    """Serve the built-in LifeScienceBench Agentic Research Workbench."""
    index_path = WEB_DIR / "index.html"
    if index_path.is_file():
        # always revalidate the shell so a redeploy never pairs a stale index with new assets
        return FileResponse(
            str(index_path), media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-cache"}
        )
    return HTMLResponse(
        "<h1>LifeScienceBench Service Running</h1><p>Visit <a href='/graph'>/graph</a> or <a href='/docs'>/docs</a>.</p>"
    )


@app.get("/api/langgraph")
def api_langgraph():
    """Compiled StateGraph topology: labelled nodes, edges, Mermaid source and a theme-aware SVG.

    The SVG highlights the path taken by the most recent graph-mode run; ``last_graph_run``
    is that run's manifest, including ``node_details`` (what each node did) for the inspector.
    """
    from langgraph_app.graph import get_graph_topology

    topology = get_graph_topology()
    last = next((r for r in _recent_runs() if r.get("visited_nodes")), None)
    return {
        "topology": topology,
        "mermaid": topology["mermaid"],
        "svg": render_graph_svg(topology, visited=(last or {}).get("visited_nodes")),
        "last_graph_run": last,
    }


@app.get("/api/langgraph.svg")
def api_langgraph_svg(theme: str = Query(default="light")):
    """Standalone SVG of the compiled StateGraph (``theme=light|dark``)."""
    return Response(
        content=render_graph_svg(theme="dark" if theme.lower() == "dark" else "light"),
        media_type="image/svg+xml",
        headers={"Cache-Control": "no-store"},
    )


_GRAPH_PAGE_CSS = """
:root { --bg:#f4f7f9; --card:#ffffff; --ink:#0f172a; --muted:#64748b; --line:#e2e8f0; --code-bg:#f1f5f9;
  --accent:#0f766e; --accent-soft:#ccfbf1; --danger:#b91c1c; --danger-soft:#fef2f2; --danger-border:#dc2626;
  --blue:#2563eb; --blue-soft:#eff6ff; --purple:#7c3aed; --purple-soft:#faf5ff; --teal-soft:#f0fdfa; --dark:#0f172a; --on-dark:#ffffff; }
[data-theme="dark"] { --bg:#0b111a; --card:#111827; --ink:#f1f5f9; --muted:#94a3b8; --line:#1e293b; --code-bg:#162032;
  --accent:#14b8a6; --accent-soft:rgba(20,184,166,.16); --danger:#f87171; --danger-soft:rgba(239,68,68,.14); --danger-border:#ef4444;
  --blue:#38bdf8; --blue-soft:rgba(56,189,248,.14); --purple:#c084fc; --purple-soft:rgba(192,132,252,.14); --teal-soft:rgba(20,184,166,.08); --dark:#e2e8f0; --on-dark:#0f172a; }
html { color-scheme: light; }
html[data-theme="dark"] { color-scheme: dark; }
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, sans-serif; max-width: 1180px; margin: 0 auto; padding: 28px 20px 60px; background: var(--bg); color: var(--ink); line-height: 1.5; }
.topbar { display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px; border-bottom:1px solid var(--line); padding-bottom:16px; margin-bottom:24px; }
.actions { display:flex; gap:10px; }
h1 { margin:0; font-size:24px; }
h2 { margin:36px 0 12px; font-size:18px; color: var(--accent); }
.sub { color:var(--muted); font-size:14px; }
.btn { background:var(--accent); color:#fff; text-decoration:none; padding:9px 16px; border-radius:8px; font-weight:600; font-size:14px; border:0; cursor:pointer; }
.ghost { background:transparent; color:var(--accent); border:1px solid var(--accent); }
.stats { display:grid; grid-template-columns:repeat(auto-fit, minmax(170px,1fr)); gap:12px; margin:16px 0 8px; }
.stat { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; }
.stat .num { font-size:22px; font-weight:700; overflow:hidden; text-overflow:ellipsis; }
.stat .lbl { font-size:12px; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }
.card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:20px; }
.graph-wrap { overflow-x:auto; }
.graph-wrap svg { display:block; max-width:100%; height:auto; }
.inspector { margin-top:14px; padding:12px 14px; border:1px dashed var(--line); border-radius:10px; font-size:14px; min-height:24px; }
.inspector:empty:before { content: 'Select a node to inspect it.'; color:var(--muted); }
.legend { display:flex; flex-wrap:wrap; gap:14px; margin:12px 0 0; font-size:12px; color:var(--muted); }
.legend span { display:inline-flex; align-items:center; gap:6px; }
.legend i { width:12px; height:12px; border-radius:3px; border:2px solid var(--muted); display:inline-block; }
.legend .k-router { border-color:#b45309; } .legend .k-llm { border-color:#7c3aed; background:#f3e8ff; } .legend .k-output { border-color:var(--ink); }
.legend .k-visited { border-color:var(--accent); background:var(--teal-soft); }
.pill { display:inline-block; background:var(--accent-soft); color:var(--accent); padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; }
code { background:var(--code-bg); padding:2px 6px; border-radius:4px; font-size:12px; }
pre { background:var(--code-bg); padding:14px; border-radius:10px; overflow-x:auto; font-size:12.5px; line-height:1.5; }
table { width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--line); border-radius:10px; overflow:hidden; font-size:13px; }
th { text-align:left; padding:10px 12px; color:var(--muted); border-bottom:1px solid var(--line); font-weight:600; }
td { padding:9px 12px; border-bottom:1px solid var(--line); vertical-align:top; }
.pn-accent { fill:var(--accent); } .pn-danger { fill:var(--danger-soft); stroke:var(--danger-border); stroke-width:1.5; }
.pn-teal { fill:var(--teal-soft); stroke:var(--accent); stroke-width:1.5; } .pn-blue { fill:var(--blue-soft); stroke:var(--blue); stroke-width:1.5; }
.pn-purple { fill:var(--purple-soft); stroke:var(--purple); stroke-width:1.5; } .pn-surface { fill:var(--card); stroke:var(--muted); stroke-width:1.5; }
.pn-dark { fill:var(--dark); }
.pn-title { fill:var(--ink); font-size:12.5px; font-weight:700; } .pn-sub { fill:var(--muted); font-size:11px; }
.on-accent { fill:#fff; } .on-dark { fill:var(--on-dark); }
.pn-arrow { stroke:var(--muted); stroke-width:1.6; fill:none; }
.pn-arrow-head { fill:var(--muted); }
details summary { cursor:pointer; font-weight:600; color:var(--accent); }
"""

_GRAPH_PAGE_JS = """
(function () {
  const root = document.documentElement;
  const apply = (t) => {
    root.setAttribute("data-theme", t);
    localStorage.setItem("lsb_theme", t);
    document.getElementById("btn-theme").textContent = t === "light" ? "Dark" : "Light";
  };
  apply(localStorage.getItem("lsb_theme") ||
    (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
  document.getElementById("btn-theme").addEventListener("click", () =>
    apply(root.getAttribute("data-theme") === "light" ? "dark" : "light"));
  const esc = (s) => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const META = __NODE_META__;
  const inspector = document.getElementById("lg-inspector");
  const show = (id) => {
    const m = META[id];
    inspector.innerHTML = m
      ? `<strong>${esc(m.label)}</strong> <code>${esc(id)}</code>${m.phase ? ` <span class="pill">${esc(m.phase)}</span>` : ""}<br/>${esc(m.description)}`
      : "";
    document.querySelectorAll(".lg-node").forEach((n) => n.classList.toggle("active", n.dataset.node === id));
  };
  document.querySelectorAll(".lg-node").forEach((n) => {
    n.addEventListener("click", () => show(n.dataset.node));
    n.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); show(n.dataset.node); }
    });
  });
  document.getElementById("btn-copy-mermaid").addEventListener("click", async (e) => {
    try {
      await navigator.clipboard.writeText(document.getElementById("mermaid-src").textContent);
      e.target.textContent = "Copied!";
      setTimeout(() => (e.target.textContent = "Copy Mermaid"), 1500);
    } catch (err) { e.target.textContent = "Clipboard blocked"; }
  });
})();
"""


def _pipeline_box(x, y, w, h, cls, title, sub, title_cls="pn-title", sub_cls="pn-sub") -> str:
    cx = x + w / 2
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" class="{cls}"/>'
        f'<text x="{cx:g}" y="{y + 24}" text-anchor="middle" class="{title_cls}">{_h(title)}</text>'
        f'<text x="{cx:g}" y="{y + 41}" text-anchor="middle" class="{sub_cls}">{_h(sub)}</text>'
    )


@app.get("/graph", response_class=HTMLResponse)
def langgraph_graph():
    """Standalone, theme-aware view of the compiled StateGraph plus registry and pipelines."""
    from langgraph_app.graph import NODE_META, get_graph_topology

    topology = get_graph_topology()
    agent_names = list_agent_names()
    tool_names = list_tool_names()
    amap = get_agent_tool_map()
    llm_info = get_llm_status()
    last = next((r for r in _recent_runs() if r.get("visited_nodes")), None)
    visited = (last or {}).get("visited_nodes") or []

    agents_rows = []
    for name in agent_names:
        meta = get_agent(name)
        mapped = amap.get(name, [])
        preview = ", ".join(mapped[:5]) + (f" (+{len(mapped) - 5})" if len(mapped) > 5 else "")
        agents_rows.append(
            f"<tr><td><strong>{_h(name)}</strong></td>"
            f"<td><span class='pill'>{_h(meta.domain if meta else 'unknown')}</span></td>"
            f"<td>{_h(meta.description if meta else '')}</td>"
            f"<td><code>{_h(preview or 'none')}</code></td></tr>"
        )
    domain_rows = [
        f"<tr><td><strong>{_h(dom)}</strong></td><td>{len(tlist)}</td>"
        f"<td><code>{_h(', '.join(tlist))}</code></td></tr>"
        for dom, tlist in sorted(get_tools_by_domain().items())
    ]

    last_run_html = (
        f"<p class='sub'>Highlighted path: most recent graph-mode run"
        f" (<code>{_h(str(last['run_id'])[:8])}</code>, {_h(last.get('status', ''))}, "
        f"{int(last.get('elapsed_ms', 0))} ms) — {_h(' → '.join(visited))}</p>"
        if last else
        "<p class='sub'>No graph-mode run yet — run a question with the <strong>LangGraph</strong> mode in the "
        "<a href='/'>workbench</a> and the path it takes will be highlighted here.</p>"
    )
    node_meta_json = json.dumps(NODE_META).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LifeScienceBench — LangGraph Execution Graph</title>
<style>{_GRAPH_PAGE_CSS}{GRAPH_SVG_CSS}</style>
</head>
<body>
<div class="topbar">
  <div>
    <h1>LifeScienceBench — LangGraph Execution Graph</h1>
    <div class="sub">Compiled supervisor-agent StateGraph, tool registry &amp; safety-gated pipelines</div>
  </div>
  <div class="actions">
    <button class="btn ghost" id="btn-copy-mermaid" type="button">Copy Mermaid</button>
    <button class="btn ghost" id="btn-theme" type="button">Dark</button>
    <a class="btn" href="/">Open Research Workbench →</a>
  </div>
</div>

<div class="stats">
  <div class="stat"><div class="num">{len(agent_names)}</div><div class="lbl">Domain Agents</div></div>
  <div class="stat"><div class="num">{len(tool_names)}</div><div class="lbl">Registered Tools</div></div>
  <div class="stat"><div class="num">{len(get_tools_by_domain())}</div><div class="lbl">Science Domains</div></div>
  <div class="stat"><div class="num">{_h(llm_info['provider'])}</div><div class="lbl">{_h('Configured (' + llm_info['model'] + ')' if llm_info['configured'] else 'Offline Deterministic Mode')}</div></div>
</div>

<h2>LangGraph StateGraph</h2>
<div class="card">
  <div class="graph-wrap">{render_graph_svg(topology, visited=visited)}</div>
  {last_run_html}
  <div class="legend">
    <span><i></i> process</span><span><i class="k-router"></i> router</span><span><i class="k-llm"></i> LLM node</span>
    <span><i class="k-output"></i> output</span><span><i class="k-visited"></i> visited in last run</span>
    <span>solid = fixed edge · dashed = branch chosen at run time</span>
  </div>
  <div class="inspector" id="lg-inspector"></div>
  <details style="margin-top:16px"><summary>Mermaid source</summary>
    <pre id="mermaid-src">{_h(topology["mermaid"])}</pre>
    <p class="sub">Also available as JSON at <code>/api/langgraph</code> and as a standalone image at
    <code>/api/langgraph.svg?theme=dark</code>.</p>
  </details>
</div>

<h2>Execution Pipelines</h2>
<div class="card">
  <svg viewBox="0 0 980 280" width="100%" style="max-width:960px;display:block;margin:0 auto;" xmlns="http://www.w3.org/2000/svg">
    <defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" class="pn-arrow-head"/></marker></defs>
    {_pipeline_box(16, 106, 130, 58, "pn-accent", "Research Query", "SMILES / FASTA / FHIR", "pn-title on-accent", "pn-sub on-accent")}
    {_pipeline_box(180, 106, 140, 58, "pn-danger", "Safety Gate", "Blocks clinical actions")}
    {_pipeline_box(370, 20, 165, 54, "pn-teal", "POST /runs (Fast ReAct)", "Introspected Tool Loop (<=48 tools)")}
    {_pipeline_box(575, 20, 165, 54, "pn-surface", f"{len(tool_names)} Bench Tools", "RDKit · Bio · Clinical · RAG")}
    {_pipeline_box(370, 108, 165, 54, "pn-blue", "POST /runs/full (Deep)", "R1 Parallel Specialist Agents")}
    {_pipeline_box(575, 108, 165, 54, "pn-blue", "R2 Peer-Review Critique", "Conflicts · Gaps · Grading")}
    {_pipeline_box(370, 196, 165, 54, "pn-purple", "POST /runs/graph", "Supervisor Plan & Teams")}
    {_pipeline_box(575, 196, 165, 54, "pn-purple", "3-Reviewer Board", "Science · Methods · Data QC")}
    {_pipeline_box(790, 106, 170, 58, "pn-dark", "Synthesized Report", "Citations · Trace · Manifest", "pn-title on-dark", "pn-sub on-dark")}
    <path class="pn-arrow" d="M 146 135 L 178 135" marker-end="url(#arr)"/>
    <path class="pn-arrow" d="M 320 120 L 348 120 L 348 47 L 368 47" marker-end="url(#arr)"/>
    <path class="pn-arrow" d="M 320 135 L 368 135" marker-end="url(#arr)"/>
    <path class="pn-arrow" d="M 320 150 L 348 150 L 348 223 L 368 223" marker-end="url(#arr)"/>
    <path class="pn-arrow" d="M 535 47 L 573 47" marker-end="url(#arr)"/>
    <path class="pn-arrow" d="M 535 135 L 573 135" marker-end="url(#arr)"/>
    <path class="pn-arrow" d="M 535 223 L 573 223" marker-end="url(#arr)"/>
    <path class="pn-arrow" d="M 740 47 L 765 47 L 765 120 L 788 120" marker-end="url(#arr)"/>
    <path class="pn-arrow" d="M 740 135 L 788 135" marker-end="url(#arr)"/>
    <path class="pn-arrow" d="M 740 223 L 765 223 L 765 150 L 788 150" marker-end="url(#arr)"/>
  </svg>
</div>

<h2>Specialist Agents ({len(agent_names)})</h2>
<table>
  <tr><th>Agent</th><th>Domain</th><th>Description</th><th>Mapped Tools</th></tr>
  {''.join(agents_rows)}
</table>

<h2>Bench Tool Domains ({len(tool_names)} tools)</h2>
<table>
  <tr><th>Domain</th><th>Count</th><th>Registered Tools</th></tr>
  {''.join(domain_rows)}
</table>
<script>const __NODE_META__ = {node_meta_json};</script>
<script>{_GRAPH_PAGE_JS}</script>
</body>
</html>"""
    return HTMLResponse(content=html)

@app.get("/health")
@app.get("/api/health")
def health():
    agents = list_agent_names()
    tools = list_tool_names()
    llm_info = get_llm_status()
    return {
        "status": "ok",
        "release": APP_RELEASE,
        "provider": llm_info["provider"],
        "model": llm_info["model"],
        "llm_configured": llm_info["configured"],
        "agent_count": len(agents),
        "tool_count": len(tools),
        "agents": agents,
        "tools": tools,
        "diagnostics": get_environment_diagnostics(),
    }


@app.get("/overview")
def overview():
    """Return complete LangGraph agent & tool architecture overview."""
    amap = get_agent_tool_map()
    agents = []
    for name in list_agent_names():
        meta = get_agent(name)
        agents.append(
            {
                "name": name,
                "domain": meta.domain if meta else "unknown",
                "description": meta.description if meta else "",
                "tools": amap.get(name, []),
                "requires_llm": meta.requires_llm if meta else True,
                "is_safe_for_auto": meta.is_safe_for_auto if meta else True,
            }
        )

    llm_info = get_llm_status()
    return {
        "architecture": "Safety Gate -> LangGraph Supervisor -> 32 Domain Agents -> 134+ Bench Tools",
        "release": APP_RELEASE,
        "supervisor_llm": llm_info["model"],
        "provider": llm_info["provider"],
        "llm_configured": llm_info["configured"],
        "agents": agents,
        "tools": get_tool_catalog(),
        "agent_tool_map": amap,
        "capabilities": [
            "browser_research_workbench",
            "multi_agent_dispatch",
            "deep_3_round_peer_review",
            "langgraph_stategraph_board",
            "introspected_tool_calling",
            "direct_offline_tools",
            "rdkit_2d_svg_rendering",
            "sse_streaming",
            "hybrid_retrieval",
            "structured_ingest",
            "medical_safety_gate",
            "provenance_manifests",
        ],
    }


@app.get("/api/agents")
def api_agents():
    """Return all 32 agents grouped by research team plus curated team presets."""
    amap = get_agent_tool_map()
    agent_index: dict[str, dict[str, Any]] = {}
    for name in list_agent_names():
        meta = get_agent(name)
        agent_index[name] = {
            "name": name,
            "display_name": name.replace("_", " ").title(),
            "domain": meta.domain if meta else "unknown",
            "description": meta.description if meta else "",
            "requires_llm": meta.requires_llm if meta else True,
            "is_safe_for_auto": meta.is_safe_for_auto if meta else True,
            "tools": amap.get(name, []),
            "tool_count": len(amap.get(name, [])),
        }

    teams = []
    assigned: set[str] = set()
    for grp in TEAM_METADATA:
        members = [agent_index[a] for a in grp["agents"] if a in agent_index]
        assigned.update(grp["agents"])
        if members:
            teams.append({"id": grp["id"], "label": grp["label"], "agents": members})

    remaining = [v for k, v in agent_index.items() if k not in assigned]
    if remaining:
        teams.append({"id": "other", "label": "Additional Agents", "agents": remaining})

    return {
        "total": len(agent_index),
        "teams": teams,
        "presets": TEAM_PRESETS,
    }


@app.get("/api/tools")
def api_tools(
    domain: str | None = Query(default=None),
    q: str | None = Query(default=None),
):
    """Return introspected tool catalog with JSON schemas and curated example inputs."""
    catalog = get_tool_catalog()
    by_domain = {d: len(ts) for d, ts in sorted(get_tools_by_domain().items())}
    filtered = catalog
    if domain and domain != "all":
        filtered = [t for t in filtered if t["domain"] == domain]
    if q and q.strip():
        needle = q.strip().lower()
        filtered = [
            t
            for t in filtered
            if needle in t["name"].lower()
            or needle in t["domain"].lower()
            or needle in (t["description"] or "").lower()
        ]
    return {
        "total": len(catalog),
        "filtered": len(filtered),
        "domains": by_domain,
        "tools": filtered,
    }


@app.post("/api/tools/{tool_name}/run")
async def api_run_tool(tool_name: str, body: ToolRunRequest):
    """Execute any registered bench tool directly with typed argument coercion."""
    if get_tool(tool_name) is None:
        raise HTTPException(status_code=404, detail=f"Tool '{tool_name}' not found")

    # The Tool Lab is a typed harness, but a request typed into its optional question field gets
    # the same mandatory clinical safety gate as every other execution path.
    if body.question and tool_name != "medical_safety_gate":
        gate = await asyncio.to_thread(_check_safety_gate, body.question)
        if gate is not None:
            blocked = dict(gate)
            blocked["tool"] = tool_name
            return {"result": blocked, "elapsed_ms": 0, "svg_previews": []}

    t0 = time.time()
    theme_token = _REQUEST_THEME.set("dark" if (body.theme or "").lower() == "dark" else "light")
    try:
        result = await asyncio.to_thread(
            invoke_tool_safely, tool_name, body.args, body.question
        )
        elapsed_ms = int((time.time() - t0) * 1000)

        # Optionally render 2D molecular structure SVGs for chemistry inputs/results
        svg_previews: list[dict[str, str]] = []
        candidate_smiles: list[str] = []
        for k in ("smiles", "smiles_a", "smiles_b"):
            if body.args.get(k):
                candidate_smiles.append(str(body.args[k]).strip())
        if body.args.get("smiles_list"):
            for line in re.split(r"[\n,;]+", str(body.args["smiles_list"])):
                tok = line.strip().split()[0] if line.strip() else ""
                if tok:
                    candidate_smiles.append(tok)
        if isinstance(result.get("data"), dict):
            for k in ("canonical_smiles", "smiles"):
                if result["data"].get(k):
                    candidate_smiles.append(str(result["data"][k]))

        seen_smi: set[str] = set()
        for smi in candidate_smiles:
            if smi in seen_smi or len(svg_previews) >= 4:
                continue
            svg = _render_smiles_svg(smi, width=280, height=180)
            if svg:
                seen_smi.add(smi)
                svg_previews.append({"smiles": smi, "svg": svg})
    finally:
        _REQUEST_THEME.reset(theme_token)

    return {
        "result": result,
        "elapsed_ms": elapsed_ms,
        "svg_previews": svg_previews,
    }


@app.get("/api/chem/svg")
def api_chem_svg(
    smiles: str = Query(..., min_length=1),
    width: int = Query(default=320, ge=160, le=640),
    height: int = Query(default=210, ge=120, le=480),
    theme: str = Query(default="light"),
):
    """Render a 2D chemical structure SVG from SMILES using RDKit."""
    svg = _render_smiles_svg(smiles, width=width, height=height, theme=theme)
    if not svg:
        raise HTTPException(
            status_code=400, detail="Invalid SMILES or RDKit rendering unavailable."
        )
    return Response(content=svg, media_type="image/svg+xml")


# ── Local RAG Evidence Corpus APIs ────────────────────────────


@app.get("/api/corpus")
def api_corpus_list():
    docs = list_corpus_documents()
    return {"count": len(docs), "documents": docs}


@app.post("/api/corpus/ingest")
def api_corpus_ingest(body: CorpusIngestRequest):
    stored_name = corpus_ingest_file(body.filename, body.text)
    manifest = corpus_parse_file(stored_name, body.text)
    return {
        "status": "success",
        "stored_as": stored_name,
        "kind": manifest.get("kind", "document"),
        "sha256": manifest.get("sha256", ""),
        "metadata": manifest.get("metadata", {}),
    }


@app.post("/api/corpus/search")
def api_corpus_search(body: CorpusSearchRequest):
    chunks = retrieve_hybrid(body.query, k=body.k)
    weights = passage_weights() if chunks else {}
    items = []
    for c in chunks:
        passage, matched = passage_text(c.chunk, c.excerpt, body.query, weights)
        items.append({
            "citation": c.citation,
            "document": c.document,
            "chunk": c.chunk,
            "excerpt": c.excerpt,
            "passage": passage,
            "matched_terms": matched,
            "score": c.score,
        })
    return {"query": body.query, "count": len(items), "chunks": items}


@app.delete("/api/corpus/{filename}")
def api_corpus_delete(filename: str):
    ok = delete_corpus_document(filename)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Document '{filename}' not found")
    return {"status": "deleted", "filename": filename}


@app.get("/api/runs/recent")
def api_recent_runs():
    return {"runs": _recent_runs()}


# ── Research Execution Endpoints (Open WebUI + Workbench) ─────


@app.post("/runs")
async def run(request: RunRequest):
    """Primary research run endpoint (Fast ReAct / Multi-Agent / Direct)."""
    try:
        return await asyncio.to_thread(_execute_request, request)
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Execution failed: {exc}")


@app.post("/runs/full")
async def run_full(request: RunRequest):
    """Deep 3-round peer-reviewed multi-agent analysis."""
    try:
        deep_req = request.model_copy(update={"mode": "deep"})
        out = await asyncio.to_thread(_execute_request, deep_req)
        out["mode"] = "full"
        return out
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Execution failed: {exc}")


@app.post("/runs/graph")
async def run_graph_endpoint(request: RunRequest):
    """Run the compiled LangGraph StateGraph + 3-Reviewer Board."""
    try:
        graph_req = request.model_copy(update={"mode": "graph"})
        return await asyncio.to_thread(_execute_request, graph_req)
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Graph execution failed: {exc}")


@app.post("/api/runs/stream")
async def stream_run(request: RunRequest):
    """Live Server-Sent Events (SSE) endpoint for real-time workbench streaming."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    def _on_progress(step: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, {"type": "trace", "step": step})

    async def _worker() -> None:
        try:
            payload = await asyncio.to_thread(_execute_request, request, _on_progress)
            await queue.put({"type": "result", "payload": payload})
        except Exception as exc:
            traceback.print_exc()
            await queue.put({"type": "error", "detail": str(exc)})
        finally:
            await queue.put(None)

    async def _event_generator():
        task = asyncio.create_task(_worker())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield f"data: {json.dumps(item, default=str)}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── OpenAI-Compatible Endpoints (Open WebUI Bridge) ───────────


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    """OpenAI-compatible chat completions endpoint with optional SSE streaming."""
    question = "\n".join(m.content for m in req.messages if m.role == "user").strip()
    if not question:
        raise HTTPException(status_code=400, detail="No user message found")

    run_req = RunRequest(question=question, mode="auto")

    if req.stream:

        async def generate():
            t0 = time.time()
            chunk_id = f"chatcmpl-{uuid4().hex[:12]}"
            yield f"data: {json.dumps({'id': chunk_id, 'object': 'chat.completion.chunk', 'created': int(t0), 'model': req.model, 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': ''}, 'finish_reason': None}]})}\n\n"

            try:
                out = await asyncio.to_thread(_execute_request, run_req)
                markdown = out["markdown"]
            except Exception as exc:
                traceback.print_exc()
                yield f"data: {json.dumps({'id': chunk_id, 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': req.model, 'choices': [{'index': 0, 'delta': {'content': f'Error: {exc}'}, 'finish_reason': 'error'}]})}\n\n"
                yield "data: [DONE]\n\n"
                return

            chunk_size = 48
            for i in range(0, len(markdown), chunk_size):
                chunk = markdown[i : i + chunk_size]
                yield f"data: {json.dumps({'id': chunk_id, 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': req.model, 'choices': [{'index': 0, 'delta': {'content': chunk}, 'finish_reason': None}]})}\n\n"
                await asyncio.sleep(0.004)

            yield f"data: {json.dumps({'id': chunk_id, 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': req.model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(generate(), media_type="text/event-stream")

    try:
        out = await asyncio.to_thread(_execute_request, run_req)
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))

    return {
        "id": f"chatcmpl-{uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": out["markdown"]},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


@app.get("/v1/models")
def list_models():
    """OpenAI-compatible models list for Open WebUI and SDK discovery."""
    return {
        "object": "list",
        "data": [
            {
                "id": "lifesciencebench-research",
                "object": "model",
                "created": 1720000000,
                "owned_by": "lifesciencebench-langgraph",
            }
        ],
    }


# ── Standalone Entrypoint ─────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("LSB_HOST", "127.0.0.1")
    port = int(os.environ.get("LSB_PORT", "8010"))
    print(f"LifeScienceBench Workbench -> http://{host}:{port}/")
    uvicorn.run("langgraph_app.service:app", host=host, port=port, reload=False)
