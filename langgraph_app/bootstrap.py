"""
LangGraph LifeScienceBench — Central Bootstrap & Environment Diagnostics.

Single source of truth for loading all tool modules and agent teams so
`service.py`, `graph.py`, `main.py`, CLI scripts, and tests always register
the exact same complete set of agents and tools.
"""

from __future__ import annotations

import importlib
import os
import sys
from typing import Any

_BOOTSTRAPPED = False

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

TOOL_MODULES: tuple[str, ...] = (
    "langgraph_app.tools.chemistry_tools",
    "langgraph_app.tools.biology_tools",
    "langgraph_app.tools.medical_tools",
    "langgraph_app.tools.clinical_tools",
    "langgraph_app.tools.analysis_tools",
    "langgraph_app.tools.design_tools",
    "langgraph_app.tools.utility_tools",
    "langgraph_app.tools.hf_tools",
    "langgraph_app.tools.discovery_tools",
    "langgraph_app.tools.expansion_tools",
    "langgraph_app.tools.drug_discovery_tools",
    "langgraph_app.tools.clinical_calculators",
    "langgraph_app.tools.health_system_tools",
    "langgraph_app.tools.rag_tools",
    "langgraph_app.tools.knowledge_tools",
)

AGENT_MODULES: tuple[str, ...] = (
    "langgraph_app.agents.chemistry",
    "langgraph_app.agents.biology",
    "langgraph_app.agents.medical",
    "langgraph_app.agents.literature_review",
    "langgraph_app.agents.discussion",
    "langgraph_app.agents.drug_discovery",
    "langgraph_app.agents.bioinformatics",
    "langgraph_app.agents.deep_research",
    "langgraph_app.agents.scientific_writer",
    "langgraph_app.agents.statistics_advisor",
    "langgraph_app.agents.research_planner",
    "langgraph_app.agents.literature_agents",
    "langgraph_app.agents.review_agents",
    "langgraph_app.agents.experiment_agents",
    "langgraph_app.agents.clinical_agents",
    "langgraph_app.agents.ip_agents",
    "langgraph_app.agents.communication_agents",
)

_DIAGNOSTIC_PACKAGES: tuple[tuple[str, str], ...] = (
    ("rdkit", "Cheminformatics & 2D SVG rendering"),
    ("Bio", "Biopython (chapter notebooks; codon-table reference in tests)"),
    ("scipy", "Scientific computing & statistics"),
    ("statsmodels", "Statistical modeling & FDR"),
    ("scanpy", "Single-cell RNA-seq pipeline"),
    ("pydeseq2", "Bulk RNA-seq differential expression"),
    ("gseapy", "Gene set enrichment (Enrichr)"),
    ("gradio_client", "Hugging Face GPU Spaces API"),
)


def bootstrap() -> None:
    """Import all tool and agent modules idempotently to populate registries."""
    global _BOOTSTRAPPED
    if _BOOTSTRAPPED:
        return
    for mod in TOOL_MODULES:
        importlib.import_module(mod)
    for mod in AGENT_MODULES:
        importlib.import_module(mod)
    _BOOTSTRAPPED = True


def get_llm_status() -> dict[str, Any]:
    """Return whether an LLM backend is configured (without exposing secrets)."""
    from langgraph_app.config import (
        ANTHROPIC_API_KEY,
        DEEPSEEK_API_KEY,
        DEEPSEEK_PRO_MODEL,
        GROQ_API_KEY,
        HF_TOKEN,
        LLM_PROVIDER,
        MODEL_ID,
        OLLAMA_MODEL,
        OPENAI_API_KEY,
    )

    if LLM_PROVIDER == "deepseek" and DEEPSEEK_API_KEY:
        configured = True
        model = DEEPSEEK_PRO_MODEL
    elif LLM_PROVIDER == "openai" and OPENAI_API_KEY:
        configured = True
        model = MODEL_ID
    elif LLM_PROVIDER == "groq" and GROQ_API_KEY:
        configured = True
        model = MODEL_ID
    elif LLM_PROVIDER == "anthropic" and ANTHROPIC_API_KEY:
        configured = True
        model = MODEL_ID
    elif LLM_PROVIDER == "ollama":
        configured = True
        model = OLLAMA_MODEL
    else:
        configured = bool(DEEPSEEK_API_KEY or OPENAI_API_KEY)
        model = DEEPSEEK_PRO_MODEL if DEEPSEEK_API_KEY else MODEL_ID

    return {
        "provider": LLM_PROVIDER,
        "model": model,
        "configured": configured,
        "hf_token_configured": bool(HF_TOKEN),
    }


def get_environment_diagnostics() -> dict[str, Any]:
    """Report optional scientific library availability for health/UI views."""
    packages: dict[str, dict[str, Any]] = {}
    for mod_name, role in _DIAGNOSTIC_PACKAGES:
        try:
            mod = importlib.import_module(mod_name)
            ver = None
            try:
                import importlib.metadata as md

                dist = "biopython" if mod_name == "Bio" else mod_name
                ver = md.version(dist)
            except Exception:
                ver = getattr(mod, "__version__", None) or "installed"
            packages[mod_name] = {"available": True, "version": str(ver), "role": role}
        except Exception:
            packages[mod_name] = {"available": False, "version": None, "role": role}
    return {
        "python": sys.version.split()[0],
        "llm": get_llm_status(),
        "packages": packages,
    }
