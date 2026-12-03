"""
LangGraph LifeScienceBench — Agent State schema.

CRITICAL LangGraph design rules:
1. ALL keys used across nodes must be declared in the TypedDict.
2. Conditional edge functions are READ-ONLY — mutations are NOT persisted.
3. Use `lambda old, new: new` reducer for dicts/lists replaced by nodes.
"""

from typing import Annotated, Any, Optional, TypedDict
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    # ── User input ────────────────────────────────────────────
    question: str
    messages: Annotated[list, add_messages]  # Chat history
    tool_inputs: dict[str, Any]  # Optional structured inputs: csv_text, fhir_text, fasta_text, smiles

    # ── Discovery & planning ──────────────────────────────────
    available_agents: list[str]  # Agent names discovered on startup
    available_tools: list[str]  # Tool names discovered on startup
    selected_agents: list[str]  # Supervisor-chosen agents for this run

    # ── Supervisor ────────────────────────────────────────────
    supervisor_thought: str  # Supervisor's reasoning trace
    supervisor_iteration: int  # How many times supervisor has reviewed

    # ── Execution ─────────────────────────────────────────────
    agent_outputs: Annotated[
        dict[str, Any], lambda old, new: new
    ]  # agent_name -> {tool_results, summary, ...}

    # ── RAG evidence ──────────────────────────────────────────
    evidence: list[dict[str, Any]]  # Retrieved evidence chunks

    # ── Synthesis & review ────────────────────────────────────
    synthesis: str  # Supervisor's combined synthesis
    board_review: str  # Discussion panel output
    final_report: str  # Final markdown report

    # ── Control flow ──────────────────────────────────────────
    next_action: str  # continue | stop | error | loop
    error: Optional[str]  # Error message if any
    iteration_count: int  # Safety counter
