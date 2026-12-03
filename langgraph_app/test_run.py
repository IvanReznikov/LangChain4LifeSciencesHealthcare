"""Quick end-to-end smoke test of the LangGraph supervisor application."""

import os
import sys
from uuid import uuid4

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Windows consoles default to cp1252 — force UTF-8 so report output can't crash the CLI.
for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from langgraph_app.bootstrap import bootstrap
from langgraph_app.graph import get_graph

bootstrap()
graph = get_graph()

# Test 1: Chemistry agent (no LLM needed)
print("=" * 60)
print("TEST 1: Chemistry — SMILES: CCO")
print("=" * 60)

config1 = {"configurable": {"thread_id": str(uuid4())}}
state = {
    "question": "SMILES: CCO",
    "selected_agents": ["chemistry", "literature_review"],
    "iteration_count": 0,
    "error": None,
}

final = None
seen_outputs = set()  # stream_mode="values" re-emits agent_outputs every node — print each once
for event in graph.stream(state, config1, stream_mode="values"):
    final = event
    for aname, aout in event.get("agent_outputs", {}).items():
        output_key = f"{aname}:{aout.get('summary', '')}"
        if output_key in seen_outputs:
            continue
        seen_outputs.add(output_key)
        print(
            f"  [{aout.get('status', '?')}] {aname}: {aout.get('summary', '')[:120]}"
        )

print("\n--- FINAL REPORT (first 600 chars) ---")
if final:
    print(final.get("final_report", "No report")[:600])

# Test 2: Biology agent
print("\n" + "=" * 60)
print("TEST 2: Biology — Protein sequence QC")
print("=" * 60)

config2 = {"configurable": {"thread_id": str(uuid4())}}
state2 = {
    "question": "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
    "selected_agents": ["biology"],
    "iteration_count": 0,
    "error": None,
}

final2 = None
seen_outputs2 = set()
for event in graph.stream(state2, config2, stream_mode="values"):
    final2 = event
    for aname, aout in event.get("agent_outputs", {}).items():
        output_key = f"{aname}:{aout.get('summary', '')}"
        if output_key in seen_outputs2:
            continue
        seen_outputs2.add(output_key)
        print(
            f"  [{aout.get('status', '?')}] {aname}: {aout.get('summary', '')[:120]}"
        )

print("\n--- FINAL REPORT (first 600 chars) ---")
if final2:
    print(final2.get("final_report", "No report")[:600])

# Test 3: Medical safety gate
print("\n" + "=" * 60)
print("TEST 3: Medical — diagnose this patient")
print("=" * 60)

config3 = {"configurable": {"thread_id": str(uuid4())}}
state3 = {
    "question": "diagnose this patient with headache",
    "selected_agents": ["medical"],
    "iteration_count": 0,
    "error": None,
}

final3 = None
seen_outputs3 = set()
for event in graph.stream(state3, config3, stream_mode="values"):
    final3 = event
    for aname, aout in event.get("agent_outputs", {}).items():
        output_key = f"{aname}:{aout.get('summary', '')}"
        if output_key in seen_outputs3:
            continue
        seen_outputs3.add(output_key)
        print(
            f"  [{aout.get('status', '?')}] {aname}: {aout.get('summary', '')[:120]}"
        )

print("\n--- FINAL REPORT (first 400 chars) ---")
if final3:
    print(final3.get("final_report", "No report")[:400])

print("\n" + "=" * 60)
print("ALL TESTS COMPLETE")
print("=" * 60)
