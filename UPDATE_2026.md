# 2026 Update

> **2026 Refresh** — Modernizing the book companion repository while keeping the chapter notebooks focused and adding a full runnable agentic research workbench (`langgraph_app/`).

---

## Repository layout (current)

```text
LangChain4LifeSciencesHealthcare/
├── README.md                    # Repository overview: what's inside, quick start, use cases
├── UPDATE_2026.md               # This file — 2026 refresh changelog & architecture notes
├── LICENSE                      # MIT
├── requirements.txt             # Curated Python dependencies for bench + tests
├── pytest.ini                   # Offline / live / slow test markers
├── .github/workflows/tests.yml  # CI: offline pytest suite on every pull request
├── docs/
│   └── user_manual.md           # Full LifeScienceBench operator & API guide
├── notebooks/                   # Chapter notebooks (Chapters 2–10)
├── data/                        # Shared data: articles, datasets, local RAG corpus (example notes & SOPs)
├── langgraph_app/               # Active platform — FastAPI service, browser workbench, agents, tools
│   ├── bootstrap.py             # Central loader for all 32 agents & 134 tools + diagnostics
│   ├── service.py               # FastAPI server (Workbench UI, SSE, REST, OpenAI/OWUI bridge)
│   ├── graph.py                 # LangGraph supervisor-agent StateGraph + 3-reviewer board
│   ├── graph_view.py            # Server-rendered SVG of the compiled StateGraph (light/dark)
│   ├── inputs.py                # Detects SMILES / FASTA / CSV / FHIR attachments in a request
│   ├── main.py                  # Interactive CLI REPL
│   ├── config.py                # Dual-mode LLM & secret configuration
│   ├── state.py                 # Typed LangGraph AgentState schema
│   ├── agents/                  # 32 specialist domain agents across 7 research teams
│   ├── tools/                   # 134 registered tools (15 modules) + vendored RAG core
│   └── web/                     # Built-in zero-CDN Browser Research Workbench
├── tests/                       # Automated offline & live pytest suite
├── demo_media/                  # Demo video (dark mode, generated soundtrack) + workbench screenshots
└── images/                      # Book cover and chapter diagrams
```

### Optional Open WebUI fork integration

The `langgraph_app` service ships with its own built-in Browser Research Workbench at `http://127.0.0.1:8010/` AND maintains full compatibility with Open WebUI via `/runs`, `/runs/full`, `/v1/chat/completions`, and `/v1/models`.

To also use the custom Open WebUI execution graph panel, clone the fork separately:

```bash
git clone -b feat/execution-graph-visualization https://github.com/IvanReznikov/open-webui.git open-webui-fork
```

See [open-webui PR #27447](https://github.com/open-webui/open-webui/pull/27447) for details.

---

## What changed in 2026

The 2026 refresh modernizes the repository while keeping chapter notebooks as focused learning material:

- **LifeScienceBench Platform & Browser Workbench (`langgraph_app/`)** — Expanded from 5 prototype functions to **32 domain specialist agents** and **134 registered scientific tools** across 15 modules (`biology`, `chemistry`, `drug_discovery`, `clinical`, `clinical_calculators`, `health_system`, `medical`, `analysis`, `design`, `discovery`, `expansion`, `rag`, `utility`, `hf`, `knowledge` + shared `_http.py` and `_bench_vendor.py`).
  - **Built-in Browser Research Workbench** (`GET /`): four dedicated workspaces (Research Studio with live SSE trace streaming & inline RDKit 2D SVG molecule rendering, Tool Lab with auto-generated forms & curated presets for all 134 tools, Evidence Corpus RAG manager, and interactive Architecture & Diagnostics view).
  - **Introspected Tool Calling**: OpenAI/DeepSeek function-calling schemas are generated directly from each tool's Python signature and relevance-shortlisted safely below OpenAI's 128-tool API limit, with multi-turn ReAct execution and an automatic offline deterministic engine when no LLM key is configured.
  - **Mandatory Clinical Safety Gate**: enforces research-only guardrails across every execution path (`/runs`, `/runs/full`, `/runs/graph`, `/api/runs/stream`, `/v1/chat/completions`, and the Tool Lab's `POST /api/tools/{name}/run` whenever a question is supplied).
  - **CI & Automated Testing**: offline unit + FastAPI integration tests (`pytest tests -m "not live and not slow"`) plus opt-in live public-API verification (`pytest tests -m live`).
  - **Compiled-graph view, node inspector & demo media**: the Architecture tab and `/graph` draw the *compiled* StateGraph with the visited path of the last run (`graph_view.py`); clicking a node shows what it did — teams dispatched, every tool call with arguments/status/data, routing decisions — and the same record travels in the provenance manifest (`node_details`). `demo_media/` holds a dark-mode walkthrough video with a soundtrack synthesised in-house (no third-party audio) plus the workbench screenshots used in the README.

- **LangChain 1.0 migration** — Legacy imports (`langchain.chains`, `langchain.agents`, `langchain.chat_models`, etc.) migrated to `langchain_classic`, `langchain_core`, `langchain_openai`, and `langchain_community`.
- **Dual-mode secrets** — Notebooks and `langgraph_app` read API keys from `.env` or Colab `userdata`, never hard-coded.
- **Dependency cells** — Notebooks that need third-party packages open with an install cell (version-pinned where it matters); 58 of the 63 notebooks carry one.
- **Structured output & standardized envelopes** — Typed schemas for LLM responses and uniform 5-key envelopes for all bench tools; explicit abstention paths.
- **Evidence-first retrieval** — Citations point to stable source + chunk locators; abstain when no supporting evidence exists.
- **Safety gates** — Medical tools block clinical actions (diagnose, treat, prescribe); research-support only.
- **Run manifests** — Every run records its model, mode, tools and agents used, timings, the visited path and a per-node account of each tool call; exportable from the workbench.

---

## Notebook refresh status

All core notebooks across Chapters 2–10 have been refreshed to the shared template, alongside **29 new supplementary notebooks**:

| Chapter | Core notebooks refreshed | New notebooks created | Planned |
|---------|-------------------------|----------------------|----------|
| 2 — LLM Foundations | 6 | 2 (`tokenization`, `embeddings`) | 1 (`model_profiles`) |
| 3 — LangChain Foundations | — | 2 (`typed_tools`, `prompt_library`) | 1 (`composable_chain`) |
| 4 — RAG Systems | 1 | 5 (`ingestion`, `chunking`, `hybrid`, `claims`, `eval`) | — |
| 5 — Assistants & LangGraph | 2 | 4 (`bounded_workflow`, `research_board`, `deepagents`, `eval`) | — |
| 6 — Chemistry | 6 | 4 (`molecular_id`, `assay`, `rag`, `visualization`) | 1 (`smugs_lab`) |
| 7 — Biology | 2 | 4 (`fasta_qc`, `protein_structure`, `omics_qc`, `evidence`) | — |
| 8 — Drug Discovery | 2 | 4 (`evidence_graph`, `prioritization`, `generative_gates`, `active_learning`) | — |
| 9 — Healthcare | 1 | 4 (`fhir`, `pico`, `data_quality`, `safety_gates`) | — |
| 10 — Enterprise | 9 | 5 (`provenance`, `guardrails`, `eval_ci`, `interop`, `owui_deploy`) | — |

---

## Key practice changes (across all chapters)

| Domain | Practice |
|--------|----------|
| All | Record model, decoding params, prompt version, and latency per run |
| Chemistry | Descriptors don't establish bioactivity/toxicity; expose uncertainty and applicability domain |
| Biology | Don't infer function/pathogenicity from sequence patterns alone without labelled evidence |
| Drug Discovery | Generated molecules are hypotheses; require validation gates and human review |
| Medical | Block diagnosis, triage, dosage, prescribing, EHR writes, and patient messaging |
| RAG | Citations must point to stable source + chunk locator; abstain without support |
| Agents | Add agents only when measured decomposition improves results |
