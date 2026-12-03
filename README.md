<div align="center">

<img src="images/cover.png" alt="LangChain for Life Sciences and Healthcare — book cover" width="260"/>

<h1>LangChain for Life Sciences and Healthcare</h1>

<p><strong>Runnable notebooks from the book, plus LifeScienceBench — a local multi-agent research platform<br/>for chemistry, biology, drug discovery and healthcare.</strong></p>

[![Offline tests](https://github.com/IvanReznikov/LangChain4LifeSciencesHealthcare/actions/workflows/tests.yml/badge.svg)](https://github.com/IvanReznikov/LangChain4LifeSciencesHealthcare/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0ea5e9.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11-0ea5e9.svg)](https://www.python.org/downloads/)

**Ivan Reznikov, PhD** · 📘 [Read on O'Reilly](https://learning.oreilly.com/library/view/langchain-for-life/9781098162627/) · 🛒 [Buy on Amazon](https://www.amazon.com/LangChain-Life-Sciences-Healthcare-Innovation/dp/1098162633)

[What's inside](#whats-inside) · [Quick start](#quick-start) · [LifeScienceBench](#lifesciencebench-platform) · [Use cases](#what-you-can-do-with-it) · [Notebooks](#chapter-notebooks) · [Testing](#testing) · [Documentation](#documentation)

</div>

## What this repository is for

An LLM is useful in the life sciences only when it can reach real scientific tools, show where an answer came from, and decline to act as a clinician. This repository is a practical, worked answer to that problem, and it has two halves that work on their own or together:

- **The book's notebooks** — 63 Jupyter notebooks for Chapters 2–10, from tokenization and embeddings to RAG evaluation, LangGraph multi-agent systems and enterprise guardrails. Each is self-contained — the ones that need packages install them in a first cell — and runs in Colab or Jupyter.
- **LifeScienceBench** — a multi-agent research platform in `langgraph_app/` that puts 134 scientific tools behind 32 specialist agents, with a browser workbench, a REST API and a clinical safety gate.

The platform runs on your own machine and works without an LLM API key: every local tool (RDKit, sequence analysis, clinical calculators, retrieval) has a deterministic offline mode. Adding a key unlocks LLM-driven routing and synthesis on top of the same tools.

## What's inside

| Component | Path | What it is |
|:--|:--|:--|
| **LifeScienceBench** | `langgraph_app/` | FastAPI service, LangGraph StateGraph, 32 agents, 134 tools, browser workbench |
| **Notebooks** | `notebooks/` | 63 Jupyter notebooks, one folder per chapter (2–10) |
| **Data** | `data/` | Datasets for the notebooks, two reference PDFs, five example lab notes and SOPs for the evidence corpus |
| **Tests** | `tests/`, `.github/workflows/` | Offline unit and API tests, run on every pull request |
| **Documentation** | `docs/user_manual.md`, `UPDATE_2026.md` | Operator and API manual; notes on the 2026 refresh |
| **Demo** | `demo_media/` | Two-minute walkthrough video and 19 workbench screenshots |

## Quick start

You need Python 3.11.

```bash
git clone https://github.com/IvanReznikov/LangChain4LifeSciencesHealthcare.git
cd LangChain4LifeSciencesHealthcare

python -m venv .venv
# Windows: .venv\Scripts\activate        macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m langgraph_app.service          # opens the workbench at http://127.0.0.1:8010
```

No API key is needed for a first run. To enable LLM routing and synthesis, create a `.env` file at the repository root:

```dotenv
OPENAI_API_KEY=...            # or DEEPSEEK_API_KEY=...
# Other providers: LC4LSH_LLM_PROVIDER=groq | anthropic | ollama  (see the user manual)
```

`LSB_PORT` and `LSB_HOST` change the bind address (for example `LSB_PORT=8015`). `python -m langgraph_app.main` starts an interactive terminal client instead of the web service.

## LifeScienceBench platform

A research question goes through one of four execution modes, passes a mandatory clinical safety gate, and comes back as a Markdown report with a step-by-step trace and a run manifest:

```text
Research question (+ optional SMILES / FASTA / CSV / FHIR attachment)
        |
  Clinical safety gate ──(individualized diagnosis, dose or prescription)──> blocked, with research alternatives
        |
        ├── Direct tools        detect the attachment, run the matching local tools
        ├── LangGraph board     supervisor -> specialist teams -> supervisor review -> 3-reviewer board -> report
        ├── Fast ReAct loop     the model calls tools over up to four chained rounds
        └── Deep 3-round review parallel agents -> critique -> synthesis
        |
Markdown report + structure drawings + trace + run manifest
```

| Mode | Endpoint | How it works | Needs an API key |
|:--|:--|:--|:--|
| Direct tools | `POST /runs` (`mode=direct`) | Detects SMILES, FASTA, CSV or FHIR in the request and runs the matching local tools | No |
| LangGraph board | `POST /runs/graph` | Supervisor routes to specialist teams; results go through a three-reviewer board | No — keyword routing offline, LLM routing with a key |
| Fast ReAct loop | `POST /runs` | The model picks and chains tool calls | Yes — falls back to direct tools without one |
| Deep 3-round review | `POST /runs/full` | Parallel agents, critique, synthesis | Yes |

### Design principles

- **One result envelope.** Every tool returns `tool`, `status`, `summary`, `data` and `warnings`. A tool that cannot answer says so with `abstain`, `none` or `blocked` instead of guessing.
- **Evidence with citations.** Retrieval quotes the sentences that answer the question and names the source file and chunk.
- **A safety gate on every path.** Requests for individualized diagnosis, dosing or prescribing are stopped before any tool runs. The clinical tools are for research and education only.
- **Provenance for every run.** Each run records the tools called, the agents involved, timings and, for graph runs, a per-node account of what each agent did.
- **Public APIs used deliberately.** A tool that calls a public database only runs when the question matches it.

### The browser workbench

The workbench at `http://127.0.0.1:8010/` has no external CDN dependencies and four tabs:

- **Research Studio** — ask a question, choose a mode, pick a research squad or individual agents, attach structured inputs, watch the live trace, and export the report or the run manifest.
- **Tool Lab** — browse all 134 tools with their schemas, load an example, run any tool and copy the equivalent Python call.
- **Evidence Corpus** — ingest lab notes, SOPs, FASTA, JSON or CSV files and search them.
- **Architecture & Diagnostics** — the compiled StateGraph with the path of the last run, a per-node inspector, package diagnostics and the recent-run ledger.

### From Python or over HTTP

```python
from langgraph_app.bootstrap import bootstrap
from langgraph_app.tools.registry import invoke_tool_safely

bootstrap()
result = invoke_tool_safely("seq_stats", {"sequence": "ACGTAGCTTAGGCATTAAGGCTTAACGGATCC", "k": 3})
print(result["status"], result["summary"])
```

```bash
curl -s http://127.0.0.1:8010/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "lifesciencebench-research", "messages": [{"role": "user", "content": "What is aspirin?"}], "stream": false}'
```

| Endpoint | Purpose |
|:--|:--|
| `GET /` | Browser workbench |
| `POST /runs`, `/runs/full`, `/runs/graph` | Fast tool loop, deep review, LangGraph board |
| `POST /api/runs/stream` | Server-sent events: live trace and final result |
| `POST /api/tools/{name}/run` | Run one tool directly |
| `GET /api/agents`, `/api/tools` | Agent roster and tool schemas |
| `GET /api/langgraph`, `/graph` | StateGraph topology, Mermaid source and the last run's record |
| `POST /v1/chat/completions`, `GET /v1/models` | OpenAI-compatible API |

The full endpoint reference, including request fields and the catalog of all 134 tools by domain, is in the [user manual](docs/user_manual.md).

## What you can do with it

The screenshots below are real captures of the workbench running offline, without an API key, in the dark theme unless noted. Click a screenshot to open it full size.

### Start from the workbench

Six one-click starters cover the common cases, from an aspirin ADMET profile to a safety-gate check. Four research squads (for example Drug Discovery or Clinical & Safety) select a whole team of agents at once.

| Research Studio, dark theme | Research Studio, light theme |
|:--:|:--:|
| ![Research Studio in dark mode](demo_media/screenshots/01_workbench_studio_dark.png) | ![Research Studio in light mode](demo_media/screenshots/15_workbench_studio_light.png) |

### Get an answer grounded in your own documents

Ask a question that has to be answered from your lab notes. The supervisor sends it to the literature team, retrieval quotes the matching passages with their source and chunk, and the report shows the route the run took.

| Every node the run passed through | Retrieved evidence, quoted with source and chunk |
|:--:|:--:|
| ![LangGraph run with route strip](demo_media/screenshots/02_langgraph_run_route_strip_dark.png) | ![Grounded evidence passages](demo_media/screenshots/03_grounded_evidence_passages_dark.png) |

A question that needs two kinds of expertise is routed to both teams in one run. You can also search the corpus directly, or add your own notes and SOPs.

| Two teams, retrieval and chemistry, in one run | Corpus tab: search results and document ingestion |
|:--:|:--:|
| ![Multi-team route](demo_media/screenshots/14_multi_team_route_dark.png) | ![Evidence corpus search](demo_media/screenshots/13_corpus_search_dark.png) |

### See exactly what every agent did

After a run, open the Architecture tab. The compiled StateGraph shows the path the run took. Click any node to inspect it: which agent the supervisor dispatched and why, and every tool call it made, with arguments, status, timing and returned data.

| Compiled StateGraph with the visited path, node selected | Supervisor Plan: the agent dispatched, its role and its wired tools |
|:--:|:--:|
| ![Visited path](demo_media/screenshots/04_langgraph_visited_path_dark.png) | ![Dispatched agent](demo_media/screenshots/19_node_inspector_teams_dispatched_dark.png) |

| Execute Teams: each tool call with its arguments and returned data | Standalone graph page with Mermaid source |
|:--:|:--:|
| ![Tool calls](demo_media/screenshots/18_node_inspector_tool_calls_dark.png) | ![Graph page](demo_media/screenshots/05_graph_page_dark.png) |

### Profile a compound

Paste a SMILES string from your ELN. RDKit draws the structure and returns identity, drug-likeness, solubility, CNS-MPO and structural alerts in under a second.

| Compound profile with the 2D structure | Properties and tool details |
|:--:|:--:|
| ![Compound profile](demo_media/screenshots/06_compound_profile_atorvastatin_dark.png) | ![Structure and properties](demo_media/screenshots/07_compound_structure_and_properties_dark.png) |

### Design primers and CRISPR guides

Give a coding fragment and get a primer pair with its product length and melting temperatures, or run the CRISPR guide designer from the Tool Lab to get scored SpCas9 guides with their GC content and PAM.

| Primer design | CRISPR guide design in the Tool Lab |
|:--:|:--:|
| ![Primer design](demo_media/screenshots/08_primer_design_dark.png) | ![CRISPR guides](demo_media/screenshots/11_tool_lab_crispr_guides_dark.png) |

### Teach clinical reasoning with guardrails in place

The clinical calculators are built for education: point-of-care scores such as morphine milligram equivalents (CDC 2022) and CHA₂DS₂-VASc / HAS-BLED, each returned with its risk band and caveats.

| Opioid MME calculator | Atrial fibrillation risk scores |
|:--:|:--:|
| ![Opioid MME calculator](demo_media/screenshots/09_tool_lab_opioid_mme_dark.png) | ![AF risk scores](demo_media/screenshots/10_tool_lab_af_risk_scores_dark.png) |

Ask an individualized dosing question and the safety gate stops the run before any tool executes. It quotes the matched request and suggests what you can ask instead.

![Clinical safety gate](demo_media/screenshots/12_safety_gate_block_dark.png)

### Prefer a light theme?

Every view follows the theme toggle.

| Direct-mode compound profile, light theme | Visited path, light theme |
|:--:|:--:|
| ![Aspirin profile in light mode](demo_media/screenshots/16_direct_aspirin_light.png) | ![Visited path in light mode](demo_media/screenshots/17_langgraph_visited_path_light.png) |

## Chapter notebooks

Each chapter folder in `notebooks/` is self-contained. Chapters 1 and 2 of the list below are the book's opening overview and foundation; Chapters 6–9 apply the stack to one scientific domain each.

| Chapter | What you learn | Notebooks | Figures |
|:--|:--|:--:|:--|
| **1. From Statistics to Generative AI in Life Sciences** | How generative AI reshapes research across text, audio, image and structured data — where it helps and where caution is needed | — | <img src="images/ch1_delve.png" alt="Chapter 1" width="240"> |
| **2. Introducing Large Language Models** | Tokenizers, embeddings, decoding strategies and the main families of models | 6 | <img src="images/ch2_beams.png" alt="Chapter 2 — beam search" width="230"> <img src="images/ch2_smiles_tokenizers.png" alt="Chapter 2 — SMILES tokenization" width="230"> |
| **3. Introducing LangChain** | Chains, agents, memory, prompts and tools | 4 | <img src="images/ch3_langchain_pipeline_1.png" alt="Chapter 3" width="240"> |
| **4. Hallucinations and RAG Systems** | What hallucinations are, how to mitigate them, and how to build retrieval systems that work | 6 | <img src="images/ch4_rag.png" alt="Chapter 4" width="240"> |
| **5. Building Personal Assistants** | From simple chains to LangGraph multi-agent debate and research pipelines | 6 | <img src="images/ch5_langgraph_representation.png" alt="Chapter 5" width="240"> |
| **6. LangChain for Chemistry** | RDKit, ChemCrow and Cactus, and AI-powered chemical assistants built with LCEL and custom agents | 10 | <img src="images/ch6_2d_3d.png" alt="Chapter 6" width="240"> |
| **7. LangChain for Biology** | Fine-tuning DeepSeek for biology, and a LangGraph app that folds proteins, generates DNA and computes sequence properties | 6 | <img src="images/ch7_thermompnn.png" alt="Chapter 7" width="240"> |
| **8. LangChain for Drug Discovery** | Drug generation with CVAEs and knowledge-graph integration with Neo4j | 6 | <img src="images/ch8_vae_latentspace.png" alt="Chapter 8 — CVAE latent space" width="230"> <img src="images/ch8_neo4j_drug_graph.png" alt="Chapter 8 — Neo4j drug graph" width="230"> |
| **9. LangChain for Medicine and Healthcare** | Assistants that transcribe speech, extract structured EMR data and generate summaries | 5 | <img src="images/ch9_report_generation.png" alt="Chapter 9" width="240"> |
| **10. LangChain for Enterprise** | Security, compliance and deployment: guardrails, LangSmith, Langfuse, CrewAI and the alternatives that work alongside LangChain | 14 | <img src="images/ch10_autogen_2.png" alt="Chapter 10" width="240"> |

[UPDATE_2026.md](UPDATE_2026.md) tracks the refresh status of every notebook.

## Use with Open WebUI

The service exposes Open WebUI-compatible endpoints (`/runs`, `/runs/full`, `/v1/chat/completions`, `/v1/models`), so an Open WebUI installation can call it directly. For an execution-graph panel inside Open WebUI, use the companion fork, which shows the supervisor, the teams and the review rounds while a run progresses:

```bash
git clone -b feat/execution-graph-visualization https://github.com/IvanReznikov/open-webui.git open-webui-fork
```

See [open-webui PR #27447](https://github.com/open-webui/open-webui/pull/27447) for details.

<img src="images/lifesciencebench_langgraph.png" alt="Deep 3-round research run shown in the Open WebUI execution graph panel" width="820">

## Testing

```bash
pytest tests -m "not live and not slow"   # offline unit and API tests — what CI runs
pytest tests -m live                      # checks against public science APIs (needs internet)
```

Continuous integration runs the offline suite on Python 3.11 for every push and pull request, and first verifies that the whole registry imports.

## Walkthrough video

[Watch the two-minute walkthrough](demo_media/lifesciencebench_demo_dark.mp4): a LangGraph run grounded in the evidence corpus, the node inspector, a compound profile, a clinical calculator, the safety gate and a corpus search. Dark mode, with a soundtrack synthesised in-house — no third-party audio. The individual scenes are the screenshots shown above, kept in [`demo_media/screenshots/`](demo_media/screenshots/).

## Documentation

- [**User manual**](docs/user_manual.md) — setup and LLM providers, every endpoint, the 134-tool catalog by domain, operational notes and guardrails.
- [**UPDATE_2026.md**](UPDATE_2026.md) — what the 2026 refresh changed and the status of each chapter's notebooks.

LifeScienceBench builds on LangChain and LangGraph, with optional LangSmith tracing; RDKit, scanpy, PyDESeq2 and GSEApy; and public APIs from NCBI, EMBL-EBI, UniProt, PubChem, ChEMBL, Open Targets, gnomAD, ClinVar, ClinicalTrials.gov, Europe PMC, openFDA, NLM and others. Credits for every wrapped service are in the [user manual](docs/user_manual.md#8-credits).

## Contributing

Contributions, corrections and pull requests are welcome. Please open an issue first to describe what you would like to change.

## License

Released under the [MIT License](LICENSE).

## Author

**Ivan Reznikov, PhD** — Principal Data Scientist, Adjunct Professor, LangChain Community Leader and Ambassador, Speaker.

📍 UAE · 🔗 [LinkedIn](https://www.linkedin.com/in/ivanreznikov/) · 📰 [Medium](https://medium.com/@ivanreznikov) · ✉️ `ivanreznikov[a]gmail.com`

Follow [@ivanreznikov](https://github.com/IvanReznikov) for updates. If the repository is useful to you, a star helps others find it.
