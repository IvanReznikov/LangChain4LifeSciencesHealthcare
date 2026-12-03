# LifeScienceBench — User Manual

A practical guide to using the **32 domain agents**, **134 registered scientific tools**, and built-in **Browser Research Workbench** in `langgraph_app/`.

---

## 1. Architecture Overview

`langgraph_app/` is a multi-agent scientific research platform powered by LangGraph and FastAPI:

- **Central Bootstrap (`langgraph_app/bootstrap.py`)** automatically discovers all 32 specialist agents (7 research teams) and 134 registered bench tools across 15 domain modules.
- **Introspected Tool Registry (`langgraph_app/tools/registry.py`)** generates accurate OpenAI JSON Schemas directly from each Python tool's signature, caps auto-shortlisted tool calls safely under OpenAI's 128-tool API ceiling, and enforces safe type coercion + standardized result envelopes.
- **Mandatory Clinical Safety Gate** checks all runs up front and blocks high-impact clinical actions (diagnose, treat, prescribe, triage, dose, patient messaging).
- **Built-in Browser Research Workbench (`langgraph_app/web/`)** gives researchers an immediate visual workspace at `http://127.0.0.1:8010/` with zero external CDN dependencies — while keeping 100% Open WebUI compatibility (`/runs`, `/runs/full`, `/v1/chat/completions`, `/v1/models`).

```text
Research Question (+ optional SMILES / FASTA / CSV / FHIR)
       |
Medical Safety Gate  ──(clinical action)──> Blocked with research-only guidance
       |
       ├── Fast ReAct Tool Loop (POST /runs)         [up to 4 chained tool rounds]
       ├── Direct Deterministic Engine (offline OK)  [no LLM API key required]
       ├── Deep 3-Round Peer Review (POST /runs/full)[parallel agents -> critique -> synthesis]
       └── LangGraph StateGraph (POST /runs/graph)   [supervisor -> teams -> 3-reviewer board]
       |
Structured Markdown Report + RDKit 2D SVGs + Step-by-Step Provenance Manifest
```

---

## 2. Setup & Launch

```bash
# One-time setup from repository root
python -m venv .venv
# Windows:
.venv\Scripts\python -m pip install -r requirements.txt
# macOS / Linux:
.venv/bin/python -m pip install -r requirements.txt
```

Optional secrets go in `.env` at the repository root:

```dotenv
OPENAI_API_KEY=...        # or DEEPSEEK_API_KEY=... (auto-detected)
HF_TOKEN=...              # optional: unlocks hf_inference_run
LANGCHAIN_API_KEY=...     # optional: enables LangSmith tracing
```

Other providers are opt-in: install the matching package and select it with `LC4LSH_LLM_PROVIDER`.

```dotenv
LC4LSH_LLM_PROVIDER=groq        # + pip install langchain-groq, LC4LSH_GROQ_API_KEY (or GROQ_API_KEY)
LC4LSH_LLM_PROVIDER=anthropic   # + pip install langchain-anthropic, LC4LSH_ANTHROPIC_API_KEY (or ANTHROPIC_API_KEY)
LC4LSH_LLM_PROVIDER=ollama      # + pip install langchain-ollama, OLLAMA_BASE_URL / LC4LSH_OLLAMA_MODEL
```

All providers drive the LangGraph pipeline, the CLI and the reviewer board. The `*_knowledge` tools talk to an OpenAI-compatible chat endpoint (OpenAI, DeepSeek, Groq, Ollama); with the `anthropic` provider they abstain and point to LangGraph mode instead.

Without any key the service runs in **offline deterministic mode**: every local tool works, routing uses keyword rules, reports quote tool outputs and retrieved passages instead of an LLM narrative, and public-API tools still fetch live data.

### Launch the Browser Research Workbench (Recommended)

```bash
python -m langgraph_app.service                 # http://127.0.0.1:8010
LSB_PORT=8015 LSB_HOST=0.0.0.0 python -m langgraph_app.service   # custom bind address
```

Open **[http://127.0.0.1:8010/](http://127.0.0.1:8010/)** in your browser:

1. **Research Studio** — Ask questions, pick execution mode (`Auto / Fast`, `Direct Tools`, `LangGraph Board`, `Deep 3-Round`), choose curated Research Squads or individual agents from all 32 specialists, attach SMILES / FASTA / CSV / FHIR inputs, watch live SSE execution traces, view inline RDKit 2D structure SVGs, and export Markdown or JSON provenance manifests.
2. **Tool Lab (134 Tools)** — Browse/filter all 134 tools by domain and execution type (`Local Offline`, `Public API`, `LLM Knowledge`), click **Load Example** for curated domain presets, run any tool with auto-generated typed forms, inspect metric tiles / tables / 2D SVGs, and copy the equivalent Python snippet.
3. **Evidence Corpus (RAG)** — Ingest `.txt`, `.md`, `.fasta`, `.json`, or `.csv` documents into `data/corpus/` and test hybrid TF-IDF + character 3-gram retrieval with citation scoring. The repository ships with five example journal-club notes and SOPs; retrieval chunks by paragraph, matches topic words only (stop words and generic paper vocabulary never count) and quotes the sentence(s) that answer the question.
4. **Architecture & Diagnostics** — The *compiled* LangGraph StateGraph with the path of the last run highlighted. Click any node to see what it did in that run: the teams the router dispatched (each agent's role and wired tools) and why, every tool call of those teams with its arguments, status, timing and returned data, the tools considered but not run, what the safety gate matched, and the review/report each later node produced (the same record is in the exported provenance JSON and in `node_details` from `/api/langgraph`). Plus live Python & scientific package diagnostics, the recent-run provenance ledger and the complete 32-agent roster. The graph is also available standalone at `/graph`.

### Launch the Interactive Terminal REPL

```bash
python -m langgraph_app.main
# Or one-shot CLI query:
python -m langgraph_app.main --mode auto --question "SMILES: CC(=O)Oc1ccccc1C(=O)O"
```

---

## 3. Calling Tools from Python or REST

### From Python

```python
from langgraph_app.bootstrap import bootstrap
from langgraph_app.tools.registry import get_tool, invoke_tool_safely

bootstrap()
result = invoke_tool_safely("seq_stats", {"sequence": "ACGTAGCTTAGGCATTAAGGCTTAACGGATCC", "k": 3})
print(result["status"], result["summary"])
```

### Key HTTP Endpoints

| Method & Path | Description |
|---------------|-------------|
| `GET /` | Built-in Browser Research Workbench UI |
| `GET /graph` | Standalone view of the compiled LangGraph StateGraph + agent/tool tables |
| `GET /api/langgraph` | StateGraph topology JSON + Mermaid source + SVG, plus the last graph-mode run's manifest (`visited_nodes`, per-node `node_details`) |
| `GET /api/langgraph.svg` | Standalone StateGraph image, `theme=light` or `theme=dark` |
| `GET /health` / `GET /api/health` | Service status, LLM configuration & scientific stack diagnostics |
| `GET /api/agents` | All 32 agents grouped by team + curated squad presets |
| `GET /api/tools` | Introspected catalog of all 134 tools with JSON Schemas & examples |
| `POST /api/tools/{name}/run` | Direct typed execution of any registered tool (an individualized clinical request typed into its optional `question` field is stopped by the safety gate) |
| `GET /api/chem/svg?smiles=...` | Render RDKit 2D molecular structure SVG |
| `GET/POST/DELETE /api/corpus` | Manage & hybrid-search the local evidence corpus |
| `POST /runs` | Fast ReAct tool-calling / Direct offline / Multi-agent run |
| `POST /runs/full` | Deep 3-round peer-reviewed multi-agent synthesis |
| `POST /runs/graph` | Compiled LangGraph `StateGraph` + 3-Reviewer Board |
| `POST /api/runs/stream` | Real-time SSE trace + result stream for the Workbench UI |
| `POST /v1/chat/completions` | OpenAI-compatible chat endpoint (Open WebUI ready) |

A minimal OpenAI-compatible request (any OpenAI client works against the same endpoint):

```bash
curl -s http://127.0.0.1:8010/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "lifesciencebench-research", "messages": [{"role": "user", "content": "What is aspirin?"}], "stream": false}'
```

---

## 4. Standardized Result Envelope

Every bench tool returns the same 5-key dictionary:

| Key | Meaning |
|-----|---------|
| `tool` | Registered tool identifier |
| `status` | `success`, `none` (valid empty result), `abstain` (missing input / pending async job), `review_required`, `error`, or `blocked` (safety policy) |
| `summary` | One-line human-readable takeaway |
| `data` | Structured payload (`dict`) — metrics, lists, identifiers, URLs |
| `warnings` | Caveats and guardrails to propagate to the reader |

**Never present a result whose status is `error`, `abstain`, or `blocked` as a valid scientific answer.**

---

## 5. Tool Catalog by Domain (134 Registered Tools)

Run `get_tools_by_domain()` or browse the **Tool Lab** tab for the live schema of every tool.

### Sequences, Genomics & Structure
- `seq_stats`, `fasta_parser`, `fasta_convert`, `protein_sequence_qc`, `prot_props`, `fastq_qc`, `count_matrix_qc`, `omics_qc`
- `seq_fetch_ncbi`, `blast_search` (two-phase async RID support), `uniprot_lookup`, `string_interactions`
- `primer_design`, `crispr_guide_design`, `codon_optimize`, `binder_design`, `mhc_binding`
- `struct_fetch` (RCSB PDB / AlphaFold DB), `structure_predict` (ESMFold)
- `vcf_to_table`, `variant_annotate` (Ensembl VEP), `gnomad_frequency`, `clinvar_variant`, `rare_lof_screen`
- `prs_apply_pgs`, `finemap_abf`, `mr_two_sample`, `ensembl_xref`, `mygene_lookup`, `jaspar_motif`

### Transcriptomics & Omics
- `deg_deseq2` (PyDESeq2 bulk differential expression)
- `enrich_gsea`, `go_enrich`, `reactome_pathways`
- `scrnaseq_pipeline` (scanpy QC -> HVG -> PCA -> Leiden -> Wilcoxon markers)
- `tau_specificity`, `affinity_prot_de`

### Chemistry & Drug Discovery
- `mol_standardize`, `molecular_identity`, `chemical_similarity`, `smiles_convert`, `descriptors_fps`, `assay_curation`
- `name_to_structure`, `pubchem_query`, `chembl_query`, `chem_hazards_pubchem`
- `medchem_alerts`, `diversity_pick_maxmin`, `solubility_esol`, `druglikeness_panel`, `cns_mpo`, `boiled_egg_position`, `brics_fragments`, `conformer_ensemble`, `reaction_balance_check`
- `retrosynthesis_planner`, `spectroscopy_interpreter`, `reaction_predictor`

### Clinical & Healthcare (Research & Education Only)
- `medical_safety_gate` (blocks diagnose/treat/prescribe), `fhir_qc`, `pico_extraction`
- Target & translational biology: `target_id_opentargets`, `disease_gene_links`, `target_go_nogo`, `drug_repurposing`, `cbioportal_studies`, `oncology_evidence`, `panelapp_panels`, `monarch_phenotype`, `ols_term_search`
- Pharmacovigilance & health systems: `pgx_cpic`, `faers_signal`, `device_event_signal`, `drug_label_lookup`, `rxclass_lookup`, `rxnorm_resolve`, `drug_interaction_check`, `openfda_recalls`, `openprescribing_trends`, `clinical_tables_search`, `medlineplus_connect`, `who_gho_indicator`, `trial_search`
- Point-of-care education calculators: `renal_function` (CKD-EPI 2021 + Cockcroft-Gault), `liver_scores` (MELD-Na + Child-Pugh), `qt_correction` (4 formulas), `af_risk_scores` (CHA2DS2-VASc + HAS-BLED), `opioid_mme` (CDC 2022)

### Literature, RAG, Utilities & Hugging Face
- `lit_search` (Europe PMC), `abstract_fetch`, `bioconcept_tagging` (PubTator3), `hybrid_retrieval`, `corpus_ingest`, `nih_reporter_search`, `hs_browse`
- `table_convert`, `buffer_calc`, `code_interpreter` (allow-listed Python subprocess)
- `hf_model_search`, `hf_dataset_preview`, `hf_inference_run`, `hf_space_call`
- Plus 31 specialized domain `*_knowledge` tools backing the 32-agent roster.

---

## 6. Operational Patterns & Guardrails

- **BLAST is asynchronous.** Call once with a sequence; if NCBI's queue is busy you receive an `RID`. Re-call with `rid=<value>` to retrieve hits.
- **PGS scoring files may be network-blocked.** Pass inline `weights_csv` (`rsid,effect_allele,weight`) as an offline alternative to `pgs_id`.
- **Allow-listed code interpreter, not a sandbox.** `code_interpreter` runs the snippet in a separate Python process with a scrubbed environment (no API keys) and an AST audit that only admits math/statistics and numpy/pandas/scipy/sklearn/statsmodels imports; within them every data loader and fetcher (`read_*`, `load_*`, `fetch_*`, `dump_*`) and the known file/process/network entry points are rejected before the code runs. This is defence in depth — run genuinely untrusted code in a container.
- **Research-only clinical guardrails.** Medical tools and calculators provide structured evidence and educational calculations only — never clinical decisions. `opioid_mme` applies the CDC 2022 conversion factors (Dowell et al., MMWR Recomm Rep 2022;71[RR-3]) for overdose-risk *surveillance* only: never to convert between opioids, never for opioid-use-disorder dosing, and an entry without a frequency is flagged as a once-daily minimum rather than silently assumed.
- **Public API tools are relevance-gated.** A run only calls a public API tool whose name, description or curated example overlaps the question (at most three per team), so a generic prompt never fans out to a dozen external services. If a host fails to connect, further calls to it are skipped for a minute instead of each waiting out the timeout.
- **`lit_search` focuses a whole question.** A keyword `query` is sent to Europe PMC as given (fielded syntax allowed). A full sentence is instead reduced to its content terms, matched in titles and abstracts with the most-cited papers first, and retried once over the full text when nothing matches — the expression actually used is returned in `data.query`.
- **`boiled_egg_position` applies the two published ellipses.** The white is the region of highest probability of gastrointestinal absorption and the yolk that of brain penetration (`bbb_permeant`), both read off TPSA and WLOGP as in Daina & Zoete (2016). It is a physicochemical classification, not a measured permeability, and it does not predict P-gp substrate status.

---

## 7. Testing

```bash
# Fast offline suite: tools, schemas, service API, workbench routes, safety gates
pytest tests -m "not live and not slow"

# Live public API verification (requires internet access)
pytest tests -m live
```

---

## 8. Credits

Wrapped APIs and open-source projects belong to their respective authors and consortia: NCBI, EMBL-EBI, UniProt Consortium, PubChem (PUG-REST), ChEMBL, Open Targets, gnomAD, ClinVar, ClinicalTrials.gov, Europe PMC, PubTator3, DGIdb, CPIC, openFDA, NLM RxNorm/RxClass/Clinical Tables, WHO GHO, NIH RePORTER, cBioPortal, Genomics England PanelApp, OpenPrescribing, RCSB PDB, AlphaFold DB, EvolutionaryScale (ESMFold), IEDB, Hugging Face, RDKit, Biopython, scanpy/scverse, PyDESeq2, GSEApy, statsmodels, LangChain, and LangGraph.
