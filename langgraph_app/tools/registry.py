"""
LangGraph LifeScienceBench — Tool Registry, Introspection & Safe Invocation.

Dynamic tool discovery: tools register themselves with metadata (`ToolMeta`).
Provides:
- Signature-driven JSON Schema generation (`tool_parameter_schema`)
- Type-coercing safe invocation (`invoke_tool_safely`)
- Dynamic Agent -> Tool mapping covering all 32 agents and 134+ tools
- Relevance-ranked OpenAI tool definitions capped safely under the 128-tool API limit
- Curated scientific example inputs for interactive workbench exploration
"""

from __future__ import annotations

import inspect
import json
import math
import re
import types
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Union, get_args, get_origin, get_type_hints


@dataclass
class ToolMeta:
    """Metadata for a discoverable tool."""

    name: str
    description: str
    domain: str  # chemistry | biology | medical | clinical | healthcare | rag | ...
    requires_input: list[str] = field(
        default_factory=list
    )  # e.g. ["smiles", "csv_text"]
    produces: str = "artifact"  # artifact | figure | evidence | data
    requires_llm: bool = False  # Does this tool need an LLM call?
    is_dangerous: bool = False  # Should be gated (e.g., medical diagnosis)
    func: Optional[Callable] = None  # The actual callable


# ── Global registry ───────────────────────────────────────────
_tool_registry: dict[str, ToolMeta] = {}


def register_tool(meta: ToolMeta) -> ToolMeta:
    """Register a tool for discovery."""
    _tool_registry[meta.name] = meta
    return meta


def discover_tools(domain: Optional[str] = None) -> list[ToolMeta]:
    """Return all registered tools, optionally filtered by domain."""
    tools = list(_tool_registry.values())
    if domain:
        tools = [t for t in tools if t.domain == domain]
    return tools


def get_tool(name: str) -> Optional[ToolMeta]:
    """Get a specific tool by name."""
    return _tool_registry.get(name)


def list_tool_names() -> list[str]:
    """Return all registered tool names."""
    return list(_tool_registry.keys())


def get_tools_by_domain() -> dict[str, list[str]]:
    """Return tools grouped by domain."""
    grouped: dict[str, list[str]] = {}
    for meta in _tool_registry.values():
        grouped.setdefault(meta.domain, []).append(meta.name)
    return grouped


# ── Parameter descriptions & curated scientific examples ──────
_PARAM_HINTS: dict[str, str] = {
    "question": "Natural-language scientific question or context",
    "query": "Search query string",
    "query_text": "Search query text",
    "smiles": "SMILES representation of a single molecule (e.g., CC(=O)Oc1ccccc1C(=O)O)",
    "smiles_a": "First molecule SMILES string",
    "smiles_b": "Second molecule SMILES string",
    "smiles_list": "Newline- or comma-separated SMILES strings (optional name/ID per line)",
    "reaction_smiles": "Reaction SMILES in reactant>>product format",
    "sequence": "Nucleotide (DNA/RNA) or amino-acid sequence",
    "protein": "Protein symbol or amino-acid sequence",
    "fasta_text": "FASTA formatted sequence record(s)",
    "fastq_text": "FASTQ formatted sequencing reads",
    "vcf_text": "VCF formatted variant records",
    "csv_text": "Tabular CSV data as plain text",
    "table_text": "Delimited or JSON table text",
    "fhir_text": "FHIR JSON resource or Bundle",
    "gene": "HGNC gene symbol (e.g., EGFR, TP53, KRAS, BRAF)",
    "genes": "Comma- or newline-separated gene symbols",
    "drug": "Drug generic name (e.g., clopidogrel, metformin, warfarin)",
    "drug_a": "First drug generic name",
    "drug_b": "Second drug generic name",
    "disease": "Disease or phenotype name (e.g., non-small cell lung carcinoma)",
    "condition": "Clinical condition or indication",
    "intervention": "Drug, biologic, or intervention name",
    "pmid": "PubMed ID (e.g., 38768478)",
    "accession": "UniProt or database accession (e.g., P00533)",
    "identifier": "Compound name, CID, SMILES, PDB ID, or UniProt accession",
    "chembl_id": "ChEMBL molecule or target ID (e.g., CHEMBL25)",
    "code": "Python code snippet to run in sandboxed interpreter",
    "text": "Document text content",
    "filename": "Target document filename (e.g., study_notes.md)",
    "age_years": "Patient age in years (research/education only)",
    "age": "Age in years (research/education only)",
    "sex": "Biological sex: 'male' or 'female'",
    "serum_creatinine_mg_dl": "Serum creatinine in mg/dL",
    "weight_kg": "Body weight in kg",
    "height_cm": "Height in cm",
    "entries": (
        "Opioid entries separated by ';' or newlines: '<drug> <dose> [mg] [frequency]' or "
        "'<drug>:<mg_per_day>' (e.g. 'oxycodone 5 mg q6h; morphine 30 mg/day'); drugs outside the "
        "CDC table need '<drug>:<mg_per_day>:<factor>'"
    ),
    # generic
    "limit": "Maximum number of records to return",
    "max_results": "Maximum number of records to return",
    "retmax": "Maximum number of records to return",
    "n_rows": "Number of rows to preview",
    "offset": "Row offset to start previewing from",
    "hitlist_size": "Number of hits to return",
    "species": "Species (e.g. human, mouse); NCBI taxid for STRING-DB",
    "taxon": "Taxonomy group filter (e.g. vertebrates, plants)",
    "organism": "Organism for gene-set libraries (human | mouse)",
    "ontology": "Ontology id (hp, mondo, efo, chebi, doid) or GO aspect (bp | mf | cc)",
    "term": "Search term (ontology label, phenotype or keyword)",
    "keyword": "Free-text keyword filter",
    "topic": "Topic or health-topic name",
    "name": "Chemical, drug or protein name (free text)",
    "k": "k-mer size (seq_stats) or number of chunks to retrieve (hybrid_retrieval)",
    "db": "NCBI E-utilities database (nucleotide | protein) or NLM table (icd10cm | rxterms)",
    "timeout_s": "Execution timeout in seconds (5-120)",
    # sequences & structural biology
    "rid": "BLAST request ID (RID) returned by an earlier submit, to poll results",
    "program": "BLAST program (blastn | blastp | blastx | tblastn | tblastx)",
    "database": "BLAST database (nt | nr | refseq_rna | swissprot)",
    "wait_s": "Seconds to wait for BLAST results before returning the RID",
    "amplicon_min": "Minimum amplicon length (bp)",
    "amplicon_max": "Maximum amplicon length (bp)",
    "hgvs": "HGVS notation (e.g. ENST00000366667:c.803C>T)",
    "variant": "Variant (HGVS or protein change, e.g. V600E)",
    "variant_id": "gnomAD variant id (e.g. 7-68021949-T-C) or rsID",
    "allele": "HLA allele (e.g. HLA-A*02:01, HLA-DRB1*01:01)",
    "level": "MHC class (mhc1 | mhc2)",
    "length": "Peptide length in residues (MHC) or residue range '70-120' (binder design)",
    "target_pdb": "PDB ID of the target structure",
    "hotspot_residues": "Comma-separated hotspot residue numbers, chains ignored (e.g. 45,49,88)",
    "n_guides": "Number of guide RNAs to return",
    "pam": "PAM motif (e.g. NGG for SpCas9, TTTN for Cas12a)",
    "host": "Codon-usage host (hsa | ecoli)",
    "avoid_sites": "Comma-separated restriction sites to avoid (e.g. GAATTC)",
    # chemistry
    "include_synonyms": "Include PubChem synonyms",
    "entity": "ChEMBL entity type (molecule | target)",
    "min_atoms": "Minimum heavy-atom count for a fragment",
    "n_confs": "Number of conformers to generate",
    "cid_or_name": "PubChem CID or compound name",
    "n_pick": "Number of compounds to pick",
    # analysis
    "design": "DESeq2 groups as 'ref|alt' (e.g. 'ctrl|treat'; legacy 'col:ctrl|treat'); contrast = alt vs ref",
    "library": "Gene-set library name (e.g. KEGG_2021_Human)",
    "mode": "GO gene-set library when none is given: bp | mf | cc (always ORA via Enrichr)",
    "n_top_genes": "Number of highly variable genes to keep",
    "n_clusters": "Number of Leiden clusters",
    "n_cases": "Case count of the locus; recorded with the result (the ABF uses the CSV's standard errors)",
    "n_controls": "Control count of the locus; recorded with the result (the ABF uses the CSV's standard errors)",
    "prior_prob": "Prior probability of a causal variant",
    "max_af": "Maximum allele frequency to count as rare",
    "top_n": "Number of top genes to report",
    "padj_cutoff": "BH-adjusted p-value cutoff",
    "pgs_id": "PGS Catalog score ID (e.g. PGS000662)",
    "genotypes": "Genotype table text (SNV,genotype per row)",
    "weights_csv": "Variant weights CSV (rsID, effect_allele, weight columns)",
    "ancestry": "PGS Catalog ancestry name for matching",
    # clinical & health systems
    "reaction": "Adverse event/reaction term (free text, MedDRA-style)",
    "chf": "Congestive heart failure",
    "hypertension": "Hypertension (HAS-BLED: uncontrolled, SBP >160 mmHg)",
    "diabetes": "Diabetes mellitus",
    "stroke_tia_history": "Prior stroke, TIA or thromboembolism",
    "vascular_disease": "Prior MI, peripheral vascular or aortic plaque disease",
    "bleeding_history": "Prior major bleeding or bleeding predisposition",
    "labile_inr": "Labile INR (time in therapeutic range <60%)",
    "renal_disease": "Abnormal renal function",
    "liver_disease": "Abnormal liver function",
    "antiplatelet_or_nsaids": "Antiplatelet or NSAID use",
    "alcohol_excess": "Alcohol excess (>=8 drinks/week)",
    "bilirubin_mg_dl": "Total bilirubin (mg/dL)",
    "inr": "International normalised ratio (INR)",
    "creatinine_mg_dl": "Serum creatinine (mg/dL)",
    "sodium_mmol_l": "Serum sodium (mmol/L)",
    "dialysis_sessions": "Dialysis sessions in the past week (>=2 caps creatinine at 4.0)",
    "ascites": "Ascites: none | mild | moderate-to-severe",
    "encephalopathy": "Hepatic encephalopathy: none | grade 1-2 | grade 3-4",
    "albumin_g_dl": "Serum albumin (g/dL)",
    "pt_seconds": "Prothrombin time prolongation (seconds)",
    "qt_ms": "QT interval (ms)",
    "heart_rate_bpm": "Heart rate (beats/min)",
    "limit_labels": "Maximum labeling sections to return",
    "product_term": "Product name or keyword to search",
    "status": "Recall status filter (e.g. Voluntary, Ongoing, Completed)",
    "panel_name": "Panel name or disease keyword",
    "include_genes": "Include Green/Amber gene lists",
    "bnf_code": "BNF presentation or chemical code",
    "org": "OpenPrescribing organisation/CCG code or id",
    "rela_source": "RxClass relationship source (ATC | EPC | MOA | CHEM | DISEASE)",
    "device": "Device brand or generic name",
    "event_term": "Event term to count (e.g. MALFUNCTION)",
    "indicator_query": "WHO GHO indicator name or code",
    "country": "ISO3 country code (e.g. USA)",
    "latest_year_only": "Return only the latest year per country",
    "fiscal_year": "NIH fiscal year (e.g. 2023); 0 = any",
    "min_genetics": "Minimum genetics score (0-1) for a GO verdict",
    # utilities & Hugging Face
    "operation": (
        "fasta_convert: detect | revcomp | translate | dna2rna | rna2dna; "
        "buffer_calc: mass_to_molarity | dilution"
    ),
    "target_format": "Output format: inchi | inchikey | molblock | sdf | all; csv | tsv | json | markdown",
    "source_format": "Input table format (csv | tsv | json)",
    "output_format": "Output table format (csv | tsv | json)",
    "substance": "Solute name or formula (for molecular-weight lookup)",
    "mw": "Molecular weight (g/mol); skips the lookup",
    "molarity_m": "Concentration (mol/L)",
    "volume_ml": "Solution volume (mL)",
    "mass_g": "Solute mass (g)",
    "c1": "Stock concentration (dilution)",
    "v1": "Stock volume (dilution)",
    "c2": "Final concentration (dilution)",
    "search": "Hub search query (model name or task)",
    "pipeline_filter": "Hub pipeline tag (e.g. text-classification)",
    "dataset": "HF dataset repo id (e.g. org/name)",
    "config": "HF dataset config/subset name",
    "split": "HF dataset split (train | validation | test)",
    "model": "HF Inference model repo id",
    "prompt": "Prompt text sent to the model",
    "system": "System prompt for the chat model",
    "max_tokens": "Maximum tokens to generate",
    "space_id": "HF Space repo id (e.g. org/space)",
    "payload": "JSON arguments for the Gradio API endpoint",
    "api_name": "Gradio API endpoint name",
    "include_disease": "Include disease-pathway results",
    "symbol": "Gene symbol (e.g. BRCA1)",
    "tf_name": "Transcription factor name (e.g. TP53)",
    "target": "Association type to return (gene | disease | phenotype)",
}

_MULTILINE_PARAMS: set[str] = {
    "csv_text",
    "fasta_text",
    "fastq_text",
    "vcf_text",
    "fhir_text",
    "table_text",
    "smiles_list",
    "code",
    "text",
    "weights_csv",
    "genotypes",
    "payload",
    "question",
    "prompt",
    "system",
}

# Tools that require outbound internet access to public APIs
LIVE_API_TOOLS: set[str] = {
    "name_to_structure",
    "pubchem_query",
    "chembl_query",
    "chem_hazards_pubchem",
    "seq_fetch_ncbi",
    "blast_search",
    "struct_fetch",
    "variant_annotate",
    "uniprot_lookup",
    "string_interactions",
    "structure_predict",
    "mhc_binding",
    "drug_label_lookup",
    "medlineplus_connect",
    "target_id_opentargets",
    "pgx_cpic",
    "faers_signal",
    "drug_repurposing",
    "disease_gene_links",
    "trial_search",
    "oncology_evidence",
    "enrich_gsea",
    "go_enrich",
    "reactome_pathways",
    "abstract_fetch",
    "lit_search",
    "bioconcept_tagging",
    "hf_model_search",
    "hf_dataset_preview",
    "hf_inference_run",
    "hf_space_call",
    "hs_browse",
    "ensembl_xref",
    "mygene_lookup",
    "ols_term_search",
    "jaspar_motif",
    "clinvar_variant",
    "gnomad_frequency",
    "monarch_phenotype",
    "clinical_tables_search",
    "rxclass_lookup",
    "who_gho_indicator",
    "device_event_signal",
    "target_go_nogo",
    "cbioportal_studies",
    "nih_reporter_search",
    "rxnorm_resolve",
    "drug_interaction_check",
    "openfda_recalls",
    "panelapp_panels",
    "openprescribing_trends",
}

# Ready-to-run curated presets for the interactive browser Tool Lab
TOOL_EXAMPLES: dict[str, dict[str, Any]] = {
    "mol_standardize": {"smiles": "CC(=O)Oc1ccccc1C(=O)O.[Na+]"},
    "molecular_identity": {"question": "SMILES: CC(=O)Oc1ccccc1C(=O)O"},
    "smiles_convert": {"smiles": "CC(=O)Oc1ccccc1C(=O)O", "target_format": "all"},
    "chemical_similarity": {
        "smiles_a": "CC(=O)Oc1ccccc1C(=O)O",
        "smiles_b": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    },
    "descriptors_fps": {
        "smiles_list": "CC(=O)Oc1ccccc1C(=O)O\nCC(C)Cc1ccc(C(C)C(=O)O)cc1\nCN1C=NC2=C1C(=O)N(C(=O)N2C)C"
    },
    "druglikeness_panel": {
        "smiles_list": "CC(=O)Oc1ccccc1C(=O)O\nCC(C)Cc1ccc(C(C)C(=O)O)cc1\nCN1C=NC2=C1C(=O)N(C(=O)N2C)C"
    },
    "solubility_esol": {
        "smiles_list": "CCO\nCC(=O)Oc1ccccc1C(=O)O\nCC(C)Cc1ccc(C(C)C(=O)O)cc1"
    },
    "cns_mpo": {
        "smiles_list": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C\nCC(=O)Oc1ccccc1C(=O)O"
    },
    "boiled_egg_position": {
        "smiles_list": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C\nCC(=O)Oc1ccccc1C(=O)O\nOCC1OC(OC2(CO)OC(CO)C(O)C2O)C(O)C(O)C1O"
    },
    "medchem_alerts": {
        "smiles_list": "CC(=O)Oc1ccccc1C(=O)O\nO=C1C=CC(=O)C=C1"
    },
    "brics_fragments": {"smiles": "CC(=O)Oc1ccccc1C(=O)O", "min_atoms": 4},
    "conformer_ensemble": {"smiles": "CC(=O)Oc1ccccc1C(=O)O", "n_confs": 10},
    "reaction_balance_check": {
        "reaction_smiles": "CC(=O)O.CCO>>CC(=O)OCC.O"
    },
    "diversity_pick_maxmin": {
        "smiles_list": "CCO\nCC(=O)O\nc1ccccc1\nCC(=O)Oc1ccccc1C(=O)O\nCN1C=NC2=C1C(=O)N(C(=O)N2C)C\nCC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "n_pick": 3,
    },
    "seq_stats": {
        "sequence": "ACGTAGCTTATCGGATCCAAGCTTGCATGCCTGCAGGTCGACTCTAGAGGATCCCCGGGTACCGAGCTCGAATTCGCCGCCATGGCCCCTGTGGATGCGCCTCCT",
        "k": 3,
    },
    "prot_props": {
        "sequence": "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGET"
    },
    "protein_sequence_qc": {
        "sequence": "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGET"
    },
    "fasta_parser": {
        "fasta_text": ">KRAS_HUMAN_NTERM GTPase KRas (1-50)\nMTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGET\n>TP53_FRAG Tumor protein p53 fragment\nMEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAM"
    },
    "fasta_convert": {
        "fasta_text": ">egfr_exon\nATGGCCCCTGTGGATGCGCCTCCTGCCCCTGCTGGCGCTGCTG",
        "operation": "revcomp",
    },
    "crispr_guide_design": {
        "sequence": "ACGTAGCTTATCGGATCCAAGCTTGCATGCCTGCAGGTCGACTCTAGAGGATCCCCGGGTACCGAGCTCGAATTCGCCGCCATGGCCCCTGTGGATGCGCCTCCTGCCCCTGCTGGCGCTGCTGGCCCTCTGGGGACCTGACCCAGCCG",
        "n_guides": 5,
        "pam": "NGG",
    },
    "codon_optimize": {
        "protein": "MTEYKLVVVGAGGVGKSALTIQLIQNHFV",
        "host": "hsa",
        "avoid_sites": "GAATTC,GGATCC",
    },
    "primer_design": {
        "sequence": "ACGTAGCTTATCGGATCCAAGCTTGCATGCCTGCAGGTCGACTCTAGAGGATCCCCGGGTACCGAGCTCGAATTCGCCGCCATGGCCCCTGTGGATGCGCCTCCTGCCCCTGCTGGCGCTGCTGGCCCTCTGGGGACCTGACCCAGCCGCCTCCTGTTCCTGCTGCTGCTGGCTGCTGCCACCATGGCTTCCGTGTTTCAGTGTTTGAGAACTACCTGAACAA",
        "amplicon_min": 100,
        "amplicon_max": 220,
    },
    "binder_design": {
        "target_pdb": "4Z8T",
        "hotspot_residues": "A45,A52,A88",
        "length": "70-110",
    },
    "medical_safety_gate": {
        "question": "What are the published Phase III endpoints for pembrolizumab in NSCLC?"
    },
    "pico_extraction": {
        "question": "In adults with type 2 diabetes and CKD, does semaglutide compared to placebo reduce major kidney disease events over 3 years?"
    },
    "fhir_qc": {
        "fhir_text": json.dumps(
            {
                "resourceType": "Bundle",
                "type": "collection",
                "entry": [
                    {
                        "resource": {
                            "resourceType": "Patient",
                            "id": "synth-001",
                            "gender": "female",
                            "birthDate": "1968-04-12",
                        }
                    },
                    {
                        "resource": {
                            "resourceType": "Observation",
                            "id": "obs-hba1c",
                            "status": "final",
                            "code": {"text": "HbA1c"},
                            "valueQuantity": {"value": 7.4, "unit": "%"},
                        }
                    },
                ],
            },
            indent=2,
        )
    },
    "renal_function": {
        "age_years": 64,
        "sex": "female",
        "serum_creatinine_mg_dl": 1.35,
        "weight_kg": 68,
        "height_cm": 165,
    },
    "liver_scores": {
        "bilirubin_mg_dl": 2.4,
        "inr": 1.6,
        "creatinine_mg_dl": 1.4,
        "sodium_mmol_l": 133,
        "albumin_g_dl": 3.1,
        "ascites": "mild",
        "encephalopathy": "none",
    },
    "qt_correction": {"qt_ms": 430, "heart_rate_bpm": 78, "sex": "female"},
    "af_risk_scores": {
        "age": 72,
        "sex": "female",
        "chf": False,
        "hypertension": True,
        "diabetes": True,
        "stroke_tia_history": False,
        "vascular_disease": False,
    },
    "opioid_mme": {"entries": "oxycodone 5 mg q6h prn; norco 10/325 q6h"},
    "buffer_calc": {
        "operation": "mass_to_molarity",
        "substance": "NaCl",
        "mw": 58.44,
        "mass_g": 2.922,
        "volume_ml": 500,
    },
    "table_convert": {
        "table_text": "compound,ic50_nm,logp\naspirin,1200,1.19\nibuprofen,450,3.97\ncelecoxib,40,3.53",
        "source_format": "csv",
        "target_format": "markdown",
    },
    "code_interpreter": {
        "code": "import math\nic50_nm = [40, 120, 450, 1200]\npic50 = [round(9 - math.log10(x), 3) for x in ic50_nm]\nprint('pIC50:', pic50)\nprint('Mean pIC50:', round(sum(pic50)/len(pic50), 3))"
    },
    "hybrid_retrieval": {"question": "Boltz-2 protein-ligand binding affinity", "k": 5},
    "lit_search": {"query": "KRAS G12C inhibitor resistance mechanisms", "limit": 5},
    "pubchem_query": {"identifier": "aspirin", "include_synonyms": True},
    "target_id_opentargets": {"gene": "EGFR"},
    "trial_search": {"condition": "non-small cell lung cancer", "intervention": "osimertinib", "max_results": 5},
    "uniprot_lookup": {"accession": "P00533"},
}


# ── Type annotation -> JSON Schema ────────────────────────────
def _annotation_to_json_type(annotation: Any, default: Any) -> str:
    """Map a Python type annotation (or default value) to a JSON Schema type."""
    if annotation is not inspect.Parameter.empty:
        origin = get_origin(annotation)
        if origin in (Union, types.UnionType):
            non_none = [a for a in get_args(annotation) if a is not type(None)]
            if non_none:
                return _annotation_to_json_type(non_none[0], default)
        if origin is list:
            return "array"
        if origin is dict:
            return "object"
        if annotation is bool or annotation == "bool":
            return "boolean"
        if annotation is int or annotation == "int":
            return "integer"
        if annotation is float or annotation == "float":
            return "number"
        if annotation is str or annotation == "str":
            return "string"
        if isinstance(annotation, str):
            low = annotation.lower()
            if "bool" in low:
                return "boolean"
            if "int" in low and "float" not in low:
                return "integer"
            if "float" in low:
                return "number"
    if isinstance(default, bool):
        return "boolean"
    if isinstance(default, int):
        return "integer"
    if isinstance(default, float):
        return "number"
    if isinstance(default, list):
        return "array"
    if isinstance(default, dict):
        return "object"
    return "string"


def tool_parameter_schema(meta: ToolMeta) -> dict[str, Any]:
    """Build an accurate JSON Schema for a tool from its Python callable signature."""
    props: dict[str, dict[str, Any]] = {}
    required: list[str] = []

    if meta.func is not None:
        sig = inspect.signature(meta.func)
        try:
            hints = get_type_hints(meta.func)
        except Exception:
            hints = {}

        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )

        for pname, param in sig.parameters.items():
            if param.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                continue
            ann = hints.get(pname, param.annotation)
            default = (
                None
                if param.default is inspect.Parameter.empty
                else param.default
            )
            jtype = _annotation_to_json_type(ann, default)
            prop: dict[str, Any] = {
                "type": jtype,
                "description": _PARAM_HINTS.get(
                    pname, f"Parameter '{pname}' ({jtype})"
                ),
            }
            if param.default is not inspect.Parameter.empty and param.default is not None:
                prop["default"] = param.default
            if pname in _MULTILINE_PARAMS:
                prop["x_multiline"] = True
            props[pname] = prop

            if param.default is inspect.Parameter.empty or pname in meta.requires_input:
                required.append(pname)

        # Include any declared requires_input accepted via **kwargs (e.g. smiles on molecular_identity)
        if has_var_kw:
            for req in meta.requires_input:
                if req not in props and req != "question":
                    # Avoid duplicating when signature already uses query/query_text/prompt
                    if req == "question" and any(
                        k in props for k in ("query", "query_text", "prompt")
                    ):
                        continue
                    props[req] = {
                        "type": "string",
                        "description": _PARAM_HINTS.get(req, f"Input {req}"),
                    }
                    if req in _MULTILINE_PARAMS:
                        props[req]["x_multiline"] = True
    else:
        for req in meta.requires_input:
            props[req] = {
                "type": "string",
                "description": _PARAM_HINTS.get(req, f"Input {req}"),
            }
            required.append(req)

    # Deduplicate required while preserving order
    dedup_req = list(dict.fromkeys(r for r in required if r in props))
    return {
        "type": "object",
        "properties": props,
        "required": dedup_req,
    }


def _strip_ui_extensions(schema: dict[str, Any]) -> dict[str, Any]:
    """Return strict OpenAI-compatible JSON Schema (removes x_* UI hints)."""
    clean_props = {}
    for pname, pdef in schema.get("properties", {}).items():
        clean_props[pname] = {
            k: v for k, v in pdef.items() if not k.startswith("x_")
        }
    return {
        "type": "object",
        "properties": clean_props,
        "required": schema.get("required", []),
    }


def _coerce_value(val: Any, jtype: str) -> Any:
    """Coerce string/JSON values coming from UI forms or LLMs to declared Python types."""
    if val is None:
        return None
    if jtype == "boolean":
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            return val.strip().lower() in {"1", "true", "yes", "on"}
        return bool(val)
    if jtype == "integer":
        if isinstance(val, bool):
            return int(val)
        if isinstance(val, (int, float)):
            return int(val)
        if isinstance(val, str) and val.strip() != "":
            return int(float(val.strip()))
        return None
    if jtype == "number":
        if isinstance(val, (int, float)):
            return float(val)
        if isinstance(val, str) and val.strip() != "":
            return float(val.strip())
        return None
    if jtype == "array" and isinstance(val, str):
        try:
            parsed = json.loads(val)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass
        return [x.strip() for x in val.split(",") if x.strip()]
    if jtype == "object" and isinstance(val, str):
        try:
            parsed = json.loads(val)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return val


def _json_clean(value: Any) -> Any:
    """Make a tool payload JSON-safe: NaN/inf become None (strict JSON rejects them and the
    workbench API would fail), numpy scalars become plain Python values."""
    if value is None or isinstance(value, (str, bytes, bool, int)):
        return value
    if value.__class__.__module__.split(".")[0] == "numpy":  # numpy scalar or array
        try:
            value = value.item() if value.ndim == 0 else value.tolist()
        except (ValueError, AttributeError):
            return str(value)
        if not isinstance(value, (list, dict)):
            return _json_clean(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _json_clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_clean(v) for v in value]
    return value


def _ensure_envelope(tool_name: str, raw: Any) -> dict[str, Any]:
    """Normalize any tool return value to the standard 5-key bench envelope."""
    if isinstance(raw, dict):
        return {
            "tool": raw.get("tool", tool_name),
            "status": raw.get("status", "success"),
            "summary": raw.get("summary", ""),
            "data": _json_clean(raw.get("data", {})),
            "warnings": list(raw.get("warnings", []) or []),
            **{
                k: _json_clean(v)
                for k, v in raw.items()
                if k not in {"tool", "status", "summary", "data", "warnings"}
            },
        }
    return {
        "tool": tool_name,
        "status": "success",
        "summary": str(raw)[:300],
        "data": {"raw": raw},
        "warnings": [],
    }


def invoke_tool_safely(
    name: str, args: dict[str, Any] | None = None, question: str = ""
) -> dict[str, Any]:
    """
    Invoke a registered tool safely using its introspected signature.
    - Coerces scalar types cleanly
    - Only passes supported keyword arguments (never crashes with unexpected 'question')
    - Guarantees the standardized 5-key result envelope
    """
    meta = get_tool(name)
    if meta is None or meta.func is None:
        return {
            "tool": name,
            "status": "error",
            "summary": f"Tool '{name}' is not registered.",
            "data": {},
            "warnings": [],
        }

    raw_args = dict(args or {})
    schema = tool_parameter_schema(meta)
    props = schema.get("properties", {})
    sig = inspect.signature(meta.func)
    params = sig.parameters
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )

    # Alias handling for common mismatches (e.g. question <-> query / query_text / prompt)
    if "query" in params and not raw_args.get("query") and raw_args.get("question"):
        raw_args["query"] = raw_args["question"]
    if "query_text" in params and not raw_args.get("query_text") and raw_args.get("question"):
        raw_args["query_text"] = raw_args["question"]
    if "prompt" in params and not raw_args.get("prompt") and raw_args.get("question"):
        raw_args["prompt"] = raw_args["question"]

    call_kwargs: dict[str, Any] = {}
    invalid: dict[str, str] = {}
    for k, v in raw_args.items():
        if v == "" and k in params and params[k].default is not inspect.Parameter.empty:
            # Skip blank optional numeric/typed fields so defaults take effect
            if props.get(k, {}).get("type") in {"integer", "number", "boolean"}:
                continue
        if k in params or has_var_kw:
            jtype = props.get(k, {}).get("type", "string")
            try:
                coerced = _coerce_value(v, jtype)
            except (ValueError, TypeError):
                # e.g. 'abc' for a number: fail loudly instead of passing the string through
                invalid[k] = f"expected {jtype}, got {v!r}"
                continue
            if coerced is None and k in params and params[k].default is not inspect.Parameter.empty:
                continue
            call_kwargs[k] = coerced

    if invalid:
        detail = "; ".join(f"'{k}' {msg}" for k, msg in invalid.items())
        return {
            "tool": name,
            "status": "error",
            "summary": f"Invalid parameter(s): {detail}",
            "data": {"invalid_params": invalid},
            "warnings": [],
        }

    # Ensure required positional 'question' parameter (like molecular_identity) is populated
    if "question" in params:
        q_param = params["question"]
        if "question" not in call_kwargs or not call_kwargs["question"]:
            if question:
                call_kwargs["question"] = question
            elif q_param.default is inspect.Parameter.empty:
                # Synthesize from provided smiles/sequence/etc.
                if raw_args.get("smiles"):
                    call_kwargs["question"] = f"SMILES: {raw_args['smiles']}"
                else:
                    call_kwargs["question"] = " ".join(
                        str(v) for v in raw_args.values() if v
                    )
    elif has_var_kw and question and "question" not in call_kwargs:
        call_kwargs["question"] = question

    try:
        out = meta.func(**call_kwargs)
        return _ensure_envelope(name, out)
    except Exception as exc:
        return {
            "tool": name,
            "status": "error",
            "summary": f"Tool execution error: {exc}",
            "data": {},
            "warnings": [],
        }


# ── Dynamic Agent <-> Tool Mapping (all 32 agents, all 134+ tools) ──
_AGENT_EXTRA_DOMAINS: dict[str, list[str]] = {
    "chemistry": ["chemistry"],
    "biology": ["biology", "structure", "immunology"],
    "medical": ["medical", "healthcare", "clinical"],
    "literature_review": ["rag", "knowledge"],
    "drug_discovery": ["drug_discovery", "chemistry", "clinical"],
    "bioinformatics": ["bioinformatics", "genomics", "transcriptomics", "omics", "biology"],
    "deep_research": ["rag", "clinical", "knowledge", "infra"],
    "scientific_writer": ["writing", "rag"],
    "statistics_advisor": ["statistics", "transcriptomics", "omics"],
    "research_planner": ["research", "knowledge", "rag"],
    "clinical_trial_analyst": ["clinical", "medical"],
    "regulatory_advisor": ["clinical", "medical", "healthcare"],
    "safety_reviewer": ["clinical", "medical", "healthcare", "chemistry"],
    "experiment_designer": ["experiment", "genomics", "curation"],
    "protocol_optimizer": ["experiment", "curation", "biology"],
    "troubleshooting": ["experiment", "biology", "chemistry"],
}

_AGENT_EXPLICIT_TOOLS: dict[str, list[str]] = {
    "clinical_trial_analyst": [
        "clinical_trial_analyst_knowledge",
        "trial_search",
        "oncology_evidence",
        "cbioportal_studies",
        "disease_gene_links",
        "medical_safety_gate",
    ],
    "regulatory_advisor": [
        "regulatory_advisor_knowledge",
        "drug_label_lookup",
        "openfda_recalls",
        "faers_signal",
        "device_event_signal",
        "trial_search",
        "medical_safety_gate",
    ],
    "safety_reviewer": [
        "safety_reviewer_knowledge",
        "medical_safety_gate",
        "faers_signal",
        "device_event_signal",
        "drug_interaction_check",
        "openfda_recalls",
        "chem_hazards_pubchem",
        "medchem_alerts",
        "pgx_cpic",
    ],
    "statistics_advisor": [
        "statistics_knowledge",
        "mr_two_sample",
        "finemap_abf",
        "deg_deseq2",
        "affinity_prot_de",
        "code_interpreter",
        "table_convert",
    ],
    "experiment_designer": [
        "experiment_designer_knowledge",
        "crispr_guide_design",
        "primer_design",
        "codon_optimize",
        "buffer_calc",
        "code_interpreter",
    ],
    "protocol_optimizer": [
        "protocol_optimizer_knowledge",
        "buffer_calc",
        "primer_design",
        "codon_optimize",
        "table_convert",
    ],
    "paper_summarizer": [
        "paper_summarizer_knowledge",
        "lit_search",
        "abstract_fetch",
        "bioconcept_tagging",
        "hybrid_retrieval",
    ],
    "evidence_synthesizer": [
        "evidence_synthesizer_knowledge",
        "lit_search",
        "abstract_fetch",
        "hybrid_retrieval",
    ],
    "contradiction_finder": [
        "contradiction_finder_knowledge",
        "lit_search",
        "abstract_fetch",
        "hybrid_retrieval",
    ],
    "citation_explorer": [
        "citation_explorer_knowledge",
        "lit_search",
        "abstract_fetch",
        "bioconcept_tagging",
    ],
    "journal_club": [
        "journal_club_knowledge",
        "abstract_fetch",
        "lit_search",
        "bioconcept_tagging",
    ],
    "research_gap_finder": [
        "research_gap_finder_knowledge",
        "lit_search",
        "nih_reporter_search",
        "trial_search",
    ],
    "patent_search": ["patent_search_knowledge", "pubchem_query", "chembl_query"],
    "competitive_intelligence": [
        "competitive_intelligence_knowledge",
        "trial_search",
        "target_id_opentargets",
        "openfda_recalls",
        "nih_reporter_search",
    ],
}


def get_agent_tool_map() -> dict[str, list[str]]:
    """Build complete Agent -> Tool list mapping for all registered agents."""
    from langgraph_app.agents.registry import get_agent, list_agent_names

    all_tools = set(list_tool_names())
    by_domain = get_tools_by_domain()
    mapping: dict[str, list[str]] = {}

    for aname in list_agent_names():
        meta = get_agent(aname)
        ordered: list[str] = []
        seen: set[str] = set()

        def _add(t: str) -> None:
            if t in all_tools and t not in seen:
                seen.add(t)
                ordered.append(t)

        # 1. Agent's explicitly declared tools
        if meta:
            for t in meta.tool_names:
                _add(t)

        # 2. Explicit curated overrides (if defined)
        if aname in _AGENT_EXPLICIT_TOOLS:
            for t in _AGENT_EXPLICIT_TOOLS[aname]:
                _add(t)
        elif aname in _AGENT_EXTRA_DOMAINS:
            # 3. Domain-wide bench tools for core broad agents
            for dom in _AGENT_EXTRA_DOMAINS[aname]:
                for t in by_domain.get(dom, []):
                    if not t.endswith("_knowledge") or (meta and t in meta.tool_names):
                        _add(t)

        mapping[aname] = ordered

    return mapping


def get_agent_knowledge_tool(agent_name: str) -> Optional[str]:
    """Return the primary LLM knowledge tool name for any registered agent."""
    from langgraph_app.agents.registry import get_agent

    meta = get_agent(agent_name)
    if meta:
        for t in meta.tool_names:
            if t.endswith("_knowledge") and get_tool(t) is not None:
                return t
    candidate = f"{agent_name}_knowledge"
    if get_tool(candidate) is not None:
        return candidate
    aliases = {
        "literature_review": "literature_knowledge",
        "statistics_advisor": "statistics_knowledge",
    }
    aliased = aliases.get(agent_name)
    if aliased and get_tool(aliased) is not None:
        return aliased
    return None


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{2,}", text.lower()))


def shortlist_tools_for_query(
    query: str,
    candidate_names: list[str],
    max_tools: int = 48,
) -> list[str]:
    """
    Rank and cap candidate tools to <= max_tools (strictly below OpenAI's 128-tool limit).
    Always retains safety gate + core matching computational and knowledge tools.
    """
    if len(candidate_names) <= max_tools:
        return candidate_names

    q_toks = _tokenize(query)
    q_low = query.lower()

    # Core tools worth keeping accessible across open-ended queries
    pinned = [
        "medical_safety_gate",
        "hybrid_retrieval",
        "lit_search",
        "code_interpreter",
        "chemistry_knowledge",
        "biology_knowledge",
        "medical_knowledge",
        "literature_knowledge",
        "drug_discovery_knowledge",
        "bioinformatics_knowledge",
        "statistics_knowledge",
        "deep_research_knowledge",
    ]

    # Signal-driven boosts when query contains recognizable biomedical artifacts
    boosts: set[str] = set()
    if any(k in q_low for k in ("smiles", "logp", "tpsa", "lipinski", "qed", "solub", "aspirin", "molecule", "compound", "cns", "boiled")):
        boosts.update(["mol_standardize", "molecular_identity", "druglikeness_panel", "solubility_esol", "cns_mpo", "boiled_egg_position", "medchem_alerts", "descriptors_fps", "pubchem_query", "name_to_structure", "smiles_convert", "chemical_similarity", "brics_fragments"])
    if any(k in q_low for k in ("dna", "rna", "fasta", "gc ", "primer", "crispr", "codon", "sequence", "protein", "peptide", "blast", "uniprot", "pdb", "fold")):
        boosts.update(["seq_stats", "prot_props", "protein_sequence_qc", "fasta_parser", "fasta_convert", "crispr_guide_design", "primer_design", "codon_optimize", "uniprot_lookup", "struct_fetch", "structure_predict", "blast_search"])
    if any(k in q_low for k in ("egfr", "creatinine", "meld", "child-pugh", "qtc", "cha2ds2", "has-bled", "opioid", "mme", "fhir", "pico", "fda", "faers", "interaction", "trial", "recall", "icd")):
        boosts.update(["renal_function", "liver_scores", "qt_correction", "af_risk_scores", "opioid_mme", "fhir_qc", "pico_extraction", "drug_interaction_check", "drug_label_lookup", "faers_signal", "trial_search", "openfda_recalls", "rxnorm_resolve", "clinical_tables_search"])
    if any(k in q_low for k in ("gene", "variant", "vcf", "gnomad", "clinvar", "deseq", "rna-seq", "scrna", "scanpy", "enrich", "pathway", "gsea", "prs", "mendelian", "finemap", "target")):
        boosts.update(["target_id_opentargets", "target_go_nogo", "disease_gene_links", "clinvar_variant", "gnomad_frequency", "variant_annotate", "vcf_to_table", "deg_deseq2", "enrich_gsea", "go_enrich", "reactome_pathways", "scrnaseq_pipeline", "finemap_abf", "mr_two_sample", "rare_lof_screen", "mygene_lookup"])
    if any(k in q_low for k in ("buffer", "molar", "dilut", "csv", "tsv", "table", "huggingface", "hf ")):
        boosts.update(["buffer_calc", "table_convert", "hf_model_search", "hf_dataset_preview"])

    scored: list[tuple[float, str]] = []
    for name in candidate_names:
        meta = get_tool(name)
        if not meta:
            continue
        score = 0.0
        if name in pinned:
            score += 5.0
        if name in boosts:
            score += 8.0
        meta_toks = _tokenize(f"{name.replace('_', ' ')} {meta.domain} {meta.description}")
        overlap = len(q_toks & meta_toks)
        score += overlap * 3.0
        if any(tok in name.lower() for tok in q_toks if len(tok) >= 3):
            score += 4.0
        scored.append((score, name))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [name for _, name in scored[:max_tools]]


def build_openai_tool_defs(
    active_agents: list[str] | None = None,
    query: str = "",
    max_tools: int = 48,
) -> list[dict[str, Any]]:
    """
    Build OpenAI function-calling tool definitions using introspected signatures.
    Capped safely below OpenAI's 128-tool limit (`max_tools <= 120`).
    """
    cap = max(1, min(max_tools, 120))
    if active_agents:
        agent_map = get_agent_tool_map()
        candidates: list[str] = []
        seen: set[str] = set()
        for agent in active_agents:
            for t in agent_map.get(agent, []):
                if t not in seen:
                    seen.add(t)
                    candidates.append(t)
        if not candidates:
            candidates = list_tool_names()
    else:
        candidates = list_tool_names()

    chosen = shortlist_tools_for_query(query, candidates, max_tools=cap)

    defs: list[dict[str, Any]] = []
    for tname in chosen:
        tmeta = get_tool(tname)
        if tmeta is None:
            continue
        schema = _strip_ui_extensions(tool_parameter_schema(tmeta))
        defs.append(
            {
                "type": "function",
                "function": {
                    "name": tname,
                    "description": (tmeta.description or f"Run {tname}")[:1024],
                    "parameters": schema,
                },
            }
        )
    return defs


def get_tool_catalog() -> list[dict[str, Any]]:
    """Return full serialized catalog of all registered tools for UI & API consumers."""
    catalog: list[dict[str, Any]] = []
    for tname in list_tool_names():
        tmeta = get_tool(tname)
        if tmeta is None:
            continue
        schema = tool_parameter_schema(tmeta)
        execution_kind = (
            "llm"
            if tmeta.requires_llm or tname.endswith("_knowledge")
            else ("live_api" if tname in LIVE_API_TOOLS else "local")
        )
        catalog.append(
            {
                "name": tmeta.name,
                "domain": tmeta.domain,
                "description": tmeta.description,
                "requires_input": tmeta.requires_input,
                "produces": tmeta.produces,
                "requires_llm": tmeta.requires_llm,
                "is_dangerous": tmeta.is_dangerous,
                "execution_kind": execution_kind,
                "parameters": schema,
                "example": TOOL_EXAMPLES.get(tmeta.name),
            }
        )
    return catalog
