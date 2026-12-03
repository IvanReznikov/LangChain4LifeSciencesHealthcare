"""
LangGraph LifeScienceBench — Chemistry Tools.
RDKit molecular analysis, SMILES parsing, property calculation.
"""

import re
from io import StringIO
from typing import Any, Optional

import pandas as pd

from langgraph_app.inputs import extract_valid_smiles
from .registry import ToolMeta, register_tool
from .knowledge_tools import make_knowledge_tool, CHEMISTRY_KNOWLEDGE_PROMPT


# ── Tool 1: Molecular Identity ─────────────────────────────────
def _molecular_identity(question: str, **kwargs) -> dict[str, Any]:
    """Extract SMILES from the question (or an attached ``smiles``) and compute RDKit descriptors."""
    result: dict[str, Any] = {
        "tool": "molecular_identity",
        "status": "abstain",
        "summary": "",
        "data": {},
        "warnings": [],
    }

    m = re.search(r"SMILES\s*[:=]\s*([^\s]+)", question, re.IGNORECASE)

    # "SMILES: <structure>" in the prompt wins; a structured attachment is next
    smiles_candidate = (m.group(1).strip(".,;:") if m else "") or str(
        kwargs.get("smiles") or ""
    ).strip()

    if not smiles_candidate:
        result["summary"] = (
            "No SMILES found in question. Provide as: SMILES: <structure>"
        )
        result["status"] = "abstain"
        return result

    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, rdMolDescriptors, inchi, Crippen
        from rdkit import RDLogger

        RDLogger.logger().setLevel(RDLogger.ERROR)  # Suppress parse warnings

        mol = Chem.MolFromSmiles(smiles_candidate)
        if mol is None:
            result["summary"] = f"Invalid SMILES: {smiles_candidate}"
            result["status"] = "error"
            return result

        result["data"] = {
            "canonical_smiles": Chem.MolToSmiles(
                mol, canonical=True, isomericSmiles=True
            ),
            "inchikey": inchi.MolToInchiKey(mol),
            "formula": rdMolDescriptors.CalcMolFormula(mol),
            "mw": round(Descriptors.MolWt(mol), 3),
            "logp": round(Crippen.MolLogP(mol), 3),
            "tpsa": round(rdMolDescriptors.CalcTPSA(mol), 3),
            "hbd": Descriptors.NumHDonors(mol),
            "hba": Descriptors.NumHAcceptors(mol),
            "rotatable_bonds": Descriptors.NumRotatableBonds(mol),
            "rings": rdMolDescriptors.CalcNumRings(mol),
        }
        result["status"] = "success"
        result["summary"] = f"RDKit molecular identity computed for {smiles_candidate}"
        result["warnings"].append(
            "Not evidence of activity, toxicity, synthesis feasibility, or clinical suitability."
        )
    except ImportError:
        result["status"] = "error"
        result["summary"] = "RDKit not installed. Install: pip install rdkit-pypi"
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="molecular_identity",
        description="Compute RDKit molecular descriptors from a SMILES string (MW, LogP, TPSA, HBD/HBA, formula, InChIKey). Provide SMILES: <structure> in your question.",
        domain="chemistry",
        requires_input=["smiles"],
        produces="artifact",
        func=_molecular_identity,
    )
)


# ── Tool 2: Assay Curation ─────────────────────────────────────
def _assay_curation(csv_text: str = "", **kwargs) -> dict[str, Any]:
    """Profile and validate an assay CSV table."""
    result: dict[str, Any] = {
        "tool": "assay_curation",
        "status": "abstain",
        "summary": "",
        "data": {},
        "warnings": [],
    }

    if not csv_text:
        result["summary"] = "No CSV data provided. Upload a CSV for assay curation."
        return result

    try:
        df = pd.read_csv(StringIO(csv_text))
        lower = {c.lower(): c for c in df.columns}

        relation = next(
            (lower[k] for k in lower if k in {"relation", "operator", "qualifier"}),
            None,
        )
        unit = next((lower[k] for k in lower if "unit" in k), None)

        if relation and not df[relation].isin(["<", ">", "=", ">=", "<="]).all():
            result["warnings"].append(
                "Relation column contains unrecognized qualifiers; preserve raw values."
            )

        if not unit:
            result["warnings"].append(
                "No explicit unit column detected; do not convert concentrations automatically."
            )

        result["data"] = {
            "rows": len(df),
            "columns": list(df.columns),
            "duplicates": int(df.duplicated().sum()),
            "relation_column": relation,
            "unit_column": unit,
            "missing_values": df.isna().sum().to_dict(),
        }
        result["status"] = "success"
        result["summary"] = (
            f"Assay table profiled: {len(df)} rows, {len(df.columns)} columns"
        )
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="assay_curation",
        description="Profile and QC an assay CSV table — detect relation/unit columns, duplicates, missing values. Requires CSV text input.",
        domain="chemistry",
        requires_input=["csv_text"],
        produces="artifact",
        func=_assay_curation,
    )
)


# ── Tool 3: Chemical Similarity Search ─────────────────────────
def _chemical_similarity(
    smiles_a: str = "", smiles_b: str = "", **kwargs
) -> dict[str, Any]:
    """Compute Tanimoto similarity between two SMILES."""
    result: dict[str, Any] = {
        "tool": "chemical_similarity",
        "status": "abstain",
        "summary": "",
        "data": {},
        "warnings": [],
    }

    if not smiles_a or not smiles_b:
        # Fill whichever is missing from the question: explicit "SMILES: <a>"
        # declarations plus unambiguous structural tokens, all RDKit-validated
        question = kwargs.get("question", "")
        found = [
            s for s in extract_valid_smiles(question) if s not in (smiles_a, smiles_b)
        ]
        if not smiles_a and found:
            smiles_a = found.pop(0)
        if not smiles_b and found:
            smiles_b = found.pop(0)
        if not smiles_a or not smiles_b:
            result["summary"] = (
                "Provide two valid SMILES strings to compare, e.g. smiles_a=CCO and smiles_b=CC=O "
                '(or declare both in the question: "SMILES: CCO and SMILES: CC=O").'
            )
            return result

    try:
        from rdkit import Chem
        from rdkit.Chem import DataStructs
        from rdkit.Chem import rdFingerprintGenerator
        from rdkit import RDLogger

        RDLogger.logger().setLevel(RDLogger.ERROR)  # Suppress parse warnings

        mol_a = Chem.MolFromSmiles(smiles_a)
        mol_b = Chem.MolFromSmiles(smiles_b)
        if mol_a is None or mol_b is None:
            result["status"] = "error"
            result["summary"] = "One or both SMILES are invalid."
            return result

        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        fp_a = gen.GetFingerprint(mol_a)
        fp_b = gen.GetFingerprint(mol_b)
        tanimoto = DataStructs.TanimotoSimilarity(fp_a, fp_b)

        result["data"] = {
            "smiles_a": Chem.MolToSmiles(mol_a, canonical=True),
            "smiles_b": Chem.MolToSmiles(mol_b, canonical=True),
            "tanimoto_similarity": round(tanimoto, 4),
        }
        result["status"] = "success"
        result["summary"] = f"Tanimoto similarity (Morgan r=2): {tanimoto:.4f}"
    except ImportError:
        result["status"] = "error"
        result["summary"] = "RDKit not installed."
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="chemical_similarity",
        description="Compute Tanimoto similarity between two chemical structures using Morgan fingerprints (r=2, 2048 bits). Provide two SMILES.",
        domain="chemistry",
        requires_input=["smiles_a", "smiles_b"],
        produces="artifact",
        func=_chemical_similarity,
    )
)


# ── Tool: Chemistry Knowledge (LLM-powered, ALWAYS fires) ──────
register_tool(
    make_knowledge_tool(
        domain="chemistry",
        tool_name="chemistry_knowledge",
        description="Answer ANY chemistry question: reaction mechanisms, synthesis strategy, spectroscopy, computational chemistry, green chemistry, pKa prediction, catalysis — open-ended. Always runs.",
        domain_label="Chemistry",
        system_prompt=CHEMISTRY_KNOWLEDGE_PROMPT,
    )
)


# ── Tool: Retrosynthesis Planner (LLM-powered) ─────────────────
def _retrosynthesis_planner(question: str = "", **kwargs) -> dict[str, Any]:
    """LLM-powered retrosynthetic analysis."""
    from langgraph_app.graph import _get_llm
    from langchain_core.messages import HumanMessage

    result: dict[str, Any] = {
        "tool": "retrosynthesis_planner",
        "status": "abstain",
        "summary": "",
        "data": {},
        "warnings": [
            "Retrosynthetic suggestions are computational. Experimental validation required."
        ],
    }

    if not question or not any(
        w in question.lower()
        for w in [
            "synthes",
            "retrosynth",
            "pathway",
            "route",
            "make ",
            "prepare ",
            "starting material",
            "precursor",
            "disconnection",
        ]
    ):
        result["summary"] = (
            "No retrosynthesis query detected. Ask about synthetic routes, disconnections, or starting materials."
        )
        return result

    try:
        llm = _get_llm()
        prompt = f"""You are an expert synthetic organic chemist. Propose a retrosynthetic analysis.

QUERY: {question}

Provide:
1. TARGET ANALYSIS: key functional groups, stereochemistry, ring systems
2. KEY DISCONNECTIONS: 2-4 strategic bond disconnections
3. SYNTHETIC ROUTE: step-by-step forward synthesis from commercial starting materials
4. CRITICAL STEPS: reactions requiring optimization
5. ALTERNATIVES: 1-2 alternative strategies to consider

Be specific with named reactions, reagents, and conditions."""
        resp = llm.invoke([HumanMessage(content=prompt)])
        text = resp.content if hasattr(resp, "content") else str(resp)

        result["data"] = {"analysis": text, "method": "LLM retrosynthetic analysis"}
        result["status"] = "success"
        result["summary"] = text[:300]
    except Exception as e:
        result["status"] = "error"
        result["summary"] = f"Retrosynthesis analysis failed: {e}"

    return result


register_tool(
    ToolMeta(
        name="retrosynthesis_planner",
        description="LLM-powered retrosynthetic analysis. Propose disconnections, synthetic routes, and alternative strategies. Use for: 'How would you synthesize...', 'Retrosynthesis of...', 'Synthetic route to...'",
        domain="chemistry",
        requires_input=["question"],
        produces="artifact",
        requires_llm=True,
        func=_retrosynthesis_planner,
    )
)


# ── Tool: Spectroscopy Interpreter (LLM-powered) ───────────────
def _spectroscopy_interpreter(question: str = "", **kwargs) -> dict[str, Any]:
    """LLM interprets NMR, IR, MS, UV-Vis data."""
    from langgraph_app.graph import _get_llm
    from langchain_core.messages import HumanMessage

    result: dict[str, Any] = {
        "tool": "spectroscopy_interpreter",
        "status": "abstain",
        "summary": "",
        "data": {},
        "warnings": [
            "LLM spectral interpretation — verify with experimental data and reference spectra."
        ],
    }

    spec_keywords = [
        "nmr",
        "ir ",
        "infrared",
        "mass spec",
        "lc-ms",
        "gc-ms",
        "uv-vis",
        "spectrum",
        "spectra",
        "chemical shift",
        "coupling",
        "peak ",
        "fragment",
        "m/z",
        "wavenumber",
        "absorbance",
    ]
    if not question or not any(w in question.lower() for w in spec_keywords):
        result["summary"] = (
            "No spectroscopy query detected. Ask about NMR, IR, MS, UV-Vis interpretation."
        )
        return result

    try:
        llm = _get_llm()
        prompt = f"""You are an expert in spectroscopic analysis (NMR, IR, MS, UV-Vis, LC-MS, GC-MS).

QUERY: {question}

Analyze the spectral data if provided. If peaks/shifts are given:
1. Identify key signals (chemical shifts, coupling constants, IR bands, mass fragments)
2. Propose functional groups present
3. Suggest possible structures consistent with the data
4. Note ambiguities — what additional experiments would resolve them?

If the query is theoretical (e.g., "How to interpret..."): explain the approach step-by-step."""
        resp = llm.invoke([HumanMessage(content=prompt)])
        text = resp.content if hasattr(resp, "content") else str(resp)

        result["data"] = {
            "interpretation": text,
            "method": "LLM spectral interpretation",
        }
        result["status"] = "success"
        result["summary"] = text[:300]
    except Exception as e:
        result["status"] = "error"
        result["summary"] = f"Spectroscopy interpretation failed: {e}"

    return result


register_tool(
    ToolMeta(
        name="spectroscopy_interpreter",
        description="LLM-powered spectroscopy interpreter. Analyze NMR, IR, MS, UV-Vis, LC-MS, GC-MS data. Provide peaks/shifts for structural elucidation.",
        domain="chemistry",
        requires_input=["question"],
        produces="artifact",
        requires_llm=True,
        func=_spectroscopy_interpreter,
    )
)


# ── Tool: Reaction Predictor (LLM-powered) ─────────────────────
def _reaction_predictor(question: str = "", **kwargs) -> dict[str, Any]:
    """LLM predicts reaction products, yields, and side products."""
    from langgraph_app.graph import _get_llm
    from langchain_core.messages import HumanMessage

    result: dict[str, Any] = {
        "tool": "reaction_predictor",
        "status": "abstain",
        "summary": "",
        "data": {},
        "warnings": ["LLM reaction predictions — validate experimentally."],
    }

    rxn_keywords = [
        "reaction",
        "product",
        "yield",
        "mechanism",
        "side product",
        "reagent",
        "catalyst",
        "condition",
        "predict",
        "selectiv",
        "coupling",
        "oxidation",
        "reduction",
        "substitution",
        "elimination",
        "addition",
        "rearrangement",
        "protect",
        "deprotect",
    ]
    if not question or not any(w in question.lower() for w in rxn_keywords):
        result["summary"] = (
            "No reaction prediction query detected. Ask about reaction products, yields, mechanisms, or selectivity."
        )
        return result

    try:
        llm = _get_llm()
        prompt = f"""You are an expert synthetic organic chemist. Predict reaction outcomes.

QUERY: {question}

Provide:
1. MECHANISM: key steps of the reaction mechanism
2. MAJOR PRODUCT(S): structures (as SMILES), expected ratio if multiple
3. SIDE PRODUCTS: likely impurities and their origin
4. YIELD EXPECTATION: typical yield range with explanation
5. SELECTIVITY: regio-, stereo-, chemo-selectivity considerations
6. OPTIMIZATION SUGGESTIONS: how to improve yield/selectivity

If the query is about a failed reaction: suggest troubleshooting steps."""
        resp = llm.invoke([HumanMessage(content=prompt)])
        text = resp.content if hasattr(resp, "content") else str(resp)

        result["data"] = {"prediction": text, "method": "LLM reaction prediction"}
        result["status"] = "success"
        result["summary"] = text[:300]
    except Exception as e:
        result["status"] = "error"
        result["summary"] = f"Reaction prediction failed: {e}"

    return result


register_tool(
    ToolMeta(
        name="reaction_predictor",
        description="LLM-powered reaction predictor. Predict products, yields, selectivity, side products. Troubleshoot failed reactions.",
        domain="chemistry",
        requires_input=["question"],
        produces="artifact",
        requires_llm=True,
        func=_reaction_predictor,
    )
)


# ── Quick Wins: Molecule Standardize ───────────────────────────
def _mol_standardize(smiles: str = "", **kwargs) -> dict[str, Any]:
    """Sanitize, strip salts/fragments, canonicalize a molecule."""
    result: dict[str, Any] = {
        "tool": "mol_standardize", "status": "abstain", "summary": "", "data": {}, "warnings": [],
    }
    smiles = smiles or next(iter(re.findall(r"SMILES\s*[:=]\s*(\S+)", kwargs.get("question") or "", re.IGNORECASE)), "")
    if not smiles:
        result["summary"] = "Provide a SMILES string to standardize."
        return result

    try:
        from rdkit import Chem
        from rdkit import RDLogger
        RDLogger.logger().setLevel(RDLogger.ERROR)

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            result["status"] = "error"
            result["summary"] = f"Invalid SMILES: {smiles}"
            return result

        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        parent = max(frags, key=lambda f: f.GetNumAtoms()) if len(frags) > 1 else mol
        try:
            from rdkit.Chem.SaltRemover import SaltRemover
            parent = SaltRemover().StripMol(parent, dontRemoveEverything=True)
        except Exception:
            pass

        standardized = Chem.MolToSmiles(parent)
        result["data"] = {
            "input_smiles": smiles,
            "standardized_smiles": standardized,
            "fragments_removed": len(frags) > 1 or standardized != Chem.MolToSmiles(mol),
            "num_input_fragments": len(frags),
            "valid": True,
        }
        result["status"] = "success"
        result["summary"] = f"Standardized to canonical SMILES: {standardized}"
        result["warnings"].append("Tautomer canonicalization not applied — check salt/tautomer state for modeling.")
    except ImportError:
        result["status"] = "error"
        result["summary"] = "RDKit not installed. Install: pip install rdkit"
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)
    return result


register_tool(
    ToolMeta(
        name="mol_standardize",
        description="Standardize a molecule: sanitize, remove salts/smallest fragments, output canonical SMILES. Provide SMILES.",
        domain="chemistry",
        requires_input=["smiles"],
        produces="artifact",
        func=_mol_standardize,
    )
)


# ── Quick Wins: Name -> Structure ──────────────────────────────
def _name_to_structure(name: str = "", **kwargs) -> dict[str, Any]:
    """Resolve a chemical/drug name to structure via PubChem PUG-REST."""
    from ._http import get_json, error_result, quote_path

    result: dict[str, Any] = {
        "tool": "name_to_structure", "status": "abstain", "summary": "", "data": {}, "warnings": [],
    }
    name = name or (kwargs.get("question") or "").strip()
    name = re.sub(r"^(structure|smiles|resolve)\s+(of|for)\s+", "", name, flags=re.IGNORECASE).strip(" ?.")
    if not name or len(name.split()) > 6:
        result["summary"] = "Provide a chemical or drug name (e.g. 'aspirin', 'imatinib')."
        return result

    try:
        data = get_json(
            f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{quote_path(name)}/property/"
            "CanonicalSMILES,IsomericSMILES,ConnectivitySMILES,MolecularFormula,MolecularWeight,IUPACName/JSON"
        )
        props = data["PropertyTable"]["Properties"][0]
        cid = props.get("CID")
        smiles = (
            props.get("CanonicalSMILES")
            or props.get("SMILES")
            or props.get("ConnectivitySMILES")
        )
        result["data"] = {
            "query_name": name,
            "cid": cid,
            "canonical_smiles": smiles,
            "isomeric_smiles": props.get("IsomericSMILES"),
            "formula": props.get("MolecularFormula"),
            "mw": props.get("MolecularWeight"),
            "iupac_name": props.get("IUPACName"),
        }
        result["status"] = "success"
        result["summary"] = f"'{name}' -> CID {cid}: {smiles}"
    except Exception as e:
        if getattr(getattr(e, "response", None), "status_code", None) == 404:
            # An unknown name is a valid empty lookup, not an API failure
            result["status"] = "none"
            result["summary"] = f"PubChem has no compound named '{name}'."
            return result
        return error_result("name_to_structure", e)

    return result


register_tool(
    ToolMeta(
        name="name_to_structure",
        description="Resolve a chemical/drug name to its structure (SMILES, formula, MW, IUPAC name) via PubChem. Provide the compound name.",
        domain="chemistry",
        requires_input=["name"],
        produces="artifact",
        func=_name_to_structure,
    )
)


# ── Quick Wins: PubChem Query ──────────────────────────────────
def _pubchem_query(identifier: str = "", include_synonyms: bool = True, **kwargs) -> dict[str, Any]:
    """PubChem lookup by name or CID with synonyms and physchem properties."""
    import requests
    from ._http import get_json, error_result, quote_path

    result: dict[str, Any] = {
        "tool": "pubchem_query", "status": "abstain", "summary": "", "data": {}, "warnings": [],
    }
    ident = (identifier or (kwargs.get("question") or "").strip()).strip()
    if not ident:
        result["summary"] = "Provide a compound name or PubChem CID."
        return result
    if not identifier and len(ident.split()) > 6:
        # A team passes the whole question when no identifier was given; a sentence is never a name
        result["summary"] = (
            "Provide a compound name or PubChem CID in `identifier` (e.g. 'aspirin' or 2244); "
            "a full question is not looked up."
        )
        return result

    key = "cid" if re.fullmatch(r"\d+", ident) else "name"

    def _pug(path: str):
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/{key}/{quote_path(ident)}/{path}"
        try:
            return get_json(url)
        except requests.HTTPError as e:
            code = e.response.status_code if e.response is not None else None
            if code == 404:
                return {"NotFound": True}
            raise

    try:
        props = _pug("property/CanonicalSMILES,ConnectivitySMILES,MolecularFormula,MolecularWeight,XLogP,TPSA,HBondDonorCount,HBondAcceptorCount/JSON")
        if props.get("NotFound"):
            result["status"] = "none"
            result["summary"] = f"PubChem has no compound matching '{ident}'."
            return result
        p = props["PropertyTable"]["Properties"][0]
        data: dict[str, Any] = {k.lower(): v for k, v in p.items()}

        if include_synonyms:
            import requests as _rq
            try:
                syns_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/{key}/{ident}/synonyms/TXT"
                syns_resp = _rq.get(syns_url, timeout=20)
                if syns_resp.status_code == 200:
                    data["synonyms_top10"] = [s for s in syns_resp.text.splitlines()[:10] if s.strip()]
            except Exception:
                pass

        result["data"] = data
        result["status"] = "success"
        smiles_label = p.get("CanonicalSMILES") or p.get("ConnectivitySMILES")
        result["summary"] = (
            f"PubChem CID {p['CID']}: {smiles_label} "
            f"(MW {p.get('MolecularWeight')}, XLogP {p.get('XLogP')})"
        )
    except Exception as e:
        return error_result("pubchem_query", e)

    return result


register_tool(
    ToolMeta(
        name="pubchem_query",
        description="PubChem compound lookup by name or CID: SMILES, formula, MW, XLogP, TPSA, H-bond counts, top synonyms.",
        domain="chemistry",
        requires_input=["identifier"],
        produces="artifact",
        func=_pubchem_query,
    )
)


# ── Quick Wins: ChEMBL Query ───────────────────────────────────
def _chembl_query(chembl_id: str = "", entity: str = "molecule", **kwargs) -> dict[str, Any]:
    """ChEMBL REST lookup: molecule/target record plus top activities for molecules."""
    from typing import cast
    from ._http import get_json, error_result

    result: dict[str, Any] = {
        "tool": "chembl_query", "status": "abstain", "summary": "", "data": {}, "warnings": [],
    }
    ident = (chembl_id or (kwargs.get("question") or "").strip()).upper().strip()
    m = re.search(r"CHEMBL\d+", ident)
    if not m:
        result["summary"] = "Provide a ChEMBL ID (e.g. CHEMBL941 for imatinib). Name search requires chembl_webresource_client."
        return result
    ident = m.group(0)

    try:
        if entity == "molecule":
            mol_raw = get_json(f"https://www.ebi.ac.uk/chembl/api/data/molecule/{ident}.json")
            mol = (mol_raw["molecules"][0] if "molecules" in mol_raw else mol_raw)
            mol_struct = mol.get("molecule_structures") or {}
            data: dict[str, Any] = {
                "chembl_id": ident,
                "pref_name": mol.get("pref_name"),
                "max_phase": mol.get("max_phase"),
                "canonical_smiles": mol_struct.get("canonical_smiles"),
                "molecular_weight": mol.get("molecule_properties", {}).get("full_mwt"),
                "alogp": mol.get("molecule_properties", {}).get("alogp"),
                "ro5_violations": mol.get("molecule_properties", {}).get("num_ro5_violations"),
            }
            acts = get_json(
                f"https://www.ebi.ac.uk/chembl/api/data/activity.json?molecule_chembl_id={ident}&limit=10&ordering=-pchembl_value"
            )["activities"]
            data["top_activities"] = [
                {
                    "target_chembl_id": a.get("target_chembl_id"),
                    "target_pref_name": a.get("target_pref_name"),
                    "type": a.get("standard_type"),
                    "value": a.get("standard_value"),
                    "units": a.get("standard_units"),
                    "pchembl_value": a.get("pchembl_value"),
                }
                for a in acts
            ]
            n_act = len(data["top_activities"])
            top = data["top_activities"][0]["target_pref_name"] if n_act else "n/a"
            result["data"] = data
            result["status"] = "success"
            result["summary"] = f"{ident} ({mol.get('pref_name')}): phase {mol.get('max_phase')}, {n_act} activities (top target: {top})"
        else:
            tgt = get_json(f"https://www.ebi.ac.uk/chembl/api/data/target/{ident}.json")["targets"][0]
            result["data"] = {
                "chembl_id": ident,
                "pref_name": tgt.get("pref_name"),
                "organism": tgt.get("organism"),
                "target_type": tgt.get("target_type"),
                "uniprot_accessions": [c["uniprot_accession"] for c in tgt.get("target_components", [])],
            }
            result["status"] = "success"
            result["summary"] = f"Target {ident}: {tgt.get('pref_name')} ({tgt.get('organism')})"
    except Exception as e:
        return error_result("chembl_query", e)

    return result


register_tool(
    ToolMeta(
        name="chembl_query",
        description="ChEMBL database lookup by ID: drug development phase, SMILES, Ro5 violations, and top bioactivities with pChEMBL values.",
        domain="chemistry",
        requires_input=["chembl_id"],
        produces="artifact",
        func=_chembl_query,
    )
)


# ── Quick Wins: Descriptors & Fingerprints ─────────────────────
def _descriptors_fps(smiles_list: str = "", **kwargs) -> dict[str, Any]:
    """Batch RDKit descriptors + Morgan fingerprint stats for one or more SMILES."""
    result: dict[str, Any] = {
        "tool": "descriptors_fps", "status": "abstain", "summary": "", "data": {}, "warnings": [],
    }

    def _collect(text: str) -> list[str]:
        found = re.findall(r"[A-Za-z0-9@\[\]\(\)\\\/=#+\-\.]{4,}", text)
        out = []
        for s in found:
            s = s.strip(",")
            if any(ch in s for ch in "()[]=#@\\/") or re.search(r"[a-z]", s[1:]) and s[0].isupper():
                out.append(s)
        return out[:10]

    candidates = []
    if smiles_list:
        candidates = [s.strip() for s in smiles_list.replace(",", "\n").split("\n") if s.strip()]
    else:
        q = kwargs.get("question") or ""
        m = re.search(r"SMILES\s*[:=]\s*(\S+)", q, re.IGNORECASE)
        candidates = [m.group(1)] if m else _collect(q)
    if not candidates:
        result["summary"] = "No SMILES provided. Provide one per line or comma-separated."
        return result

    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import Descriptors, rdMolDescriptors, Crippen, Lipinski, rdFingerprintGenerator
        from rdkit import RDLogger
        RDLogger.logger().setLevel(RDLogger.ERROR)

        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        rows = []
        fps = []
        valid_smis = []
        for smi in candidates:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                rows.append({"input": smi, "valid": False})
                continue
            fp = gen.GetFingerprint(mol)
            on_bits = list(fp.GetOnBits())
            fps.append(fp)
            valid_smis.append(smi)
            rows.append({
                "input": smi,
                "valid": True,
                "canonical_smiles": Chem.MolToSmiles(mol),
                "mw": round(Descriptors.MolWt(mol), 2),
                "logp_crippen": round(Crippen.MolLogP(mol), 2),
                "tpsa": round(rdMolDescriptors.CalcTPSA(mol), 1),
                "hbd": Lipinski.NumHDonors(mol),
                "hba": Lipinski.NumHAcceptors(mol),
                "rotatable_bonds": Lipinski.NumRotatableBonds(mol),
                "heavy_atoms": mol.GetNumHeavyAtoms(),
                "morgan_on_bits": len(on_bits),
            })

        pairwise_sim = []
        if len(fps) >= 2:
            for i in range(len(fps)):
                for j in range(i + 1, len(fps)):
                    pairwise_sim.append({
                        "pair": [valid_smis[i], valid_smis[j]],
                        "tanimoto": round(DataStructs.TanimotoSimilarity(fps[i], fps[j]), 3),
                    })

        ro5_fail = [
            r["input"] for r in rows if r.get("valid")
            and (r["mw"] > 500 or r["logp_crippen"] > 5 or r["hbd"] > 5 or r["hba"] > 10)
        ]
        result["data"] = {
            "n_input": len(candidates), "n_valid": sum(1 for r in rows if r.get("valid")),
            "compounds": rows,
            "pairwise_tanimoto": pairwise_sim,
            "ro5_violators": ro5_fail,
        }
        result["status"] = "success"
        ok = sum(1 for r in rows if r.get("valid"))
        result["summary"] = f"Descriptors computed for {ok}/{len(candidates)} SMILES; Ro5 violators: {len(ro5_fail)}"
    except ImportError:
        result["status"] = "error"
        result["summary"] = "RDKit not installed. Install: pip install rdkit"
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)
    return result


register_tool(
    ToolMeta(
        name="descriptors_fps",
        description="Batch RDKit descriptors (MW, LogP, TPSA, HBD/HBA, rotatable bonds) + Morgan fingerprint sizes + pairwise Tanimoto + Ro5 check. Provide SMILES list.",
        domain="chemistry",
        requires_input=["smiles_list"],
        produces="artifact",
        func=_descriptors_fps,
    )
)
