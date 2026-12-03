"""
LangGraph LifeScienceBench — Utility Tools.
Data lookups (UniProt, abstracts), format conversions (FASTA/SMILES/VCF/tables),
lab calculators, and a subprocess-isolated Python code interpreter.
"""

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from io import StringIO
from typing import Any

import pandas as pd

from .registry import ToolMeta, register_tool
from ._http import get_json, get_text, error_result


def _result(tool: str) -> dict[str, Any]:
    return {"tool": tool, "status": "abstain", "summary": "", "data": {}, "warnings": []}


# ── Lookup: UniProt ────────────────────────────────────────────
def _uniprot_lookup(accession: str = "", **kwargs) -> dict[str, Any]:
    """UniProtKB record lookup: names, organism, function, GO, domains, sequence stats."""
    result = _result("uniprot_lookup")
    ident = (accession or kwargs.get("question") or "").strip().upper()
    m = re.search(r"\b([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})\b", ident)
    if not m:
        result["summary"] = "Provide a UniProt accession (e.g. P04637). Name search needs a separate query."
        return result
    acc = m.group(1)

    try:
        up = get_json(f"https://rest.uniprot.org/uniprotkb/{acc}.json")
        name = (
            up.get("proteinDescription", {})
            .get("recommendedName", {})
            .get("fullName", {})
            .get("value", "")
            or next(iter(up.get("proteinDescription", {}).get("submissionNames", [{}])), {}).get("fullName", {}).get("value", "")
        )
        go_terms = []
        for ref in up.get("uniProtKBCrossReferences", []):
            if ref.get("database") == "GO":
                for prop in ref.get("properties", []) or []:
                    if isinstance(prop, dict) and prop.get("value"):
                        go_terms.append(prop["value"])
        go_terms = go_terms[:8]
        domains = [
            f["description"] or f["type"]
            for f in up.get("features", [])
            if f.get("type") in ("Domain", "Family", "Region", "Repeat")
        ][:8]
        seq = up.get("sequence", {}).get("value", "")

        result["data"] = {
            "accession": acc,
            "protein_name": name,
            "gene_names": [g.get("geneName", {}).get("value") for g in up.get("genes", [])][:4],
            "organism": up.get("organism", {}).get("scientificName"),
            "length_aa": up.get("sequence", {}).get("length"),
            "mass_da": up.get("sequence", {}).get("molWeight"),
            "function": next(
                (c["texts"][0]["value"][:400] for c in up.get("comments", []) if c.get("commentType") == "FUNCTION" if c.get("texts")),
                "",
            ),
            "go_terms": go_terms,
            "domains_regions": domains,
            "reviewed": up.get("entryType", "").startswith("UniProtKB reviewed"),
            "fasta_url": f"https://rest.uniprot.org/uniprotkb/{acc}.fasta",
            "_sequence": seq,
        }
        result["status"] = "success"
        result["summary"] = f"UniProt[{acc}] {name}: {up.get('sequence', {}).get('length')} aa ({up.get('organism', {}).get('scientificName')})"
    except Exception as e:
        return error_result("uniprot_lookup", e)

    return result


register_tool(
    ToolMeta(
        name="uniprot_lookup",
        description="UniProtKB protein record: name, genes, organism, function, GO terms, domains, length/mass by accession.",
        domain="biology",
        requires_input=["accession"],
        produces="artifact",
        func=_uniprot_lookup,
    )
)


# ── Lookup: Abstract fetch ─────────────────────────────────────
def _abstract_fetch(pmid: str = "", **kwargs) -> dict[str, Any]:
    """Fetch title + full abstract for a PMID via Europe PMC."""
    result = _result("abstract_fetch")
    pmid = pmid or next(iter(re.findall(r"\b(\d{6,9})\b", kwargs.get("question") or "")), "")
    if not pmid:
        result["summary"] = "Provide a PubMed ID to fetch the abstract."
        return result

    try:
        data = get_json(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            params={"query": f"EXT_ID:{pmid}", "format": "json", "resultType": "core", "pageSize": "1"},
        )
        hits = data.get("resultList", {}).get("result", [])
        if not hits:
            result["status"] = "none"
            result["summary"] = f"No Europe PMC record for PMID {pmid}."
            return result
        h = hits[0]
        abstract = h.get("abstractText", "") or ""
        clean = re.sub(r"<[^>]+>", "", abstract)
        result["data"] = {
            "pmid": pmid,
            "title": h.get("title"),
            "authors": h.get("authorString"),
            "journal": h.get("journalInfo", {}).get("journal", {}).get("title"),
            "year": h.get("pubYear"),
            "doi": h.get("doi"),
            "abstract": clean,
            "is_open_access": h.get("isOpenAccess") == "Y",
            "full_text_urls": [u.get("url") for u in h.get("fullTextUrlList", {}).get("fullTextUrl", [])],
        }
        result["status"] = "success"
        result["summary"] = (
            f"{h.get('pubYear')} '{h.get('title')}': {len(clean)} chars of abstract"
        )
    except Exception as e:
        return error_result("abstract_fetch", e)

    return result


register_tool(
    ToolMeta(
        name="abstract_fetch",
        description="Fetch title + full abstract + metadata for a PMID via Europe PMC (feeds RAG/lit-review steps).",
        domain="rag",
        requires_input=["pmid"],
        produces="evidence",
        func=_abstract_fetch,
    )
)


# ── Conversion: FASTA / sequence transforms ────────────────────
# Standard genetic code (DNA). Written out per amino acid; the check below guards
# against a truncated or mis-chunked codon string silently mistranslating.
_CODON2AA: dict[str, str] = {}
for _aa, _codons in {
    "A": "GCT GCC GCA GCG", "R": "CGT CGC CGA CGG AGA AGG", "N": "AAT AAC",
    "D": "GAT GAC", "C": "TGT TGC", "Q": "CAA CAG", "E": "GAA GAG",
    "G": "GGT GGC GGA GGG", "H": "CAT CAC", "I": "ATT ATC ATA",
    "L": "TTA TTG CTT CTC CTA CTG", "K": "AAA AAG", "M": "ATG",
    "F": "TTT TTC", "P": "CCT CCC CCA CCG", "S": "TCT TCC TCA TCG AGT AGC",
    "T": "ACT ACC ACA ACG", "W": "TGG", "Y": "TAT TAC", "V": "GTT GTC GTA GTG",
    "*": "TAA TAG TGA",
}.items():
    for _c in _codons.split():
        _CODON2AA[_c] = _aa
assert len(_CODON2AA) == 64 and all(len(c) == 3 and set(c) <= set("ACGT") for c in _CODON2AA), (
    "genetic code table must define all 64 DNA codons"
)


def _parse_fasta(text: str):
    records = []
    header, chunks = None, []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(chunks)))
            header, chunks = line[1:].strip(), []
        elif line:
            chunks.append(re.sub(r"\s+", "", line))
    if header is not None:
        records.append((header, "".join(chunks)))
    return records


def _fasta_convert(fasta_text: str = "", operation: str = "revcomp", **kwargs) -> dict[str, Any]:
    """Sequence format conversions: revcomp, translate, dna<->rna, raw<->fasta."""
    result = _result("fasta_convert")
    text = fasta_text or (kwargs.get("question") or "")
    op = operation.lower()
    if not text.strip():
        result["summary"] = "Provide FASTA text or a raw sequence plus operation (revcomp|translate|rna2dna|dna2rna|to_fasta|to_raw|detect)."
        return result

    try:
        records = _parse_fasta(text)
        if not records:
            stripped = re.sub(r"[^A-Za-z]", "", text.upper())
            if len(stripped) < 3:
                result["summary"] = "No recognizable sequence found (need >=3 letters, FASTA header optional)."
                return result
            records = [(f"seq_{len(stripped)}", stripped)]

        comp = str.maketrans("ACGTUN", "TGCAAN")
        outputs = []

        for header, seq in records:
            seq_u = seq.upper()

            if op == "detect":
                letters = set(re.sub(r"[^A-Za-z]", "", seq_u))
                is_prot = bool(letters - set("ACGTUN"))
                out = "protein" if is_prot else ("rna" if "U" in seq_u else "dna")
                outputs.append({"record": header.split()[0], "operation": f"detected_{out}", "result": out})
                continue

            if set(seq_u) - set("ACGTU"):
                result["warnings"].append(f"'{header}': non-nucleotide characters dropped.")
                seq_u = re.sub(r"[^ACGTU]", "", seq_u)
                if len(seq_u) < 2:
                    continue

            if op == "revcomp":
                out = seq_u.translate(comp)[::-1]
                label = "reverse_complement"
            elif op == "translate":
                rna = seq_u.replace("U", "T").replace(" ", "")
                start = min((i for i in range(len(rna) - 2) if rna[i:i+3] == "ATG"), default=0)
                aa = "".join(_CODON2AA.get(rna[i:i+3], "X") for i in range(start, len(rna) - 2, 3))
                out = aa.rstrip("*")
                label = f"translation_from_pos{start+1}"
            elif op == "rna2dna":
                out = seq_u.replace("U", "T")
                label = "dna"
            elif op == "dna2rna":
                out = seq_u.replace("T", "U")
                label = "rna"
            elif op == "to_fasta":
                out = f">{header.split()[0]}\n" + "\n".join(seq_u[i:i+60] for i in range(0, len(seq_u), 60))
                label = "fasta_formatted"
            elif op == "to_raw":
                out = seq_u
                label = "raw_sequence"
            else:
                result["summary"] = f"Unknown operation '{operation}'. Use: revcomp|translate|rna2dna|dna2rna|to_fasta|to_raw|detect."
                return result

            outputs.append({"record": header.split()[0], "operation": label, "result": out})

        result["data"] = {"records": outputs}
        result["status"] = "success"
        first = outputs[0]
        preview = first["result"][:60].replace("\n", " ")
        result["summary"] = f"{first['operation']}: {preview}{'...' if len(first['result']) > 60 else ''}"
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="fasta_convert",
        description="Sequence conversions: reverse complement, translation from the first ATG (single frame), DNA<->RNA, raw<->FASTA formatting, format detection.",
        domain="biology",
        requires_input=["fasta_text"],
        produces="artifact",
        func=_fasta_convert,
    )
)


# ── Conversion: chemical formats ───────────────────────────────
def _smiles_convert(smiles: str = "", target_format: str = "all", **kwargs) -> dict[str, Any]:
    """Convert SMILES to InChI/InChIKey/MolBlock/SDF and back (RDKit)."""
    result = _result("smiles_convert")
    smi = smiles or next(iter(re.findall(r"SMILES\s*[:=]\s*(\S+)", kwargs.get("question") or "", re.IGNORECASE)), "")
    if not smi:
        result["summary"] = "Provide a SMILES string to convert."
        return result

    try:
        from rdkit import Chem
        from rdkit import RDLogger
        RDLogger.logger().setLevel(RDLogger.ERROR)

        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            # try InChI input
            mol = Chem.MolFromInchi(smi)
            src_format = "inchi"
        else:
            src_format = "smiles"
        if mol is None:
            result["status"] = "error"
            result["summary"] = f"Could not parse input as SMILES or InChI: {smi}"
            return result

        data = {
            "source_format": src_format,
            "canonical_smiles": Chem.MolToSmiles(mol),
            "inchi": "",
            "inchikey": "",
            "molblock_v2000": "",
            "formula": "",
        }
        try:
            from rdkit.Chem import inchi as rkinchi
            data["inchi"] = rkinchi.MolToInchi(mol)
            data["inchikey"] = rkinchi.MolToInchiKey(mol)
        except Exception:
            pass
        from rdkit.Chem import rdMolDescriptors
        data["formula"] = rdMolDescriptors.CalcMolFormula(mol)
        if target_format.lower() in ("molblock", "sdf", "all"):
            data["molblock_v2000"] = Chem.MolToMolBlock(mol)

        result["data"] = data
        result["status"] = "success"
        result["summary"] = (
            f"Converted ({src_format}): InChIKey {data['inchikey'] or 'n/a'}, formula {data['formula']}"
        )
    except ImportError:
        result["status"] = "error"
        result["summary"] = "RDKit not installed. Install: pip install rdkit"
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="smiles_convert",
        description="Chemical format conversion via RDKit: SMILES <-> InChI/InChIKey/MolBlock(SDF) + molecular formula.",
        domain="chemistry",
        requires_input=["smiles"],
        produces="artifact",
        func=_smiles_convert,
    )
)


# ── Conversion: VCF -> table ───────────────────────────────────
_IMPACT_TERMS = {"HIGH", "MODERATE", "LOW", "MODIFIER"}
_GENE_SYMBOL_RE = re.compile(r"^[A-Z][A-Z0-9]+(?:-[A-Z0-9]+)*$")


def _csq_genes(csq: str) -> list[str]:
    """Gene symbols of VEP CSQ / SnpEff ANN entries: the field two places after the
    (lowercase) consequence term - IMPACT sits in between - never IDs or impact terms."""
    genes = set()
    for ann in (csq or "").split(","):
        fields = ann.split("|")
        conseq_idx = next(
            (i for i, f in enumerate(fields) if f and f == f.lower() and "_" in f), None
        )
        if conseq_idx is None:
            continue
        candidates = [
            f for i, f in enumerate(fields)
            if i > conseq_idx and f not in _IMPACT_TERMS
            and not f.startswith("ENS") and _GENE_SYMBOL_RE.match(f)
        ]
        if candidates:
            preferred = fields[conseq_idx + 2] if conseq_idx + 2 < len(fields) else ""
            genes.add(preferred if preferred in candidates else candidates[0])
    return sorted(genes)


def _vcf_to_table(vcf_text: str = "", output_format: str = "csv", **kwargs) -> dict[str, Any]:
    """Convert plain VCF text to CSV/TSV/JSON with INFO field expansion."""
    result = _result("vcf_to_table")
    text = vcf_text or (kwargs.get("question") or "")
    if not text.strip():
        result["summary"] = "Provide VCF text (plain, uncompressed)."
        return result

    try:
        header_cols, rows = [], []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                header_cols = line[1:].split("\t")
                continue
            cols = line.split("\t")
            if len(cols) < 8:
                continue
            rec = dict(zip(["CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO"], cols[:8]))
            info = {}
            for kv in rec["INFO"].split(";"):
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    info[k] = v
                elif kv:
                    info[kv] = True
            rec["CSQ_CONSEQUENCE"] = info.get("CSQ", info.get("ANN", ""))
            rec["GENES"] = ",".join(_csq_genes(rec["CSQ_CONSEQUENCE"]))
            fmt = cols[8] if len(cols) > 8 else ""
            samples = {}
            if fmt:
                keys = fmt.split(":")
                for s_idx, sample_col in enumerate(cols[9:], start=1):
                    vals = sample_col.split(":")
                    samples[f"sample_{s_idx}"] = dict(zip(keys, vals))
            rec["_info_parsed"] = {k: v for k, v in list(info.items())[:15]}
            rec["_samples"] = samples
            rows.append(rec)

        if not rows:
            result["status"] = "none"
            result["summary"] = "No variant records found in VCF text."
            return result

        flat_keys = ["CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER"]
        out_rows = [{k: r[k] for k in flat_keys} | {"INFO": r["_info_parsed"]} | {"SAMPLES": r["_samples"]} for r in rows]
        n_info = sum(len(r["_info_parsed"]) for r in rows)

        if output_format.lower() == "json":
            payload = json.dumps(out_rows, ensure_ascii=False)[:6000]
        elif output_format.lower() == "tsv":
            df = pd.DataFrame([{k: str(v) for k, v in row.items()} for row in out_rows])
            payload = df.to_csv(sep="\t", index=False)[:6000]
        else:
            df = pd.DataFrame([{k: str(v) for k, v in row.items()} for row in out_rows])
            payload = df.to_csv(index=False)[:6000]

        result["data"] = {
            "n_variants": len(rows),
            "chromosomes": sorted({r["CHROM"] for r in rows}),
            "info_fields_seen": sorted({k for r in rows for k in r["_info_parsed"]})[:25],
            "output_format": output_format,
            "payload_preview": payload,
        }
        result["status"] = "success"
        result["summary"] = f"Parsed {len(rows)} variant(s) across {len(result['data']['chromosomes'])} contig(s); info fields expanded."
        result["warnings"].append(
            "Plain-text VCF parsing only — use cyvcf2/pysam for bgzipped/indexed files."
        )
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="vcf_to_table",
        description="Convert VCF text to CSV/TSV/JSON: fixed columns + parsed INFO fields + per-sample FORMAT values.",
        domain="genomics",
        requires_input=["vcf_text"],
        produces="artifact",
        func=_vcf_to_table,
    )
)


# ── Conversion: generic tables ─────────────────────────────────
def _table_convert(table_text: str = "", source_format: str = "csv", target_format: str = "json", **kwargs) -> dict[str, Any]:
    """Convert between CSV / TSV / JSON table representations."""
    result = _result("table_convert")
    text = table_text or (kwargs.get("question") or "")
    if not text.strip():
        result["summary"] = "Provide table text plus source/target format (csv|tsv|json)."
        return result

    try:
        src = source_format.lower()
        tgt = target_format.lower()
        if src == "json":
            obj = json.loads(text)
            df = pd.json_normalize(obj)
        elif src == "tsv":
            df = pd.read_csv(StringIO(text), sep="\t")
        else:
            df = pd.read_csv(StringIO(text))

        if tgt == "json":
            payload = df.to_json(orient="records", indent=1)
        elif tgt == "markdown":
            payload = df.to_markdown(index=False)
        elif tgt == "tsv":
            payload = df.to_csv(sep="\t", index=False)
        else:
            payload = df.to_csv(index=False)

        result["data"] = {
            "rows": int(df.shape[0]),
            "columns": list(df.columns),
            "target_format": tgt,
            "payload": payload[:8000],
        }
        result["status"] = "success"
        result["summary"] = f"{src.upper()} -> {tgt.upper()}: {df.shape[0]} rows x {df.shape[1]} cols converted"
    except Exception as e:
        result["status"] = "error"
        result["summary"] = f"Conversion failed: {e}"

    return result


register_tool(
    ToolMeta(
        name="table_convert",
        description="Generic table conversion CSV <-> TSV <-> JSON <-> markdown for agent hand-offs between tools.",
        domain="curation",
        requires_input=["table_text"],
        produces="artifact",
        func=_table_convert,
    )
)


# ── Lab calculator ─────────────────────────────────────────────
_ATOMIC_MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "P": 30.974, "S": 32.06,
                "Na": 22.990, "K": 39.098, "Cl": 35.453, "Mg": 24.305, "Ca": 40.078,
                "Mn": 54.938, "Fe": 55.845, "Zn": 65.38}


def _formula_mw(formula: str) -> float | None:
    """Molar mass of a plain element/count formula such as NaCl or C6H12O6.

    Hydrates, parentheses and anything else the token grammar does not cover return None
    instead of a silently wrong mass; the caller then falls back to RDKit or abstains.
    """
    try:
        text = formula.replace("[", "").replace("]", "").strip()
        if re.search(r"[.()·\s]", text):
            return None
        tokens = re.findall(r"([A-Z][a-z]?)(\d*)", text)
        if "".join(el + cnt for el, cnt in tokens) != text:
            return None
        total = 0.0
        for el, cnt in tokens:
            if el not in _ATOMIC_MASS:
                return None
            total += _ATOMIC_MASS[el] * (float(cnt) if cnt else 1.0)
        return total if total > 0 else None
    except Exception:
        return None


def _buffer_calc(operation: str = "mass_to_molarity", substance: str = "", mw: float | None = None,
                 molarity_m: float | None = None, volume_ml: float | None = None, mass_g: float | None = None,
                 c1: float | None = None, v1: float | None = None, c2: float | None = None, **kwargs) -> dict[str, Any]:
    """Solution prep math: mass<->molarity, dilutions (C1V1=C2V2)."""
    result = _result("buffer_calc")
    q = kwargs.get("question") or ""
    op = operation.lower()

    try:
        mw_val = mw
        if mw_val is None and substance:
            mw_val = _formula_mw(substance)
            if mw_val is None:
                try:
                    from rdkit import Chem
                    from rdkit.Chem import Descriptors
                    mol = Chem.MolFromSmiles(substance)
                    if mol is not None:
                        mw_val = Descriptors.MolWt(mol)
                except ImportError:
                    pass
        if mw_val is None and re.search(r"\d+\.?\d*\s*(g/mol|mw)", q, re.IGNORECASE):
            mw_val = float(re.search(r"(\d+\.?\d*)", re.search(r"\d+\.?\d*\s*(g/mol|mw)", q, re.IGNORECASE).group(0)).group(1))

        if op in ("mass_to_molarity", "molarity"):
            # free text is read by units (g, M, mL), never by position: "0.5 g in 100 mL" must
            # not be mistaken for 0.5 M
            given = {"mass_g": mass_g, "molarity_m": molarity_m, "volume_ml": volume_ml}
            for key, unit in (
                ("mass_g", r"(\d+\.?\d*)\s*g\b(?!\s*/\s*mol)"),
                ("molarity_m", r"(\d+\.?\d*)\s*M\b"),
                ("volume_ml", r"(\d+\.?\d*)\s*m[lL]\b"),
            ):
                if given[key] is None and q:
                    found = re.search(unit, q)
                    if found:
                        given[key] = float(found.group(1))
            mass_g, molarity_m, volume_ml = given["mass_g"], given["molarity_m"], given["volume_ml"]
            if mw_val and volume_ml and any(v is not None for v in (mass_g, molarity_m)):
                if mass_g is None:
                    moles = (molarity_m * volume_ml) / 1000
                    grams = moles * mw_val
                    result["data"] = {"operation": "molarity_to_mass", "grams": round(grams, 4),
                                       "moles": round(moles, 6), "mw": mw_val, "volume_ml": volume_ml}
                    result["summary"] = f"Dissolve {grams:.4f} g ({moles:.6f} mol) to {volume_ml} mL for {molarity_m} M"
                else:
                    moles = mass_g / mw_val
                    molar = moles / (volume_ml / 1000)
                    result["data"] = {"operation": "mass_to_molarity", "molarity_M": round(molar, 5),
                                       "moles": round(moles, 6), "mw": mw_val, "mass_g": mass_g, "volume_ml": volume_ml}
                    result["summary"] = f"{mass_g} g / {mw_val} g.mol-1 in {volume_ml} mL = {molar:.5f} M"
            else:
                result["status"] = "abstain"
                result["summary"] = (
                    "Need MW + mass (g) + volume (mL), or MW + molarity (M) + volume (mL). "
                    "E.g. '58.44 g/mol NaCl, 5 g, 100 mL'."
                )
                return result
        elif op in ("dilution", "c1v1"):
            if c1 is None and c2 is None and v1 is None and q:
                # "10 M stock to 0.5 M, want 20 mL": both concentrations carry an M unit and the
                # volume is the final one unless it is what is taken from the stock
                concs = [float(x) for x in re.findall(r"(\d+\.?\d*)\s*M\b", q)]
                vol = re.search(r"(\d+\.?\d*)\s*m[lL]\b", q)
                if len(concs) >= 2 and vol:
                    c1, c2 = concs[0], concs[1]
                    before = q[max(0, vol.start() - 40):vol.start()]
                    if re.search(r"\b(?:take|taking|aliquot(?:ing)?|of\s+(?:the\s+)?stock)\s*$", before, re.IGNORECASE):
                        v1 = float(vol.group(1))
                    else:
                        v1 = c2 * float(vol.group(1)) / c1
                        result["warnings"].append(
                            f"Read '{vol.group(1)} mL' as the final volume (take {v1:.4f} mL of stock and "
                            f"make up to {vol.group(1)} mL); say 'take N mL of stock' to give the stock volume."
                        )
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 for v in (c1, c2, v1)):
                result["status"] = "abstain"
                result["summary"] = (
                    "Dilution needs C1 (stock), C2 (target) and either V1 (stock volume) or the final "
                    "volume, e.g. c1=10, c2=0.5, v1=5 or '10 M stock to 0.5 M, want 20 mL'."
                )
                return result
            if c2 >= c1:
                result["status"] = "abstain"
                result["summary"] = (
                    f"C2 ({c2}) must be lower than C1 ({c1}) - a dilution cannot raise the "
                    "concentration. Check the order of the values."
                )
                return result
            final_vol_ml = c1 * v1 / c2
            diluent = final_vol_ml - v1
            result["data"] = {"operation": "dilution", "stock_volume_ml": round(v1, 4),
                               "final_volume_ml": round(final_vol_ml, 4), "add_diluent_ml": round(diluent, 4)}
            result["summary"] = (f"Dilute stock to {c2}: take {v1} mL of {c1}, add {diluent:.3f} mL diluent "
                                 f"(final {final_vol_ml:.3f} mL)")
        else:
            result["summary"] = "Use operation='mass_to_molarity' or 'dilution'."
            return result

        result["status"] = "success"
        result["warnings"].append("Verify against the actual hydrate/salt form on the bottle; concentrations are nominal.")
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="buffer_calc",
        description="Solution-prep calculator: mass <-> molarity (MW auto from formula/SMILES) and C1V1=C2V2 dilutions.",
        domain="curation",
        requires_input=[],
        produces="artifact",
        func=_buffer_calc,
    )
)


# ── Code interpreter (allow-listed subprocess) ────────────────
# The snippet is parsed and checked against an allow-list before it runs, so
# indirect access (importlib, pathlib, getattr(builtins, ...)) is rejected rather
# than only a verbatim "import os". The child then runs `python -I` with a
# scrubbed environment (no API keys) inside a scratch directory. This is defence
# in depth, not an OS-level sandbox: a container is still required for hostile code.
_ALLOWED_MODULES = frozenset({
    "math", "statistics", "json", "re", "collections", "itertools", "functools", "operator",
    "random", "datetime", "decimal", "fractions", "string", "textwrap", "copy", "heapq",
    "bisect", "array", "enum", "dataclasses", "typing", "warnings", "numbers", "cmath",
    "numpy", "pandas", "scipy", "sklearn", "statsmodels",
})
_DENIED_NAMES = frozenset({
    "eval", "exec", "compile", "__import__", "open", "input", "breakpoint", "help", "exit",
    "quit", "globals", "locals", "vars", "getattr", "setattr", "delattr", "memoryview",
    "license", "credits", "copyright",
})
# Modules reachable as attributes of the allowed libraries, plus the file/network
# entry points those libraries expose (results leave through stdout only)
_DENIED_ATTRIBUTES = frozenset({
    "import_module", "importlib", "find_spec", "exec_module", "load_module", "builtins",
    "pathlib", "os", "sys", "subprocess", "socket", "shutil", "ctypes", "requests", "urllib",
    "http", "ftplib", "smtplib", "pickle", "marshal", "shelve", "tempfile", "glob", "io",
    "runpy", "webbrowser", "ssl", "read", "write", "load", "save", "read_csv", "read_table",
    "read_excel", "read_json", "read_pickle", "read_html", "read_xml", "read_sql",
    "read_parquet", "read_feather", "read_hdf", "read_stata", "read_sas", "read_spss",
    "read_orc", "read_clipboard", "read_fwf", "read_msgpack", "loadtxt", "genfromtxt",
    "fromfile", "savetxt", "savez", "savez_compressed", "to_csv", "to_excel", "to_json",
    "to_pickle", "to_parquet", "to_feather", "to_hdf", "to_stata", "to_sql", "to_html",
    "to_clipboard", "to_msgpack", "loadmat", "savemat", "mmread", "mmwrite", "mminfo",
    "wavfile", "get_rdataset", "urlopen", "urlretrieve", "request", "system", "popen",
    # binary file handles of numpy/scipy and the data loaders of scikit-learn
    "tofile", "memmap", "save_npz", "load_npz", "fetch_openml", "fetch_data", "load_files",
    "load_svmlight_file", "load_svmlight_files", "dump_svmlight_file", "dump_svmlight",
    "DataSource", "get_include", "HDFStore", "ExcelFile",
})
# every pandas/numpy/scipy loader and every scikit-learn fetcher talks to disk or network;
# no in-memory API of the allowed libraries uses these prefixes
_DENIED_PREFIXES = ("read_", "load_", "fetch_", "dump_")
_SAFE_DUNDERS = frozenset({"__name__", "__version__", "__main__"})


def _is_dunder(name: str) -> bool:
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


def audit_snippet(code: str) -> str | None:
    """Return why a snippet is rejected by the allow-list, or None when it may run."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None  # let the child report the syntax error
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in _ALLOWED_MODULES:
                    return f"import '{alias.name}' is not allowed"
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] not in _ALLOWED_MODULES:
                return f"import from '{'.' * node.level}{node.module or ''}' is not allowed"
            for alias in node.names:  # "from scipy.sparse import save_npz" must not slip through
                if alias.name in _DENIED_ATTRIBUTES or alias.name.startswith(_DENIED_PREFIXES):
                    return f"'{alias.name}' is not allowed (no file, process or network access)"
                if _is_dunder(alias.name) and alias.name not in _SAFE_DUNDERS:
                    return f"access to '{alias.name}' is not allowed"
        elif isinstance(node, ast.Attribute):
            if node.attr in _DENIED_ATTRIBUTES or node.attr.startswith(_DENIED_PREFIXES):
                return f"'{node.attr}' is not allowed (no file, process or network access)"
            if _is_dunder(node.attr) and node.attr not in _SAFE_DUNDERS:
                return f"access to '{node.attr}' is not allowed"
        elif isinstance(node, ast.Name):
            if node.id in _DENIED_NAMES:
                return f"'{node.id}' is not allowed"
            if _is_dunder(node.id) and node.id != "__name__":
                return f"access to '{node.id}' is not allowed"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _is_dunder(node.value) and node.value not in _SAFE_DUNDERS:
                return f"dunder string '{node.value}' is not allowed"
    return None


# Kept environment variables: Windows needs SYSTEMROOT for sockets/crypto, PATH for DLLs
_ENV_ALLOWLIST = frozenset({
    "SYSTEMROOT", "WINDIR", "COMSPEC", "PATH", "PATHEXT", "TEMP", "TMP", "TMPDIR",
    "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "LANG", "LC_ALL", "HOME", "USERPROFILE",
})
_MIN_TIMEOUT_S, _MAX_TIMEOUT_S = 5, 120


def _remove_tree(path: str, attempts: int = 6) -> None:
    """Best-effort recursive removal; a just-killed child may still hold its cwd on Windows."""
    for attempt in range(attempts):
        shutil.rmtree(path, ignore_errors=True)
        if not os.path.exists(path):
            return
        time.sleep(0.25 * (attempt + 1))


def _code_interpreter(code: str = "", timeout_s: int = 30, **kwargs) -> dict[str, Any]:
    """Run a short, allow-listed Python snippet in an isolated subprocess; returns stdout/stderr."""
    result = _result("code_interpreter")
    code = code or (kwargs.get("question") or "")
    if not code.strip():
        result["summary"] = "Provide Python code to execute (numpy/pandas/scipy/statsmodels available)."
        return result

    reason = audit_snippet(code)
    if reason:
        result["status"] = "blocked"
        result["summary"] = f"Code blocked by policy: {reason}."
        result["warnings"].append(
            "Only math/statistics and numpy/pandas/scipy/sklearn/statsmodels imports are allowed; "
            "return results with print()."
        )
        return result

    try:
        effective = max(_MIN_TIMEOUT_S, min(int(timeout_s), _MAX_TIMEOUT_S))
        workdir = tempfile.mkdtemp(prefix="lsb_sandbox_")
        try:
            # `python -I` ignores PYTHON* variables, so the parent's import path is
            # re-applied explicitly (keeps this working under PYTHONPATH-based setups)
            runner = os.path.join(workdir, "runner.py")
            with open(runner, "w", encoding="utf-8") as fh:
                fh.write(
                    "import json, runpy, sys\n"
                    f"sys.path[:0] = json.loads({json.dumps(json.dumps(sys.path))})\n"
                    "runpy.run_path(sys.argv[1], run_name='__main__')\n"
                )
            snippet_path = os.path.join(workdir, "snippet.py")
            with open(snippet_path, "w", encoding="utf-8") as fh:
                fh.write(code)
            env = {k: v for k, v in os.environ.items() if k.upper() in _ENV_ALLOWLIST}
            proc = subprocess.run(
                [sys.executable, "-I", "-X", "utf8", runner, snippet_path],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=effective,
                cwd=workdir,
                env=env,
                stdin=subprocess.DEVNULL,
            )
        finally:
            _remove_tree(workdir)
        result["data"] = {
            "exit_code": proc.returncode,
            "stdout": proc.stdout[-4000:],
            "stderr": proc.stderr[-2000:] if proc.returncode != 0 else proc.stderr[-500:],
        }
        result["status"] = "success" if proc.returncode == 0 else "error"
        out_lines = proc.stdout.strip().splitlines()
        tail = out_lines[-1][:150] if out_lines else (
            "failed: " + proc.stderr.strip().splitlines()[-1][:150] if proc.stderr.strip() else ""
        )
        result["summary"] = f"exit={proc.returncode}; last output: {tail}"
        result["warnings"].append(
            "Code runs in an allow-listed subprocess, not an OS-level sandbox; verify outputs independently."
        )
    except subprocess.TimeoutExpired:
        result["status"] = "error"
        result["summary"] = f"Execution timed out after {effective}s."
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="code_interpreter",
        description="Execute a short Python snippet in a separate process with an import allow-list (math/statistics, numpy, pandas, scipy, sklearn, statsmodels); common file, process and network entry points are rejected before the code runs. Not an OS-level sandbox; return results via print().",
        domain="infra",
        requires_input=["code"],
        produces="artifact",
        is_dangerous=True,
        func=_code_interpreter,
    )
)
