"""
LangGraph LifeScienceBench — Structured Input Detection.

Shared by the FastAPI Direct engine and the LangGraph ``execute_teams`` node so
both resolve the same structured inputs (SMILES, DNA/protein sequences, FASTA,
FHIR JSON, CSV) from either explicit attachments or free-text questions.
"""

from __future__ import annotations

import re
from typing import Any

# Database-style identifiers that must never be read as structures
_IDENTIFIER_LIKE = re.compile(
    r"^(CHEMBL|ENSG|ENST|ENSP|NM_|NP_|rs\d|NCT|PDB|P\d{5}|G\d+[A-Z]|HLA|CID|CAS|DB\d{5}|LSM)",
    re.I,
)
# Unambiguous structural syntax: branches, ring closures, bonds, stereo marks, isotopes
_STRUCTURAL_SYNTAX = re.compile(r"[()\[\]=#@/\\%]|\d")

# Amino-acid letters that are not IUPAC nucleotide codes mark a peptide
_NON_NUCLEOTIDE = re.compile(r"[^ACGTUNRYSWKMBDHVN]")
# Explicitly labelled short sequences ("sequence: ATGTGCTAA", "primer: ..."); bare words are ignored
_DECLARED_SEQ = re.compile(
    r"(?:sequence|seq|primer|oligo|template|peptide|protein)s?\s*[:=]\s*[\"'`]?([A-Za-z]{8,400})",
    re.I,
)


def extract_valid_smiles(text: str, explicit_smiles: str | None = None) -> list[str]:
    """
    Extract RDKit-validated SMILES strings from explicit input or question text.

    Explicit sources (the ``smiles`` attachment and ``SMILES: <token>`` declarations)
    are trusted as provided. Bare tokens found in free text are accepted only when they
    carry unambiguous structural syntax and parse to a non-trivial molecule, so
    biomedical acronyms that happen to be valid SMILES (SNP, PBS, CNS, CSF, CHF, NaCl)
    never trigger chemistry tools.
    """
    declared: list[list[str]] = []
    if explicit_smiles:
        for chunk in re.split(r"[\n,;]+", explicit_smiles):
            toks = chunk.strip().split()
            if toks:
                declared.append(toks)
    for m in re.finditer(
        r"SMILES\s*[:=]\s*[\"'`]?([^\s,;\"'`]+)", text or "", flags=re.I
    ):
        declared.append([m.group(1).strip().strip("\"'`")])

    heuristic: list[str] = []
    for tok in re.findall(r"[A-Za-z0-9@+\-\[\]\(\)=#$\\/%.]{3,}", text or ""):
        cand = tok.strip(".,;:!?\"'()")
        if len(cand) < 3 or len(cand) > 200:
            continue
        if not _STRUCTURAL_SYNTAX.search(cand) or _IDENTIFIER_LIKE.match(cand):
            continue
        heuristic.append(cand)

    valid: list[str] = []
    seen: set[str] = set()
    try:
        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.*")

        def _parses(cand: str, min_atoms: int) -> bool:
            if cand in seen or len(cand) > 400:
                return False
            mol = Chem.MolFromSmiles(cand) if cand else None
            if mol is None or mol.GetNumAtoms() < min_atoms:
                return False
            seen.add(cand)
            valid.append(cand)
            return True

        for toks in declared:
            for tok in toks:
                if _parses(tok, min_atoms=2):
                    break
        for cand in heuristic:
            if len(valid) >= 5:
                break
            _parses(cand, min_atoms=5)
    except Exception:
        pass
    return valid[:5]


def extract_sequences(text: str, fasta_text: str | None = None) -> dict[str, str]:
    """Detect DNA/RNA or protein sequences from FASTA or free text."""
    found: dict[str, str] = {}
    if fasta_text and fasta_text.strip():
        found["fasta_text"] = fasta_text.strip()
        seq_lines = [
            line.strip()
            for line in fasta_text.splitlines()
            if line.strip() and not line.strip().startswith(">")
        ]
        joined = re.sub(r"\s+", "", "".join(seq_lines)).upper()
        if len(joined) >= 15:
            if set(joined) <= set("ACGTUN"):
                found["dna"] = joined
            else:
                found["protein"] = joined
        return found

    if text and ">" in text and "\n" in text:
        lines = [l.strip() for l in text.splitlines()]
        if any(l.startswith(">") for l in lines):
            found["fasta_text"] = text.strip()

    # Raw uppercase nucleotide or peptide spans >= 20 chars
    for span in re.findall(r"\b[ACDEFGHIKLMNPQRSTVWYacgtu]{20,}\b", text or ""):
        up = span.upper()
        if set(up) <= set("ACGTUN"):
            found.setdefault("dna", up)
        elif set(up) <= set("ACDEFGHIKLMNPQRSTVWY"):
            found.setdefault("protein", up)

    def _classify(up: str) -> str:
        if set(up) <= set("ACGTUN"):
            return "dna"
        return "protein" if set(up) <= set("ACDEFGHIKLMNPQRSTVWY") else ""

    for m in _DECLARED_SEQ.finditer(text or ""):
        kind = _classify(m.group(1).upper())
        if kind:
            found.setdefault(kind, m.group(1).upper())
    return found


def detect_tool_inputs(
    question: str, tool_inputs: dict[str, Any] | None = None
) -> dict[str, Any]:
    """
    Merge explicit attachments with inputs detected in the question text.

    Explicit attachments always win; anything missing is recovered from the
    question so a bare ``SMILES: ...`` or pasted sequence still reaches the
    typed tool parameters (``smiles``, ``smiles_list``, ``sequence``...).
    """
    attached = {k: v for k, v in (tool_inputs or {}).items() if v}
    detected: dict[str, Any] = dict(attached)

    if detected.get("smiles"):
        declared = extract_valid_smiles("", str(detected["smiles"]))
        detected["smiles_list"] = "\n".join(declared) or detected["smiles"]
    else:
        found = extract_valid_smiles(question, None)
        if found:
            detected["smiles"] = found[0]
            detected["smiles_list"] = "\n".join(found)

    seqs = extract_sequences(question, detected.get("fasta_text"))
    if seqs.get("fasta_text") and not detected.get("fasta_text"):
        detected["fasta_text"] = seqs["fasta_text"]
    if not detected.get("sequence"):
        kind = "dna" if seqs.get("dna") else "protein" if seqs.get("protein") else ""
        if kind:
            detected["sequence"] = seqs[kind]
            detected["sequence_kind"] = kind

    if not detected.get("fhir_text") and '"resourcetype"' in question.lower():
        m = re.search(r"\{[\s\S]*\}", question)
        if m:
            detected["fhir_text"] = m.group(0)

    return detected


_INFLECTED = r"(?:s|es|ed|d|ing)?\b"


def mentions(text: str, *words: str) -> bool:
    """True when ``text`` contains one of the ``words`` as a whole word.

    A plain substring test would see "rag" inside "fragment" or "gene" inside "general";
    a word must start at a word boundary and may only carry a simple ending (``s``, ``es``,
    ``ed``, ``d``, ``ing``), so "genes" matches "gene" but "generating" does not.
    """
    pattern = r"\b(?:" + "|".join(re.escape(w) + _INFLECTED for w in words) + ")"
    return re.search(pattern, text.lower()) is not None
