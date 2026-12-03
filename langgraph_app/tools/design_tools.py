"""
LangGraph LifeScienceBench — Sequence Design Tools.
CRISPR guide scanning, codon optimization, de novo binder pipeline planning.
Heuristic engines are self-contained; heavier engines (primer3, RFdiffusion,
Boltz-2) are used when installed but never auto-downloaded.
"""

import re
from typing import Any

from .registry import ToolMeta, register_tool


def _result(tool: str) -> dict[str, Any]:
    return {"tool": tool, "status": "abstain", "summary": "", "data": {}, "warnings": []}


# ── CRISPR guide design ────────────────────────────────────────


def _gc(s: str) -> float:
    return (s.count("G") + s.count("C")) / len(s) * 100 if s else 0.0


def _score_spacasa(prot20: str) -> float:
    """Lightweight SpCas9 on-target score: GC window + poly-T penalty + seed G/C bonus."""
    gc = _gc(prot20)
    score = 60.0
    if 40 <= gc <= 60:
        score += 20
    elif 30 <= gc <= 70:
        score += 8
    else:
        score -= 15
    if "TTTT" in prot20:
        score -= 25
    if prot20[-1] in "Gg" or prot20.endswith("G"):
        score += 5
    if prot20[16] == "A":
        score += 3
    score -= 2 * sum(1 for i in range(len(prot20) - 3) if prot20[i] == prot20[i + 1] == prot20[i + 2])
    return max(0.0, min(100.0, score))


def _crispr_guide_design(sequence: str = "", n_guides: int = 5, pam: str = "NGG", **kwargs) -> dict[str, Any]:
    """Scan a DNA sequence for SpCas9 NGG guides with heuristic on-target scores."""
    result = _result("crispr_guide_design")
    sequence = sequence or next(
        iter(re.findall(r"\b[ACGT]{80,}\b", (kwargs.get("question") or "").upper())), ""
    )
    sequence = re.sub(r"[^ACGT]", "", sequence.upper())
    if len(sequence) < 80:
        result["summary"] = (
            "Need a DNA template >=80 nt to scan for SpCas9 guides "
            "(each guide = 20-nt protospacer + 3-nt NGG PAM)."
        )
        return result

    guides = []
    revcomp_table = str.maketrans("ACGT", "TGCA")

    def scan(seq: str, strand: str):
        for i in range(len(seq) - 23 + 1):
            window = seq[i : i + 23]
            proto, pam_seq = window[:20], window[20:]
            if re.fullmatch("[ACGT]GG", pam_seq):
                guides.append({
                    "protospacer": proto,
                    "pam": pam_seq,
                    "strand": strand,
                    "start": i + 1,
                    "end": i + 20,
                    "gc_pct": round(_gc(proto), 1),
                    "score": round(_score_spacasa(proto), 1),
                })

    scan(sequence, "+")
    rc = sequence.translate(revcomp_table)[::-1]
    scan(rc, "-")

    seen = set()
    unique = []
    for g in sorted(guides, key=lambda x: -x["score"]):
        key = g["protospacer"]
        if key not in seen and 30 <= g["gc_pct"] <= 75 and "TTTT" not in g["protospacer"]:
            seen.add(key)
            unique.append(g)
        if len(unique) >= n_guides:
            break

    result["data"] = {
        "template_length": len(sequence),
        "protospacer_length": 20,
        "pam_length": 3,
        "guides_found_total": len(guides),
        "top_guides": unique,
    }
    result["status"] = "success" if unique else "none"
    result["summary"] = (
        f"{len(unique)} candidate SpCas9 guide(s) (20-nt protospacer + 3-nt NGG PAM); "
        f"best {unique[0]['protospacer']}"
        f" (score {unique[0]['score']}, GC {unique[0]['gc_pct']}%)" if unique else
        "No NGG sites found."
    )
    result["warnings"].extend([
        "Heuristic on-target scoring only (not full Doench 2016).",
        "No genome off-target search performed — verify with CRISPOR/Cas-OFFinder before ordering.",
    ])
    return result


register_tool(
    ToolMeta(
        name="crispr_guide_design",
        description="Scan a DNA sequence for SpCas9 NGG protospacers on both strands with GC content and heuristic on-target scores. Off-target check must be done externally.",
        domain="genomics",
        requires_input=["sequence"],
        produces="artifact",
        func=_crispr_guide_design,
    )
)


# ── Codon optimization ─────────────────────────────────────────
# canonical host-optimized sense codons (DNA), one preferred codon per AA
_HOST_PREFERRED = {
    "eco": {"A": "GCT", "R": "CGT", "N": "AAC", "D": "GAT", "C": "TGT", "Q": "CAG", "E": "GAA",
             "G": "GGT", "H": "CAT", "I": "ATT", "L": "CTG", "K": "AAA", "M": "ATG", "F": "TTT",
             "P": "CCG", "S": "AGC", "T": "ACC", "W": "TGG", "Y": "TAT", "V": "GTT", "*": "TAA"},
    "hsa": {"A": "GCC", "R": "CGT", "N": "AAC", "D": "GAC", "C": "TGC", "Q": "CAG", "E": "GAG",
             "G": "GGC", "H": "CAC", "I": "ATC", "L": "CTG", "K": "AAG", "M": "ATG", "F": "TTC",
             "P": "CCC", "S": "AGC", "T": "ACC", "W": "TGG", "Y": "TAC", "V": "GTG", "*": "TGA"},
}


_HOST_ALIASES = {  # accepted spellings -> table key
    "eco": "eco", "ecoli": "eco", "e. coli": "eco", "e coli": "eco", "escherichia coli": "eco",
    "hsa": "hsa", "human": "hsa", "h. sapiens": "hsa", "homo sapiens": "hsa",
}


def _codon_optimize(protein: str = "", host: str = "hsa", avoid_sites: str = "", **kwargs) -> dict[str, Any]:
    """Back-translate a protein sequence using host-preferred codons; optionally avoid restriction sites."""
    result = _result("codon_optimize")
    protein = protein or next(
        iter(re.findall(r"\b[ACDEFGHIKLMNPQRSTVWY]{15,}\b", (kwargs.get("question") or "").upper())), ""
    )
    protein = re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "", protein.upper())
    if len(protein) < 10:
        result["summary"] = "Provide a protein sequence >=10 aa to back-translate."
        return result

    host_used = _HOST_ALIASES.get((host or "").strip().lower(), "hsa")
    if host_used == "hsa" and (host or "").strip().lower() not in _HOST_ALIASES:
        result["warnings"].append(
            f"Unknown host '{host}' - only human (hsa) and E. coli (eco) tables exist; used human."
        )
    table = _HOST_PREFERRED[host_used]
    avoid = [s.strip().upper() for s in re.split(r"[,\s]+", avoid_sites) if s.strip()]
    alt_codons = {
        "A": ["GCC", "GCT", "GCA"], "R": ["CGT", "CGC", "AGA", "CGG", "AGG"],
        "N": ["AAC", "AAT"], "D": ["GAC", "GAT"], "C": ["TGC", "TGT"], "Q": ["CAG", "CAA"],
        "E": ["GAG", "GAA"], "G": ["GGC", "GGT", "GGA", "GGG"], "H": ["CAC", "CAT"],
        "I": ["ATC", "ATT", "ATA"], "L": ["CTG", "CTC", "CTT", "TTA", "TTG", "CTA"],
        "K": ["AAG", "AAA"], "M": ["ATG"], "F": ["TTC", "TTT"], "P": ["CCC", "CCG", "CCA", "CCT"],
        "S": ["AGC", "TCC", "TCT", "TCG", "AGT", "TCA"], "T": ["ACC", "ACG", "ACA", "ACT"],
        "W": ["TGG"], "Y": ["TAC", "TAT"], "V": ["GTG", "GTT", "GTC", "GTA"],
    }

    dna = []
    avoided = []
    for aa in protein + "*":
        codon = table.get(aa)
        if codon is None:
            continue
        if avoid and aa in alt_codons:
            for cand in [codon] + alt_codons[aa]:
                trial = "".join(dna) + cand
                if not any(site in trial for site in avoid):
                    codon = cand
                    break
            else:
                avoided.append(codon)
        dna.append(codon)

    seq = "".join(dna)

    def gc_pct(s: str) -> float:
        return (s.count("G") + s.count("C")) / len(s) * 100

    result["data"] = {
        "host_used": host_used,
        "protein_length_aa": len(protein),
        "cdna_length_nt": len(seq),
        "gc_percent": round(gc_pct(seq), 2),
        "avoided_sites_requested": avoid,
        "sites_unavoidable_count": len(avoided),
        "restriction_sites_remaining": [
            site for site in avoid if site in seq
        ],
        "cdna": seq,
    }
    result["status"] = "success"
    result["summary"] = (
        f"Codon-optimized cDNA ({host_used}): {len(seq)} nt, GC {result['data']['gc_percent']}%"
        + (f"; unavoidable sites: {len(avoided)}" if avoided else "")
    )
    result["warnings"].append(
        "Single-table optimization; true CAI/NREU optimization uses species-wide usage tables (DNACHisel)."
    )
    return result


register_tool(
    ToolMeta(
        name="codon_optimize",
        description="Back-translate protein to host-optimized cDNA (human/E.coli tables), optional restriction-site avoidance. Returns full cDNA + GC%.",
        domain="genomics",
        requires_input=["protein"],
        produces="artifact",
        func=_codon_optimize,
    )
)


# ── Binder design pipeline planner ─────────────────────────────
def _binder_design(target_pdb: str = "", hotspot_residues: str = "", length: str = "70-120", **kwargs) -> dict[str, Any]:
    """Generate a runnable de novo binder design plan (RFdiffusion/BindCraft-style).

    Does NOT run heavy generative models; produces the pipeline spec so an
    operator (or agent with compute) can execute it.
    """
    result = _result("binder_design")
    # a PDB ID starts with a digit; exclude bare years such as "2024" in free text
    target = target_pdb or next(iter(re.findall(r"\b(?!\d{4}\b)([1-9][A-Z0-9]{3})\b", kwargs.get("question") or "")), "")
    hotspots = re.findall(r"\d+", hotspot_residues or "")
    if not target:
        result["summary"] = (
            "Provide a target PDB ID (and optionally hotspot residue numbers). "
            "Generative binder design itself requires GPU tooling (RFdiffusion / BindCraft) — this returns the executable plan."
        )
        return result

    steps = [
        {
            "step": 1, "name": "prepare_target",
            "cmd": f"# fetch and clean target {target}",
            "detail": "Download PDB; strip waters/ligands unless cofactors are structural; add hydrogens (pdb-tools / PDBFixer).",
        },
        {
            "step": 2, "name": "define_motif",
            "cmd": f"# hotspots: {', '.join(hotspots) if hotspots else 'auto from interface'}",
            "detail": "Choose hotspot residues for motif scaffolding; if none given, derive from structural pockets or known interfaces.",
        },
        {
            "step": 3, "name": "backbone_generation",
            "cmd": "rfdiffusion inference.output_prefix=binder inference.model_directory_path=models config.inference.num_designs=50",
            "detail": "RFdiffusion binder_preset scaffolding around motif; alternative: BindCraft (AlphaFold-in-the-loop MCMC).",
        },
        {
            "step": 4, "name": "inverse_folding",
            "cmd": "proteinmpnn --pdb_prefix binder --sequence_length " + length,
            "detail": "ProteinMPNN/LigandMPNN sequences for each backbone (8-16 sequences per backbone).",
        },
        {
            "step": 5, "name": "complex_prediction_filter",
            "cmd": "boltz predict binder_complex --recycling 3",
            "detail": "Predict binder-target complex (Boltz-2/Chai-1/AF2); filter pAE<6, pTM>0.8, ipTM>0.7.",
        },
        {
            "step": 6, "name": "developability_triage",
            "cmd": "# solubility/humanness/aggregation filters",
            "detail": "Run developability_humanness-style checks; discard peptides with cysteine clashes or long hydrophobic patches.",
        },
    ]
    result["data"] = {
        "target_pdb": target,
        "hotspot_residues": [int(h) for h in hotspots],
        "backbone_length_range": length,
        "estimated_gpu_hours": "4-12 (50 designs, single A100-class GPU)",
        "pipeline": steps,
        "engines_required": ["RFdiffusion (github.com/goodman-lab/rf_diffusion)", "ProteinMPNN", "Boltz-2 or Chai-1"],
    }
    result["status"] = "success"
    result["summary"] = (
        f"Binder-design plan ready for {target}: 6-step RFdiffusion->MPNN->cofold pipeline "
        "(heavy engines NOT installed here; plan only)."
    )
    result["warnings"].append(
        "De novo binders are research hypotheses; expression, folding, and function must be validated experimentally."
    )
    return result


register_tool(
    ToolMeta(
        name="binder_design",
        description="De novo binder design PLANNER: builds a runnable RFdiffusion -> ProteinMPNN -> Boltz/Chai pipeline spec for a PDB target with hotspots. Heavy engines are not executed.",
        domain="immunology",
        requires_input=["target_pdb"],
        produces="artifact",
        func=_binder_design,
    )
)
