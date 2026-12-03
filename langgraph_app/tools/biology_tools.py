"""
LangGraph LifeScienceBench — Biology Tools.
Protein sequence QC, FASTA parsing, amino acid composition.
"""

import math
import re
from collections import Counter
from io import StringIO
from typing import Any

from .registry import ToolMeta, register_tool

# ── Add knowledge tools import ────────────────────────────────
from .knowledge_tools import make_knowledge_tool, BIOLOGY_KNOWLEDGE_PROMPT

# Amino-acid letters that are not IUPAC nucleotide codes mark a peptide
_NON_NUCLEOTIDE = re.compile(r"[^ACGTUNRYSWKMBDHVN]")


# ── Tool 4: Protein Sequence QC ────────────────────────────────
def _protein_sequence_qc(
    question: str = "", sequence: str = "", **kwargs
) -> dict[str, Any]:
    """Parse and QC a protein/peptide sequence."""
    result: dict[str, Any] = {
        "tool": "protein_sequence_qc",
        "status": "abstain",
        "summary": "",
        "data": {},
        "warnings": [],
    }

    # Try to extract sequence from question if not provided directly
    if not sequence:
        seqs = re.findall(r"\b[ACDEFGHIKLMNPQRSTVWY]{20,}\b", question.upper())
        if not seqs:
            result["summary"] = (
                "No protein sequence ≥20 residues found. Provide a FASTA or raw sequence."
            )
            return result
        sequence = seqs[0]

    sequence = re.sub(r"\s+", "", sequence).upper()
    if not sequence:
        result["summary"] = "No protein sequence provided (whitespace only)."
        return result
    if len(sequence) >= 10 and set(sequence) <= set("ACGTUN"):
        # A, C, G, T are also one-letter amino acids, so DNA would pass as a "valid peptide"
        result["summary"] = (
            f"Input contains only nucleotide letters ({len(sequence)} nt) — this looks like "
            "DNA/RNA, not a protein. Use seq_stats for nucleotide statistics."
        )
        return result
    invalid_residues = set(sequence) - set("ACDEFGHIKLMNPQRSTVWY")
    composition = dict(Counter(sequence))

    result["data"] = {
        "length": len(sequence),
        "composition": composition,
        "invalid_residues": list(invalid_residues) if invalid_residues else [],
        "is_valid": len(invalid_residues) == 0,
        "aromatic_ratio": (
            round(sum(composition.get(aa, 0) for aa in "FWY") / len(sequence), 3)
            if sequence
            else 0
        ),
        "charged_ratio": (
            round(sum(composition.get(aa, 0) for aa in "DEKRH") / len(sequence), 3)
            if sequence
            else 0
        ),
    }

    if invalid_residues:
        result["warnings"].append(
            f"Invalid residues found: {', '.join(invalid_residues)}"
        )
    if len(sequence) < 20:
        result["warnings"].append("Sequence too short for reliable QC (<20 residues)")

    result["status"] = "success"
    result["summary"] = (
        f"Protein sequence QC: {len(sequence)} residues, {len(composition)} unique AAs"
    )
    result["warnings"].append(
        "No functional, structural, or clinical inference. Sequence validation only."
    )
    return result


register_tool(
    ToolMeta(
        name="protein_sequence_qc",
        description="Parse and QC a protein/peptide sequence — length, amino acid composition, invalid residues, aromatic/charged ratios. Provide a FASTA or raw sequence.",
        domain="biology",
        requires_input=["sequence"],
        produces="artifact",
        func=_protein_sequence_qc,
    )
)


# ── Tool 5: FASTA/GenBank Parser ───────────────────────────────
def _fasta_parser(fasta_text: str = "", **kwargs) -> dict[str, Any]:
    """Parse multi-record FASTA text and return per-record metadata."""
    result: dict[str, Any] = {
        "tool": "fasta_parser",
        "status": "abstain",
        "summary": "",
        "data": {},
        "warnings": [],
    }

    if not fasta_text:
        result["summary"] = "No FASTA text provided."
        return result

    try:
        records = []
        header = None
        seq_lines = []

        for line in fasta_text.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header:
                    seq = "".join(seq_lines)
                    records.append(
                        {
                            "id": header.split()[0],
                            "description": header,
                            "length": len(seq),
                            "sequence_preview": seq[:50]
                            + ("..." if len(seq) > 50 else ""),
                        }
                    )
                header = line[1:].strip()
                seq_lines = []
            else:
                seq_lines.append(re.sub(r"\s+", "", line).upper())

        if header:
            seq = "".join(seq_lines)
            records.append(
                {
                    "id": header.split()[0],
                    "description": header,
                    "length": len(seq),
                    "sequence_preview": seq[:50] + ("..." if len(seq) > 50 else ""),
                }
            )

        if not records:
            result["status"] = "none"
            result["summary"] = "No FASTA records found (expected '>' header lines followed by a sequence)."
            return result

        result["data"] = {
            "record_count": len(records),
            "records": records,
            "total_residues": sum(r["length"] for r in records),
        }
        result["status"] = "success"
        result["summary"] = (
            f"Parsed {len(records)} FASTA record(s), {result['data']['total_residues']} total residues"
        )
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="fasta_parser",
        description="Parse multi-record FASTA text — extract record IDs, descriptions, lengths, and sequence previews.",
        domain="biology",
        requires_input=["fasta_text"],
        produces="artifact",
        func=_fasta_parser,
    )
)


# ── Tool 6: Omics QC ───────────────────────────────────────────
def _omics_qc(csv_text: str = "", **kwargs) -> dict[str, Any]:
    """Basic QC for omics-style expression/matrix data."""
    result: dict[str, Any] = {
        "tool": "omics_qc",
        "status": "abstain",
        "summary": "",
        "data": {},
        "warnings": [],
    }

    if not csv_text:
        result["summary"] = "No CSV data provided for omics QC."
        return result

    try:
        import pandas as pd
        from io import StringIO

        df = pd.read_csv(StringIO(csv_text))
        if df.empty:
            result["summary"] = "CSV parsed but contains no rows or columns to QC."
            return result
        numeric_cols = list(df.select_dtypes("number").columns)

        result["data"] = {
            "rows": len(df),
            "columns": len(df.columns),
            "numeric_columns": numeric_cols,
            "missing_values": {k: int(v) for k, v in df.isna().sum().to_dict().items()},
            "missing_pct": {
                k: round(v, 2)
                for k, v in (df.isna().sum() / len(df) * 100).to_dict().items()
            },
        }

        if numeric_cols:
            # describe().to_dict() is nested {column: {stat: value}}
            stats = df[numeric_cols].describe().to_dict()

            def _rounded(value: float) -> float | None:
                # an all-NaN column yields NaN, which strict JSON (and the workbench) rejects
                value = float(value)
                return round(value, 3) if math.isfinite(value) else None

            result["data"]["numeric_summary"] = {
                col: {"mean": _rounded(stats[col]["mean"]), "std": _rounded(stats[col]["std"])}
                for col in numeric_cols
            }

        result["status"] = "success"
        result["summary"] = (
            f"Omics QC: {len(df)} rows, {len(numeric_cols)} numeric columns"
        )
        result["warnings"].append(
            "Preprocessing, batch effects, and feature definitions require expert review."
        )
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)

    return result


register_tool(
    ToolMeta(
        name="omics_qc",
        description="Basic QC for omics expression/matrix data — missing values, numeric summaries, column profiling. Provide CSV text.",
        domain="biology",
        requires_input=["csv_text"],
        produces="artifact",
        func=_omics_qc,
    )
)


# ── Tool: Biology Knowledge (LLM-powered, ALWAYS fires) ──────
register_tool(
    make_knowledge_tool(
        domain="biology",
        tool_name="biology_knowledge",
        description="Answer ANY biology question: molecular/cell biology, genetics, pathways, CRISPR, immunology, systems biology — open-ended. Always runs.",
        domain_label="Biology",
        system_prompt=BIOLOGY_KNOWLEDGE_PROMPT,
    )
)


# ── Quick Wins: Sequence Stats ─────────────────────────────────
def _seq_stats(sequence: str = "", k: int = 3, **kwargs) -> dict[str, Any]:
    """GC content, GC skew, k-mer spectrum for a nucleotide sequence."""
    result: dict[str, Any] = {
        "tool": "seq_stats", "status": "abstain", "summary": "", "data": {}, "warnings": [],
    }
    if not sequence:
        seqs = re.findall(r"\b[ACGTUN]{30,}\b", (kwargs.get("question") or "").upper())
        if not seqs:
            result["summary"] = "No nucleotide sequence >=30 nt found. Provide a raw DNA/RNA sequence."
            return result
        sequence = seqs[0]

    letters = re.sub(r"[^A-Za-z]", "", sequence.upper())
    if len(letters) >= 20 and len(_NON_NUCLEOTIDE.findall(letters)) / len(letters) > 0.10:
        # Peptides share A/C/G/T with DNA, so cleaning a protein yields a meaningless GC%
        result["summary"] = (
            "Sequence is mostly non-nucleotide letters — this looks like a protein/peptide. "
            "Use prot_props or protein_sequence_qc instead."
        )
        return result

    sequence = re.sub(r"[^ACGTUN]", "", sequence.upper())
    n = len(sequence)
    if n < 30:
        result["summary"] = f"Sequence too short after cleaning ({n} nt, need >=30)."
        return result

    try:
        k = int(k)
    except (TypeError, ValueError):
        k = 0
    if k < 1:
        # k <= 0 would count the empty k-mer n times and report it as the top k-mer
        result["summary"] = f"k must be a positive integer (got {k!r})."
        return result

    gc = sequence.count("G") + sequence.count("C")
    g, c = sequence.count("G"), sequence.count("C")
    kmers: dict[str, int] = {}
    for i in range(n - k + 1):
        kmer = sequence[i : i + k]
        if set(kmer) <= set("ACGT"):
            kmers[kmer] = kmers.get(kmer, 0) + 1
    top_kmers = sorted(kmers.items(), key=lambda x: -x[1])[:10]

    result["data"] = {
        "length": n,
        "gc_percent": round(gc / n * 100, 2),
        "gc_skew": round((g - c) / (g + c), 4) if (g + c) else None,
        "a_t_content_pct": round(
            (sequence.count("A") + sequence.count("T")) / n * 100, 2
        ),
        "top_kmers": [{"kmer": k_, "count": v} for k_, v in top_kmers],
    }
    result["status"] = "success"
    result["summary"] = (
        f"{n} nt | GC {result['data']['gc_percent']}% | GC skew {result['data']['gc_skew']}"
    )
    return result


register_tool(
    ToolMeta(
        name="seq_stats",
        description="Nucleotide sequence statistics: GC%, GC skew, AT content, top k-mers. Provide a raw DNA/RNA sequence.",
        domain="biology",
        requires_input=["sequence"],
        produces="artifact",
        func=_seq_stats,
    )
)


# ── Quick Wins: NCBI Fetch ─────────────────────────────────────
def _seq_fetch_ncbi(query: str = "", db: str = "nucleotide", retmax: int = 5, **kwargs) -> dict[str, Any]:
    """Search or fetch records from NCBI via EUtils (GenBank/FASTA metadata)."""
    from ._http import get_json, get_text, error_result

    result: dict[str, Any] = {
        "tool": "seq_fetch_ncbi", "status": "abstain", "summary": "", "data": {}, "warnings": [],
    }
    query = query or (kwargs.get("question") or "").strip()
    if not query:
        result["summary"] = "Provide an accession (e.g. NM_000546.2) or a search query."
        return result

    try:
        base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
        # accessions carry a long numeric part (NM_000546, NP_000537.3, P12345, NC_000001.11);
        # "TP53" or "BRCA1" are gene symbols and must go through esearch
        looks_like_accession = bool(re.fullmatch(r"[A-Z]{1,3}_?\d{4,}(?:\.\d+)?", query.strip()))
        ids = [query.strip()]
        if not looks_like_accession:
            search = get_json(
                f"{base}/esearch.fcgi",
                {"db": db, "term": query, "retmode": "json", "retmax": retmax},
            )
            ids = search.get("esearchresult", {}).get("idlist", [])
            if not ids:
                result["status"] = "none"
                result["summary"] = f"No NCBI {db} hits for: {query}"
                return result

        fasta = get_text(f"{base}/efetch.fcgi", {"db": db, "id": ",".join(ids[:retmax]), "rettype": "fasta", "retmode": "text"})
        if ">" not in fasta:
            # efetch answers an unknown identifier with plain error text, not with records
            result["status"] = "none"
            result["summary"] = f"NCBI {db} returned no records for '{query}': {fasta.strip()[:200]}"
            return result
        summaries = get_json(f"{base}/esummary.fcgi", {"db": db, "id": ",".join(ids[:retmax]), "retmode": "json"})
        docs = summaries.get("result", {}) if isinstance(summaries, dict) else {}
        uid_by_order = [str(u) for u in (docs.get("uids") or [])] or [str(i) for i in ids[:retmax]]

        records = []
        rec_index = 0
        for line in fasta.split(">"):
            if not line.strip():
                continue
            header, _, seq = line.partition("\n")
            seq = "".join(seq.split()).upper()
            uid = uid_by_order[rec_index] if rec_index < len(uid_by_order) else ""
            rec_index += 1
            meta = docs.get(uid, {}) if isinstance(docs, dict) else {}
            records.append({
                "id": header.split()[0] if header.split() else uid,
                "description": header.strip(),
                "length": len(seq),
                "organism": meta.get("organism", "") if isinstance(meta, dict) else "",
                "sequence_preview": seq[:60] + ("..." if len(seq) > 60 else ""),
                "sequence_full": seq if len(seq) <= 2000 else "",
            })

        result["data"] = {"count": len(records), "records": records}
        result["status"] = "success"
        result["summary"] = f"NCBI fetch: {len(records)} record(s) for '{query}'"
    except Exception as e:
        return error_result("seq_fetch_ncbi", e)

    return result


register_tool(
    ToolMeta(
        name="seq_fetch_ncbi",
        description="Fetch nucleotide/protein records from NCBI by accession or search query. Returns FASTA metadata, organism, lengths.",
        domain="biology",
        requires_input=["query"],
        produces="artifact",
        func=_seq_fetch_ncbi,
    )
)


# ── Quick Wins: BLAST ──────────────────────────────────────────
def _blast_search(sequence: str = "", rid: str = "", program: str = "blastn", database: str = "nt", hitlist_size: int = 5, wait_s: int = 120, **kwargs) -> dict[str, Any]:
    """Remote BLAST against NCBI (Put/Poll URL API).

    Two-phase usage: call with `sequence` to submit; if NCBI is busy the tool
    returns an RID - call again passing that `rid` to fetch results.
    """
    import time as _time
    import requests
    from ._http import error_result

    result: dict[str, Any] = {
        "tool": "blast_search", "status": "abstain", "summary": "", "data": {}, "warnings": [],
    }
    if not rid and not sequence:
        q = (kwargs.get("question") or "").upper()
        seqs = re.findall(r"\b[ACDEFGHIKLMNPQRSTVWY]{20,}\b", q) or re.findall(r"\b[ACGTUN]{20,}\b", q)
        if not seqs:
            result["summary"] = (
                "Provide a FASTA/raw sequence to submit, or an existing RID to "
                "fetch results of a prior submission."
            )
            return result
        sequence = seqs[0]

    if not rid:
        program = "blastp" if re.search(r"[DEFHIKLMNPQRSVWY]", re.sub(r"[ACGTUN]", "", sequence.upper())[:50]) and not re.search(r"^[ACGTUN]+$", sequence.upper()[:80]) else "blastn"
        database = database if database != "nt" else ("swissprot" if program == "blastp" else "nt")
    # when polling an existing RID the job's program/database are unknown: never echo the defaults
    job = {} if rid else {"program": program, "database": database}

    try:
        put_resp = ""
        if not rid:
            for attempt in range(3):
                try:
                    put_resp = requests.post(
                        "https://blast.ncbi.nlm.nih.gov/Blast.cgi",
                        data={"CMD": "Put", "PROGRAM": program, "DATABASE": database,
                              "QUERY": sequence.upper(), "HITLIST_SIZE": str(hitlist_size)},
                        timeout=60,
                        headers={"User-Agent": "LifeScienceBench/1.0"},
                    ).text
                    break
                except requests.RequestException:
                    if attempt == 2:
                        raise
                    _time.sleep(5 * (attempt + 1))

            rid_m = re.search(r"RID = (\S+)", put_resp)
            if not rid_m:
                result["status"] = "error"
                result["summary"] = "BLAST submission failed: no RID returned."
                return result
            rid = rid_m.group(1)

        ready = False
        seen_status = ""
        for poll_i in range(max(int(wait_s) // 5, 1)):
            _time.sleep(5)
            try:
                poll = requests.get(
                    "https://blast.ncbi.nlm.nih.gov/Blast.cgi",
                    params={"CMD": "Get", "FORMAT_OBJECT": "SearchInfo", "RID": rid},
                    timeout=60,
                ).text
            except requests.RequestException:
                continue
            m = re.search(r"Status=(\w+)", poll)
            seen_status = m.group(1) if m else seen_status
            if seen_status == "READY":
                ready = True
                break
            # UNKNOWN occurs briefly after submission (registration lag)
            if seen_status == "FAILED" or (seen_status == "UNKNOWN" and poll_i > 12):
                break

        if not ready:
            if seen_status in ("FAILED", "UNKNOWN"):
                result["status"] = "error"
                result["summary"] = f"BLAST job {rid} ended with Status={seen_status}. Resubmit."
                return result
            result["status"] = "abstain"
            result["data"] = {"rid": rid, **job, "status_seen": seen_status or "WAITING"}
            result["summary"] = (
                f"BLAST still running (RID={rid}, last status {seen_status or 'WAITING'}). "
                f"Call blast_search again passing this rid to fetch results."
            )
            result["warnings"].append("NCBI queues can exceed several minutes at peak times.")
            return result

        table = ""
        for attempt in range(3):
            try:
                table = requests.get(
                    "https://blast.ncbi.nlm.nih.gov/Blast.cgi",
                    params={"CMD": "Get", "FORMAT_TYPE": "Tabular", "RID": rid,
                            "DESCRIPTIONS": str(hitlist_size), "ALIGNMENTS": str(hitlist_size)},
                    timeout=90,
                ).text
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
                _time.sleep(5)

        hits = []
        for line in table.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            cols = line.split("\t")
            if len(cols) >= 12:
                hits.append({
                    "subject_id": cols[1], "percent_identity": float(cols[2]),
                    "alignment_length": int(cols[3]), "evalue": float(cols[10]),
                    "bitscore": float(cols[11]),
                })
        if not hits:
            result["status"] = "none"
            result["summary"] = "BLAST completed: no significant hits."
            return result

        result["data"] = {"rid": rid, **job, "hits": hits}
        result["status"] = "success"
        best = hits[0]
        result["summary"] = (
            f"Top BLAST{program[5:] if job else ''} hit: {best['subject_id']} "
            f"({best['percent_identity']}% id, e={best['evalue']:.2e})"
        )
        result["warnings"].append("Remote NCBI BLAST; results may vary between runs.")
    except Exception as e:
        return error_result("blast_search", e)

    return result


register_tool(
    ToolMeta(
        name="blast_search",
        description="Remote NCBI BLAST of a nucleotide or protein sequence. Returns top hits with identity, e-value, bitscore. Slow (~1 min).",
        domain="biology",
        requires_input=["sequence"],
        produces="artifact",
        func=_blast_search,
    )
)


# ── Quick Wins: FASTQ QC ───────────────────────────────────────
def _fastq_qc(fastq_text: str = "", **kwargs) -> dict[str, Any]:
    """QC summary over FASTQ text (quality scores, lengths, N content)."""
    result: dict[str, Any] = {
        "tool": "fastq_qc", "status": "abstain", "summary": "", "data": {}, "warnings": [],
    }
    if not fastq_text:
        result["summary"] = "No FASTQ text provided."
        return result

    lines = [l.rstrip("\r\n") for l in fastq_text.splitlines() if l.strip()]
    if len(lines) < 8 or lines[0][0] != "@":
        result["summary"] = "Input does not look like FASTQ (need '@' header + 4-line records)."
        return result

    n_reads = total_len = n_bases = low_q = n_count = 0
    q_sum = 0.0
    lengths: list[int] = []
    for i in range(0, len(lines) - 3, 4):
        seq, plus, qual = lines[i + 1], lines[i + 2], lines[i + 3]
        if lines[i][0] != "@" or not plus.startswith("+") or len(seq) != len(qual):
            # blank lines were dropped above; broken framing means a record was shifted
            result["status"] = "error"
            result["summary"] = (
                f"Malformed FASTQ near record {n_reads + 1}: expected 4-line reads "
                "(@header / sequence / + / quality of equal length)."
            )
            return result
        n_reads += 1
        lengths.append(len(seq))
        n_bases += len(seq)
        n_count += seq.upper().count("N")
        q_sum += sum(ord(c) - 33 for c in qual)
        low_q += sum(1 for c in qual if ord(c) - 33 < 20)
        if n_reads >= 50000:
            break

    result["data"] = {
        "reads_scanned": n_reads,
        "mean_length": round(sum(lengths) / len(lengths), 1) if lengths else 0,
        "min_max_length": [min(lengths), max(lengths)] if lengths else [0, 0],
        "mean_quality_phred": round(q_sum / n_bases, 2) if n_bases else 0,
        "percent_below_q20": round(low_q / n_bases * 100, 2) if n_bases else 0,
        "percent_N": round(n_count / n_bases * 100, 3) if n_bases else 0,
    }
    result["status"] = "success"
    result["summary"] = (
        f"FASTQ QC ({n_reads} reads): mean Q {result['data']['mean_quality_phred']}, "
        f"{result['data']['percent_below_q20']}% bases below Q20"
    )
    result["warnings"].append("First reads only — not a substitute for FastQC/MultiQC on full files.")
    if len(lines) % 4:
        result["warnings"].append(f"Ignored {len(lines) % 4} trailing line(s) that do not form a complete read.")
    return result


register_tool(
    ToolMeta(
        name="fastq_qc",
        description="Quick QC over FASTQ text: read count, length distribution, mean Phred quality, % below Q20, % N. Paste FASTQ text.",
        domain="biology",
        requires_input=["fastq_text"],
        produces="artifact",
        func=_fastq_qc,
    )
)


# ── Quick Wins: Count Matrix QC ────────────────────────────────
def _count_matrix_qc(csv_text: str = "", **kwargs) -> dict[str, Any]:
    """Sample-level QC for a gene x sample raw count matrix (rows=genes, cols=samples)."""
    result: dict[str, Any] = {
        "tool": "count_matrix_qc", "status": "abstain", "summary": "", "data": {}, "warnings": [],
    }
    if not csv_text:
        result["summary"] = "No CSV provided. Expected rows=genes, columns=samples."
        return result

    try:
        import pandas as pd
        df = pd.read_csv(StringIO(csv_text), index_col=0)
        if df.shape[0] == 0:
            result["summary"] = "CSV parsed but contains no rows to QC."
            return result
        numeric = df.select_dtypes("number")
        if numeric.shape[1] == 0:
            result["summary"] = (
                "No numeric sample columns found. Expected rows=genes, columns=samples with raw counts."
            )
            return result
        # Gene annotations (strings) are not samples: sum and compare counts only
        lib_sizes = numeric.sum(axis=0)

        result["data"] = {
            "genes_rows": int(df.shape[0]),
            "samples_cols": int(numeric.shape[1]),
            "annotation_columns": [c for c in df.columns if c not in numeric.columns],
            "library_sizes": {c: int(v) for c, v in lib_sizes.items()},
            "library_size_fold_range": round(float(lib_sizes.max() / max(lib_sizes.min(), 1)), 2),
            "zero_fraction_pct": round(float((numeric == 0).mean().mean() * 100), 2),
            "negative_values": bool((numeric < 0).any().any()),
            "non_integer_counts": bool((numeric.dropna() % 1 != 0).any().any()),
        }
        result["status"] = "success"
        result["summary"] = (
            f"Count matrix QC: {df.shape[0]} genes x {numeric.shape[1]} samples, "
            f"library size range {int(lib_sizes.min())}-{int(lib_sizes.max())}"
        )
        if result["data"]["library_size_fold_range"] > 3:
            result["warnings"].append("Library sizes differ >3x — normalization required before DE.")
        if result["data"]["negative_values"]:
            result["warnings"].append("Negative values present — this is not a raw count matrix (already normalized?).")
        if result["data"]["non_integer_counts"]:
            result["warnings"].append("Non-integer counts detected — use methods for normalized data (limma-voom/linear models).")
    except Exception as e:
        result["status"] = "error"
        result["summary"] = str(e)
    return result


register_tool(
    ToolMeta(
        name="count_matrix_qc",
        description="Sample-level QC for a gene-by-sample raw count matrix (CSV): library sizes, zero fraction, integer check, normalization flags.",
        domain="biology",
        requires_input=["csv_text"],
        produces="artifact",
        func=_count_matrix_qc,
    )
)


# ── Quick Wins: Protein Properties ─────────────────────────────
_KD = {"I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8, "G": -0.4,
       "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6, "H": -3.2, "E": -3.5,
       "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5}
_MW = {"A": 89.09, "R": 174.20, "N": 132.12, "D": 133.10, "C": 121.16, "E": 147.13,
       "Q": 146.15, "G": 75.07, "H": 155.16, "I": 131.17, "L": 131.17, "K": 146.19,
       "M": 149.21, "F": 165.19, "P": 115.13, "S": 105.09, "T": 119.12, "W": 204.23,
       "Y": 181.19, "V": 117.15}
# pKa set of Biopython's IsoelectricPoint module (Bjellqvist et al., Electrophoresis 1993, as used
# by ProtParam): the N-terminal pKa depends on the first residue, the C-terminal one on Asp/Glu ends.
_PK_N_DEFAULT, _PK_C_DEFAULT = 7.5, 3.55
_PK_POS_SIDE = {"K": 10.0, "R": 12.0, "H": 5.98}
_PK_NEG_SIDE = {"D": 4.05, "E": 4.45, "C": 9.0, "Y": 10.0}
_PK_N_TERM = {"A": 7.59, "M": 7.0, "S": 6.93, "P": 8.36, "T": 6.82, "V": 7.44, "E": 7.7}
_PK_C_TERM = {"D": 4.55, "E": 4.75}


def _net_charge(seq: str, ph: float) -> float:
    n_term = _PK_N_TERM.get(seq[0], _PK_N_DEFAULT)
    c_term = _PK_C_TERM.get(seq[-1], _PK_C_DEFAULT)
    pos = 1 / (1 + 10 ** (ph - n_term)) + sum(
        1 / (1 + 10 ** (ph - p)) for p in (_PK_POS_SIDE[a] for a in seq if a in _PK_POS_SIDE)
    )
    neg = 1 / (1 + 10 ** (c_term - ph)) + sum(
        1 / (1 + 10 ** (p - ph)) for p in (_PK_NEG_SIDE[a] for a in seq if a in _PK_NEG_SIDE)
    )
    return pos - neg


def _prot_props(sequence: str = "", **kwargs) -> dict[str, Any]:
    """Physicochemical properties of a protein sequence (pure Python ProtParam subset)."""
    result: dict[str, Any] = {
        "tool": "prot_props", "status": "abstain", "summary": "", "data": {}, "warnings": [],
    }
    if sequence:
        raw_input = sequence
    else:
        # From free text only trust an unambiguous peptide token; ordinary long
        # English words ("pharmacokinetics") must never be read as a sequence
        tokens = re.findall(
            r"\b[ACDEFGHIKLMNPQRSTVWY]{20,}\b", (kwargs.get("question") or "").upper()
        )
        raw_input = tokens[0] if tokens else ""
    if not raw_input:
        result["summary"] = "No protein sequence found. Provide a FASTA or raw sequence."
        return result

    letters = re.sub(r"[^A-Za-z]", "", raw_input.upper())
    if len(letters) >= 10 and set(letters) <= set("ACGTUN"):
        result["summary"] = (
            f"Input contains only nucleotide letters ({len(letters)} nt) — this looks like "
            "DNA/RNA, not a protein. Use seq_stats for nucleotide statistics."
        )
        return result
    invalid = sorted(set(re.sub(r"[ACDEFGHIKLMNPQRSTVWY]", "", letters)))
    sequence = re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "", raw_input.upper())
    n = len(sequence)
    if n < 5:
        result["summary"] = (
            f"Sequence too short after cleaning ({n} valid residues"
            + (f"; invalid characters: {', '.join(invalid)}" if invalid else "") + ")."
        )
        return result
    if invalid:
        result["warnings"].append(
            f"Invalid/ambiguous residues removed before calculation: {', '.join(invalid)} "
            f"(kept {n} valid of {len(raw_input)} input characters)."
        )

    mw = sum(_MW[a] for a in sequence) - (n - 1) * 18.02
    gravy = sum(_KD[a] for a in sequence) / n
    lo, hi = 0.0, 14.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if _net_charge(sequence, mid) > 0:
            lo = mid
        else:
            hi = mid

    comp = Counter(sequence)
    charged = sum(comp.get(a, 0) for a in "DEKRH")
    aromatic = sum(comp.get(a, 0) for a in "FWY")

    result["data"] = {
        "length": n,
        "molecular_weight_da": round(mw, 1),
        "isoelectric_point": round((lo + hi) / 2, 2),
        "gravy_hydropathy": round(gravy, 3),
        "aromatic_fraction": round(aromatic / n, 3),
        "charged_fraction": round(charged / n, 3),
        "composition_top5": dict(sorted(comp.items(), key=lambda x: -x[1])[:5]),
    }
    result["status"] = "success"
    result["summary"] = (
        f"{n} aa | MW {mw:.0f} Da | pI {result['data']['isoelectric_point']} | GRAVY {result['data']['gravy_hydropathy']}"
    )
    result["warnings"].append(
        "Hydrophobic GRAVY >0 suggests membrane-associated/insoluble tendency; verify experimentally."
    )
    return result


register_tool(
    ToolMeta(
        name="prot_props",
        description="Protein physicochemical properties: MW, pI, GRAVY hydropathy, aromaticity, charge fractions. Provide a protein sequence.",
        domain="biology",
        requires_input=["sequence"],
        produces="artifact",
        func=_prot_props,
    )
)


# ── Quick Wins: Structure Fetch ────────────────────────────────
def _struct_fetch(identifier: str = "", **kwargs) -> dict[str, Any]:
    """Fetch PDB entry metadata or AlphaFold DB model availability."""
    from ._http import get_json, error_result

    result: dict[str, Any] = {
        "tool": "struct_fetch", "status": "abstain", "summary": "", "data": {}, "warnings": [],
    }
    ident = (identifier or kwargs.get("question", "")).strip().upper()
    m = re.search(r"\b([1-9][A-Z0-9]{3})\b", ident)
    u_m = re.search(r"\b([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})\b", ident)
    if not m and not u_m:
        result["summary"] = "Provide a PDB ID (e.g. 1CRN) or UniProt accession (e.g. P04637)."
        return result

    try:
        data: dict[str, Any] = {}
        if m:
            pdb_id = m.group(1)
            entry = get_json(f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}")
            data["source"] = "RCSB PDB"
            data["pdb_id"] = pdb_id
            data["title"] = entry.get("struct", {}).get("title", "")
            data["method"] = ", ".join(entry.get("exptl", [{}])[0].get("method", "").split("_")) if entry.get("exptl") else ""
            data["resolution_a"] = (entry.get("rcsb_entry_info", {}).get("resolution_combined") or [None])[0]
            data["deposited"] = entry.get("rcsb_accession_info", {}).get("deposit_date", "")
            data["download_url"] = f"https://files.rcsb.org/download/{pdb_id}.pdb"
        elif u_m:
            uniprot = u_m.group(1)
            # Documented AlphaFold API returns current file URLs (version-proof)
            import requests as _rq
            api = get_json(f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot}")
            entry = api[0] if isinstance(api, list) and api else {}
            data["source"] = "AlphaFold DB"
            data["uniprot"] = uniprot
            data["model_available"] = bool(entry)
            data["download_url"] = entry.get("pdbUrl") or entry.get("cifUrl") or ""
            data["latest_version"] = entry.get("latestVersion", "")
            data["organism"] = entry.get("organismScientificName", "")
            if not entry:
                up = get_json(f"https://rest.uniprot.org/uniprotkb/{uniprot}.json")
                data["protein_name"] = (up.get("proteinDescription", {})
                                          .get("recommendedName", {})
                                          .get("fullName", {}).get("value", ""))
        result["data"] = data
        result["status"] = "success"
        label = data.get("pdb_id") or data.get("uniprot")
        result["summary"] = f"Structure lookup [{label}]: {data.get('title') or data.get('protein_name', 'model')}"
    except Exception as e:
        return error_result("struct_fetch", e)

    return result


register_tool(
    ToolMeta(
        name="struct_fetch",
        description="Fetch structural data metadata: RCSB PDB entries (title, method, resolution, download URL) or AlphaFold DB models by UniProt ID.",
        domain="biology",
        requires_input=["identifier"],
        produces="artifact",
        func=_struct_fetch,
    )
)


# ── Quick Wins: Primer Design ──────────────────────────────────
def _tm_wallace(primer: str) -> float:
    return 2 * (primer.count("A") + primer.count("T")) + 4 * (primer.count("G") + primer.count("C"))


def _primer_design(sequence: str = "", amplicon_min: int = 100, amplicon_max: int = 400, **kwargs) -> dict[str, Any]:
    """Design simple PCR primers (primer3-py if available, heuristic fallback)."""
    result: dict[str, Any] = {
        "tool": "primer_design", "status": "abstain", "summary": "", "data": {}, "warnings": [],
    }

    def gc_frac(s: str) -> float:
        return (s.count("G") + s.count("C")) / len(s)

    if sequence:
        sequence = re.sub(r"[^ACGTU]", "", sequence.upper()).replace("U", "T")
    else:
        seqs = re.findall(r"\b[ACGTU]{40,}\b", (kwargs.get("question") or "").upper())
        if not seqs:
            result["summary"] = "Need a DNA template >=40 nt for primer design."
            return result
        sequence = seqs[0]

    engine_note = "primer3-py is not installed (pip install primer3-py) - using the heuristic fallback."
    try:
        import primer3.bindings  # noqa: F401
        import primer3

        pairs = primer3.bindings.design_primers(
            {"SEQUENCE_ID": "tmpl", "SEQUENCE_TEMPLATE": sequence},
            {"PRIMER_PRODUCT_SIZE_RANGE": [[amplicon_min, amplicon_max]],
             "PRIMER_NUM_RETURN": 3},
        )
        out = []
        for i in range(pairs.get("PRIMER_PAIR_NUM_RETURNED", 0)):
            out.append({
                "forward": pairs[f"PRIMER_LEFT_{i}_SEQUENCE"],
                "reverse": pairs[f"PRIMER_RIGHT_{i}_SEQUENCE"],
                "product_size": int(pairs[f"PRIMER_PAIR_{i}_PRODUCT_SIZE"]),
                "forward_tm": round(pairs[f"PRIMER_LEFT_{i}_TM"], 1),
                "reverse_tm": round(pairs[f"PRIMER_RIGHT_{i}_TM"], 1),
                "penalty": round(pairs[f"PRIMER_PAIR_{i}_PENALTY"], 2),
            })
        result["data"] = {"engine": "primer3-py", "pairs": out}
        result["status"] = "success" if out else "none"
        result["summary"] = f"Primer3 returned {len(out)} primer pair(s)"
        return result
    except ImportError:
        pass
    except Exception as e:
        engine_note = f"primer3 failed ({e}) - using the heuristic fallback."

    # Heuristic fallback: scan forward primers from the 5' end and, for each one,
    # place the reverse primer so the product lands inside the requested amplicon
    # range (matching Tm between the two primers when several positions qualify).
    lo = max(int(amplicon_min), 40)
    hi = max(int(amplicon_max), lo)
    n = len(sequence)
    if n < 44:
        result["summary"] = f"Template is {n} nt - too short for a forward/reverse primer pair (need >=44 nt)."
        return result
    if n < lo:
        # A short template cannot yield the requested product size: design across what exists
        result["warnings"].append(
            f"Template is {n} nt, shorter than the {amplicon_min}-{amplicon_max} bp amplicon "
            f"window - searching products of 44-{n} bp (up to the full template) instead."
        )
        lo, hi = 44, n

    def _usable(p: str) -> bool:
        return 40 <= gc_frac(p) * 100 <= 60 and 50 <= _tm_wallace(p) <= 62

    best = None
    for length in (20, 19, 21, 18, 22):
        for fi in range(0, min(max(n - lo, 0), 300) + 1):
            fwd = sequence[fi:fi + length]
            # 3' GC clamp: last base of the forward primer
            if not _usable(fwd) or fwd[-1] not in "GC":
                continue
            for rj in range(fi + lo - length, fi + hi - length + 1):
                if rj + length > n:
                    break
                site = sequence[rj:rj + length]
                # ...and first top-strand base of the reverse primer's binding site
                if not _usable(site) or site[0] not in "GC":
                    continue
                tm_gap = abs(_tm_wallace(fwd) - _tm_wallace(site))
                if best is None or tm_gap < best[0]:
                    best = (tm_gap, fi, fwd, rj, site)
            if best is not None:
                break
        if best is not None:
            break
    if best is None:
        result["status"] = "none"
        result["summary"] = (
            f"No primer pair yielding a {lo}-{hi} bp amplicon meets the heuristic filters "
            "(GC 40-60%, Wallace Tm 50-62 C, 3' GC clamp)."
        )
        result["warnings"].append(engine_note)
        return result
    _, fi, fwd, rj, rev_rc = best
    rev_comp = str.maketrans("ACGT", "TGCA")
    rev = rev_rc.translate(rev_comp)[::-1]
    product = rj + len(fwd) - fi
    result["data"] = {
        "engine": "heuristic (Wallace Tm)",
        "pairs": [{
            "forward": fwd, "reverse": rev,
            "forward_tm": _tm_wallace(fwd), "reverse_tm": _tm_wallace(rev),
            "product_size": product,
            "forward_gc_pct": round(gc_frac(fwd) * 100, 1),
            "reverse_gc_pct": round(gc_frac(rev) * 100, 1),
        }],
    }
    result["status"] = "success"
    result["summary"] = f"Heuristic primer pair: product {product} bp, Tm {_tm_wallace(fwd)}/{_tm_wallace(rev)} C"
    result["warnings"].extend([
        "Heuristic design only — no dimer/hairpin/off-target checks.",
        "Verify specificity with NCBI Primer-BLAST before ordering.",
        engine_note,
    ])
    return result


register_tool(
    ToolMeta(
        name="primer_design",
        description="PCR primer design on a DNA template (primer3-py engine when installed, Wallace-Tm heuristic otherwise). Returns pairs with Tm/GC/product size.",
        domain="biology",
        requires_input=["sequence"],
        produces="artifact",
        func=_primer_design,
    )
)


# ── Quick Wins: Variant Annotate ───────────────────────────────
def _variant_annotate(hgvs: str = "", species: str = "human", **kwargs) -> dict[str, Any]:
    """Ensembl VEP REST annotation for an HGVS notation."""
    result: dict[str, Any] = {
        "tool": "variant_annotate", "status": "abstain", "summary": "", "data": {}, "warnings": [],
    }
    hgvs = hgvs or next(iter(re.findall(
        r"(?:[A-Za-z0-9_]+:)?[gcnp]\.\d+[ACGT]>[ACGT]|(?:[A-Za-z0-9_]+:)?[cp]\.[A-Z]\d+[A-Z*]",
        kwargs.get("question") or "")), "")
    hgvs = hgvs.strip()
    if not hgvs:
        result["summary"] = "Provide HGVS notation (e.g. AGT:c.803T>C or chr7:g.140453136A>T or ENST00000257290.9:c.1376T>C)."
        return result

    try:
        import requests as _rq
        from ._http import quote_path

        url = f"https://rest.ensembl.org/vep/{quote_path(species)}/hgvs/{quote_path(hgvs, safe=':')}"
        resp = _rq.get(
            url,
            params={"content-type": "application/json"},
            headers={"Content-Type": "application/json", "User-Agent": "LifeScienceBench/1.0"},
            timeout=25,
        )
        if resp.status_code != 200:
            detail = ""
            try:
                detail = resp.json().get("error", "")
            except Exception:
                detail = resp.text[:150]
            result["status"] = "error"
            result["summary"] = f"VEP rejected '{hgvs}' ({resp.status_code}): {detail[:250]}"
            return result
        payload = resp.json()
        items = payload if isinstance(payload, list) else [payload]
        annotations = []
        for item in items:
            for tc in item.get("transcript_consequences", [])[:5]:
                annotations.append({
                    "gene_symbol": tc.get("gene_symbol"),
                    "feature": tc.get("feature_id") or tc.get("transcript_id"),
                    "consequence_terms": tc.get("consequence_terms"),
                    "amino_acids": tc.get("amino_acids"),
                    "sift": tc.get("sift_prediction"),
                    "polyphen": tc.get("polyphen_prediction"),
                    "canonical": bool(tc.get("canonical")),
                })
        most_severe = item.get("most_severe_consequence") if items else None
        if not annotations and not most_severe:
            result["status"] = "none"
            result["summary"] = f"VEP returned no transcript consequence for '{hgvs}'."
            return result
        result["data"] = {"input": hgvs, "most_severe_consequence": most_severe, "annotations": annotations[:5]}
        result["status"] = "success"
        gene = next((a["gene_symbol"] for a in annotations if a["gene_symbol"]), "?")
        result["summary"] = f"VEP: {hgvs} -> {most_severe} (gene {gene})"
        result["warnings"].append("Research annotation only — clinical interpretation requires certified workflows (ACMG/AMP).")
    except Exception as e:
        return error_result("variant_annotate", e)

    return result


register_tool(
    ToolMeta(
        name="variant_annotate",
        description="Ensembl VEP REST consequence prediction for an HGVS variant (gene, transcript, consequence terms, SIFT/PolyPhen). Research-only.",
        domain="biology",
        requires_input=["hgvs"],
        produces="artifact",
        func=_variant_annotate,
    )
)
