"""
Vendored subset of lifesciencebench-v0.3.2 bench modules.
Only the functions actually used by rag_tools.py — no Pydantic, no extra deps.
"""

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# ── Evidence dataclass (replaces bench.core.models.Evidence) ──
@dataclass
class Evidence:
    citation: str
    document: str
    chunk: int
    excerpt: str
    score: float


# ── CORPUS path (replaces bench.core.storage) ─────────────────
_REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS = _REPO_ROOT / "data" / "corpus"
CORPUS.mkdir(parents=True, exist_ok=True)

_ALLOWED_CORPUS_EXTS = {
    ".txt",
    ".md",
    ".csv",
    ".json",
    ".fasta",
    ".fa",
    ".faa",
    ".pdb",
    ".fhir",
}


def _safe_filename(name: str) -> str:
    """Sanitize any user-supplied filename to prevent path traversal."""
    cleaned = Path(name.replace("\\", "/")).name.strip()
    if not cleaned or cleaned in {".", ".."}:
        cleaned = "uploaded_document.txt"
    if Path(cleaned).suffix.lower() not in _ALLOWED_CORPUS_EXTS:
        cleaned = f"{cleaned}.txt"
    return cleaned


# ── bench/rag/hybrid.py ───────────────────────────────────────
_CHUNK_SIZE = 900
# A chunk scoring below this share of the best chunk is not about the question
_MIN_RELATIVE_SCORE = 0.35
# A chunk has to carry at least this share of the question's (IDF-weighted) topic terms
_MIN_TERM_MASS = 0.3
# Function words, question phrasing and generic paper vocabulary that carry no topic: never
# scored as a match ("trial", "patients" or "reported" are in almost every evidence note)
_STOP = frozenset(
    """
    a an the and or but if of at by for with about against between into through during before
    after above below to from up down in out on off over under again further then once here
    there when where why how all any both each few more most other some such no nor not only
    own same so than too very can will just should now is are was were be been being have has
    had do does did would could may might must shall it its this that these those i we you he
    she they them their our us my me what which who whom whose say says said tell please provide
    given following based using use used also per internal local notes note evidence corpus
    document documents summary describe explain find show list give
    trial trials study studies reported report reports result results outcome outcomes patient
    patients clinical data analysis method methods research review reviews found showed shown
    however because therefore thus among across within without via either neither another first
    second third high low increased decreased reduced associated compared respectively
    significantly including well year years month months week weeks day days time
    """.split()
)


def _stem(token: str) -> str:
    """Fold the common English plural so "patients" and "patient" are one concept."""
    return token[:-1] if len(token) > 4 and token.endswith("s") and not token.endswith("ss") else token


def _terms(text: str) -> list[str]:
    """Every topic term of ``text``: 3+ character lower-case words, plural-folded, no stop
    words (repeats kept, so they can be counted)."""
    return [
        s
        for t in re.findall(r"[a-z0-9]{3,}", text.lower())
        for s in [_stem(t)]
        if t not in _STOP and s not in _STOP
    ]


def _content(text: str) -> set[str]:
    return set(_terms(text))


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]{3,}", text.lower())


def _split_long(paragraph: str, size: int) -> list[str]:
    """Pieces of at most ``size`` characters built from whole lines (a longer line is hard-cut)."""
    pieces: list[str] = []
    cur = ""
    for raw in paragraph.splitlines():
        ln = raw.strip()
        for part in (ln[i : i + size] for i in range(0, len(ln), size)):
            if cur and len(cur) + len(part) + 1 > size:
                pieces.append(cur)
                cur = part
            else:
                cur = f"{cur}\n{part}" if cur else part
    if cur:
        pieces.append(cur)
    return pieces


_HEADING_LINE = re.compile(r"^#+\s")


def _windows(text: str, size: int = _CHUNK_SIZE) -> list[str]:
    """Chunks of whole paragraphs (about ``size`` characters).

    A markdown heading is kept with the paragraph it announces and a paragraph is only split
    when it is longer than ``size`` itself, so a chunk never opens mid-sentence for a document
    with blank lines; a document without them falls back to whole lines. Every chunk after
    the first repeats a short title line so the heading travels with its body.
    """
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paras:
        return []
    title = paras[0] if "\n" not in paras[0] and len(paras[0]) <= 160 else ""
    units: list[str] = []
    for para in paras[1:] if title else paras:
        if units and "\n" not in units[-1] and _HEADING_LINE.match(units[-1]):  # bare heading
            units[-1] = f"{units[-1]}\n{para}"
        else:
            units.append(para)
    chunks: list[str] = []
    cur = title
    for unit in units:
        # only a unit longer than the budget is cut, at line boundaries
        for part in [unit] if len(unit) <= size else _split_long(unit, size):
            if cur and cur != title and len(cur) + len(part) + 1 > size:
                chunks.append(cur)
                cur = f"{title}\n{part}" if title else part
            else:
                cur = f"{cur}\n{part}" if cur else part
    if cur:
        chunks.append(cur)
    return chunks


_chunk_cache: tuple[tuple, list[tuple[str, int, str]]] | None = None


def _corpus_signature() -> tuple:
    sig = []
    for p in sorted(CORPUS.glob("*")):
        if p.is_file() and p.suffix.lower() in _ALLOWED_CORPUS_EXTS:
            st = p.stat()
            sig.append((p.name, st.st_mtime_ns, st.st_size))
    return tuple(sig)


def _chunks() -> list[tuple[str, int, str]]:
    """(document, chunk index, text) for every corpus file; re-read only when a file changes."""
    global _chunk_cache
    sig = _corpus_signature() if CORPUS.exists() else ()
    if _chunk_cache is not None and _chunk_cache[0] == sig:
        return _chunk_cache[1]
    out: list[tuple[str, int, str]] = []
    for name, _mtime, _size in sig:
        text = (CORPUS / name).read_text(encoding="utf-8", errors="replace")
        out.extend((name, i, chunk) for i, chunk in enumerate(_windows(text)))
    _chunk_cache = (sig, out)
    return out


# ── query-focused passage ─────────────────────────────────────
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'\-])")  # also before a "- " list item
_PASSAGE_LIMIT = 420


_BULLET = re.compile(r"^[-*\u2022]\s+")


def _sentences(chunk: str) -> list[str]:
    """Sentences of a chunk: soft line wraps are joined, the title and every markdown
    heading open a new sentence (a heading is quoted together with the text under it)."""
    lines = [ln.strip() for ln in chunk.splitlines() if ln.strip()]
    if not lines:
        return []
    blocks = [lines[0].lstrip("#").strip()]  # the title stands alone
    for raw in lines[1:]:
        ln = raw.lstrip("#").strip()
        if not ln:
            continue
        if _HEADING_LINE.match(raw):
            blocks.append(ln)
        else:
            blocks[-1] = f"{blocks[-1]} {ln}"
    sents = [blocks[0]]
    for block in blocks[1:]:
        sents.extend(_BULLET.sub("", s.strip()) for s in _SENTENCE_END.split(block) if s.strip())
    return sents


def key_passage(
    chunk: str, query: str, weights: dict[str, float] | None = None, limit: int = _PASSAGE_LIMIT
) -> tuple[str, list[str]] | None:
    """The sentence(s) of ``chunk`` that cover the most query terms -> (passage, matched_terms).

    None when no sentence (other than the repeated title) mentions a query term. A second
    sentence is quoted as well when it adds several new terms or scores nearly as well as
    the best one; ``weights`` is IDF by term.
    """
    sents = _sentences(chunk)
    q = _content(query)
    scored = []
    for i, s in enumerate(sents[1:], start=1):
        hit = q & _content(s)
        if hit:
            scored.append((sum((weights or {}).get(t, 1.0) for t in hit), i, hit))
    if not scored:
        return None
    scored.sort(key=lambda item: (-item[0], item[1]))
    picked, covered = [scored[0][1]], set(scored[0][2])
    for score, i, hit in scored[1:]:
        if len(picked) >= 3 or sum(len(sents[j]) for j in picked) >= limit // 2:
            break
        if len(hit - covered) >= 2 or score >= 0.8 * scored[0][0]:
            picked.append(i)
            covered |= hit
    picked.sort()
    room = limit // len(picked)
    parts = []
    for n, i in enumerate(picked):
        stop = picked[n + 1] if n + 1 < len(picked) else len(sents)
        text = sents[i]
        for j in range(i + 1, stop):  # let the sentence run on while there is room
            if len(text) + len(sents[j]) + 1 > room:
                break
            text += f" {sents[j]}"
        parts.append(text)
    passage = " [...] ".join(parts)
    # report the words as they appear in the passage, not their plural-folded keys
    shown = {w for w in _words(passage) if w not in _STOP and _stem(w) in covered}
    return passage, sorted(shown)


def _body(idx: int, text: str) -> str:
    """Chunk text without its title line.

    Every chunk after the first repeats the title for context only, and a markdown heading
    is a label rather than evidence: a question that matches nothing but the title is not a
    match (a plain-text title still counts for the opening chunk).
    """
    first, sep, rest = text.partition("\n")
    if sep and (idx or _HEADING_LINE.match(first)):
        return rest
    return text


def passage_text(idx: int, chunk: str, query: str, weights: dict[str, float] | None = None) -> tuple[str, list[str]]:
    """Excerpt shown for a retrieved chunk: the query-focused passage, else the head of its body."""
    hit = key_passage(chunk, query, weights)
    if hit:
        return hit
    head = _body(idx, chunk).strip()
    return head[:300] + ("..." if len(head) > 300 else ""), []


def _idf(cs: list[tuple[str, int, str]]) -> dict[str, float]:
    df = Counter(t for _, idx, x in cs for t in _content(_body(idx, x)))
    n = max(1, len(cs))
    return {t: math.log((n + 1) / (d + 1)) for t, d in df.items()}


def retrieve_hybrid(query: str, k: int = 8, diversity: int = 3) -> list[Evidence]:
    cs = _chunks()
    q = _content(query)
    if not cs or not q:
        return []
    N = max(1, len(cs))
    idf = _idf(cs)
    # A term absent from the corpus is often a synonym of one that is there (pharmacy /
    # pharmacist): it dilutes the question less than a term every chunk could have matched
    unseen = math.log((N + 1) / 3)
    mass_q = sum(idf.get(t, unseen) for t in q)
    scores: list[tuple[float, str, int, str]] = []
    q_joined = " ".join(sorted(q))
    qa = {q_joined[i : i + 3] for i in range(max(0, len(q_joined) - 2))}
    for name, idx, x in cs:
        body = _body(idx, x)
        hit = q & _content(body)
        # One shared word is not evidence: the chunk has to cover the question, not brush it
        mass = sum(idf.get(t, unseen) for t in hit)
        if not hit or mass < _MIN_TERM_MASS * mass_q or (len(hit) == 1 and len(q) > 1 and mass < 0.5 * mass_q):
            continue
        tf = Counter(_terms(body))
        lex = sum((1 + math.log(tf[t])) * idf.get(t, unseen) for t in hit)
        xl = body.lower()
        xa = {xl[i : i + 3] for i in range(max(0, len(xl) - 2))}
        char = len(qa & xa) / max(1, len(qa | xa))
        scores.append((lex + 2 * char, name, idx, x))
    selected: list[Evidence] = []
    counts: Counter[str] = Counter()
    for s, n, i, x in sorted(scores, reverse=True):
        if counts[n] >= diversity:
            continue
        selected.append(
            Evidence(
                citation=f"{n}:{i}", document=n, chunk=i, excerpt=x, score=round(s, 4)
            )
        )
        counts[n] += 1
        if len(selected) == k:
            break
    # Keep the chunks that are about the question; a distant second is noise
    if selected:
        cutoff = _MIN_RELATIVE_SCORE * selected[0].score
        selected = [e for e in selected if e.score >= cutoff]
    return selected


def passage_weights() -> dict[str, float]:
    """IDF weight per topic term over the whole local corpus."""
    return _idf(_chunks())


# ── bench/rag/local.py ────────────────────────────────────────
def ingest(name: str, text: str) -> str:
    CORPUS.mkdir(parents=True, exist_ok=True)
    safe = _safe_filename(name)
    p = CORPUS / safe
    p.write_text(text, encoding="utf-8")
    return p.name


def list_corpus_documents() -> list[dict[str, Any]]:
    """Return metadata for all documents currently indexed in the local corpus."""
    docs: list[dict[str, Any]] = []
    if not CORPUS.exists():
        return docs
    for p in sorted(CORPUS.glob("*")):
        if p.is_file() and p.suffix.lower() in _ALLOWED_CORPUS_EXTS:
            text = p.read_text(encoding="utf-8", errors="replace")
            stat = p.stat()
            docs.append(
                {
                    "name": p.name,
                    "ext": p.suffix.lower(),
                    "size_bytes": stat.st_size,
                    "chars": len(text),
                    "chunks": max(1, math.ceil(len(text) / 900)) if text else 0,
                    "preview": text[:240],
                    "modified_at": datetime.fromtimestamp(
                        stat.st_mtime, tz=timezone.utc
                    ).isoformat(),
                }
            )
    return docs


def delete_corpus_document(name: str) -> bool:
    """Safely delete a document from the local corpus."""
    safe = Path(name.replace("\\", "/")).name
    target = (CORPUS / safe).resolve()
    if target.parent != CORPUS.resolve() or not target.is_file():
        return False
    target.unlink()
    return True


# ── bench/ingest/parsers.py ───────────────────────────────────
def _digest(x: str) -> str:
    return hashlib.sha256(x.encode("utf-8")).hexdigest()


def _text_document(name: str, text: str) -> dict[str, Any]:
    sections: list[dict[str, str]] = []
    current = "Preamble"
    buf: list[str] = []
    for line in text.splitlines():
        if re.match(r"^#{1,6}\s+", line):
            if buf:
                sections.append({"heading": current, "text": "\n".join(buf).strip()})
            current = re.sub(r"^#+\s*", "", line).strip()
            buf = []
        else:
            buf.append(line)
    if buf:
        sections.append({"heading": current, "text": "\n".join(buf).strip()})
    doi_match = next(
        iter(re.findall(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", text, re.I)), None
    )
    return {
        "kind": "document",
        "name": Path(name).name,
        "sha256": _digest(text),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sections": sections,
        "metadata": {"doi": doi_match},
    }


def _fasta(name: str, text: str) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    h: str | None = None
    seq: list[str] = []
    for line in text.splitlines() + [">END"]:
        if line.startswith(">"):
            if h:
                joined = "".join(seq)
                records.append(
                    {
                        "id": h.split()[0],
                        "description": h,
                        "sequence": joined,
                        "length": len(joined),
                    }
                )
            h = line[1:].strip()
            seq = []
        else:
            seq.append(re.sub(r"\s+", "", line).upper())
    return {
        "kind": "fasta",
        "name": Path(name).name,
        "sha256": _digest(text),
        "records": records,
        "metadata": {},
    }


def _fhir(name: str, text: str) -> dict[str, Any]:
    x = json.loads(text)
    entries = (
        x.get("entry", []) if x.get("resourceType") == "Bundle" else [{"resource": x}]
    )
    resources = [e.get("resource", {}) for e in entries]
    return {
        "kind": "fhir",
        "name": Path(name).name,
        "sha256": _digest(text),
        "resources": [
            {"resourceType": r.get("resourceType"), "id": r.get("id")}
            for r in resources
        ],
        "metadata": {
            "resource_counts": {
                k: sum(r.get("resourceType") == k for r in resources)
                for k in sorted({r.get("resourceType") for r in resources if r.get("resourceType")})
            }
        },
    }


def _pdb(name: str, text: str) -> dict[str, Any]:
    chains = sorted(
        {
            line[21].strip() or "_"
            for line in text.splitlines()
            if line.startswith(("ATOM  ", "HETATM")) and len(line) > 21
        }
    )
    ligands = sorted(
        {
            line[17:20].strip()
            for line in text.splitlines()
            if line.startswith("HETATM") and len(line) >= 20
        }
    )
    return {
        "kind": "structure",
        "name": Path(name).name,
        "sha256": _digest(text),
        "metadata": {
            "chains": chains,
            "ligands": ligands,
            "atoms": sum(
                line.startswith(("ATOM  ", "HETATM")) for line in text.splitlines()
            ),
        },
    }


def parse(name: str, text: str) -> dict[str, Any]:
    ext = Path(name).suffix.lower()
    if ext in {".fa", ".fasta", ".faa"}:
        return _fasta(name, text)
    if ext in {".json", ".fhir"}:
        return _fhir(name, text)
    if ext in {".pdb", ".ent"}:
        return _pdb(name, text)
    return _text_document(name, text)
