"""RAG pipeline: load PDF/DOCX/TXT/MD -> sections (page/heading kept) -> chunks -> ChromaDB -> retrieve."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from . import config

SUPPORTED = {".pdf", ".docx", ".txt", ".md", ".markdown"}


@dataclass
class Section:
    text: str
    page: Optional[int] = None
    heading: Optional[str] = None


# ---------------------------------------------------------------- citations
_NUM = re.compile(r"^(\d+(?:\.\d+)*)[.)]?\s+\S")


def section_label(heading: str) -> str:
    heading = heading.strip()
    m = _NUM.match(heading)
    return m.group(1) if m else heading


def citation_for(source: str, page: Optional[int], heading: Optional[str]) -> str:
    if page:
        return f"[Source: {source}, Page {page}]"
    if heading:
        return f"[Source: {source}, Section {section_label(heading)}]"
    return f"[Source: {source}]"


# ---------------------------------------------------------------- loaders
_MD_HEAD = re.compile(r"^\s{0,3}#{1,6}\s+(.*\S)\s*$")
_TXT_HEAD = re.compile(r"^(\d+(?:\.\d+)*)[.)]?\s+[A-Z][^\n]{0,90}[^.\s]$")


def sections_from_text(text: str, markdown: bool) -> List[Section]:
    sections: List[Section] = []
    heading, buf = None, []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            sections.append(Section(text=body, heading=heading))

    for line in text.splitlines():
        new_heading = None
        m = _MD_HEAD.match(line)
        if m:
            new_heading = m.group(1)
        elif not markdown and _TXT_HEAD.match(line.strip()):
            new_heading = line.strip()
        if new_heading:
            flush()
            heading, buf = new_heading, [new_heading]
        else:
            buf.append(line)
    flush()
    return sections


def load_pdf(path: Path) -> List[Section]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    out = []
    for i, page in enumerate(reader.pages, start=1):
        txt = (page.extract_text() or "").strip()
        if txt:
            out.append(Section(text=txt, page=i))
    return out


def load_docx(path: Path) -> List[Section]:
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(str(path))
    sections: List[Section] = []
    heading, buf = None, []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            sections.append(Section(text=body, heading=heading))

    for child in doc.element.body.iterchildren():
        if child.tag.endswith("}p"):
            p = Paragraph(child, doc)
            txt = p.text.strip()
            if not txt:
                continue
            style = (p.style.name or "").lower() if p.style is not None else ""
            if style.startswith("heading") or style == "title":
                flush()
                heading, buf = txt, [txt]
            else:
                buf.append(txt)
        elif child.tag.endswith("}tbl"):
            table = Table(child, doc)
            for row in table.rows:
                buf.append(" | ".join(c.text.strip() for c in row.cells))
    flush()
    return sections


def load_file(path: Path) -> List[Section]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return load_pdf(path)
    if ext == ".docx":
        return load_docx(path)
    if ext in (".md", ".markdown"):
        return sections_from_text(path.read_text(encoding="utf-8", errors="ignore"), markdown=True)
    if ext == ".txt":
        return sections_from_text(path.read_text(encoding="utf-8", errors="ignore"), markdown=False)
    raise ValueError(f"Unsupported file type: {ext}")


def extract_text(path: Path) -> str:
    return "\n\n".join(s.text for s in load_file(path))


# ---------------------------------------------------------------- chunking
def split_text(text: str, size: int, overlap: int) -> List[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        while len(p) > size:
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(p[:size])
            p = p[size - overlap:]
        if len(cur) + len(p) + 2 <= size:
            cur = (cur + "\n\n" + p).strip()
        else:
            if cur:
                chunks.append(cur)
            cur = p
    if cur:
        chunks.append(cur)
    return chunks


def chunk_sections(source: str, sections: List[Section]) -> List[dict]:
    out = []
    for si, sec in enumerate(sections):
        for ci, piece in enumerate(split_text(sec.text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)):
            embed_text = piece
            if sec.heading and not piece.startswith(sec.heading):
                embed_text = f"{sec.heading}\n{piece}"
            cid = hashlib.sha1(f"{source}|{si}|{ci}".encode()).hexdigest()[:16]
            out.append(
                {
                    "id": cid,
                    "text": piece,
                    "embed_text": embed_text,
                    "source": source,
                    "page": sec.page,
                    "section": section_label(sec.heading) if sec.heading else None,
                    "citation": citation_for(source, sec.page, sec.heading),
                }
            )
    return out


# ---------------------------------------------------------------- vector store
def _embedding_function():
    from chromadb.utils import embedding_functions as ef

    provider = config.EMBEDDING_PROVIDER
    if provider == "ollama":
        return ef.OllamaEmbeddingFunction(
            url=f"{config.OLLAMA_BASE_URL.rstrip('/')}/api/embeddings", model_name=config.EMBEDDING_MODEL
        )
    if provider == "sentence-transformers":
        return ef.SentenceTransformerEmbeddingFunction(model_name=config.EMBEDDING_MODEL)
    return ef.DefaultEmbeddingFunction()


def _client():
    import chromadb

    return chromadb.PersistentClient(path=str(config.CHROMA_DIR))


def _collection():
    return _client().get_or_create_collection(
        "project_docs", embedding_function=_embedding_function(), metadata={"hnsw:space": "cosine"}
    )


def ingest_file(path: Path) -> int:
    path = Path(path)
    chunks = chunk_sections(path.name, load_file(path))
    col = _collection()
    col.delete(where={"source": path.name})  # drop stale chunks of a re-uploaded file
    for i in range(0, len(chunks), 64):
        batch = chunks[i:i + 64]
        col.upsert(
            ids=[c["id"] for c in batch],
            documents=[c["embed_text"] for c in batch],
            metadatas=[
                {
                    "source": c["source"],
                    "page": c["page"] if c["page"] else -1,
                    "section": c["section"] or "",
                    "citation": c["citation"],
                    "text": c["text"],
                }
                for c in batch
            ],
        )
    return len(chunks)


def ingest_directory(directory: Path = None, reset: bool = False) -> dict:
    directory = Path(directory or config.DOCS_DIR)
    if reset:
        try:
            _client().delete_collection("project_docs")
        except Exception:
            pass
    files, skipped = {}, []
    for p in sorted(directory.iterdir()):
        if p.suffix.lower() not in SUPPORTED:
            if p.is_file():
                skipped.append(p.name)
            continue
        try:
            files[p.name] = ingest_file(p)
        except Exception as e:  # keep going; report per-file problems
            skipped.append(f"{p.name} ({e})")
    return {"files": files, "skipped": skipped, "total_chunks": _collection().count()}


def retrieve(query: str, k: int = None) -> List[dict]:
    k = k or config.TOP_K
    col = _collection()
    n = col.count()
    if n == 0:
        return []
    res = col.query(query_texts=[query], n_results=min(k, n), include=["metadatas", "distances"])
    out = []
    for cid, meta, dist in zip(res["ids"][0], res["metadatas"][0], res["distances"][0]):
        score = 1.0 - float(dist)
        if score < config.RAG_MIN_SCORE:
            continue
        out.append(
            {
                "id": cid,
                "text": meta["text"],
                "citation": meta["citation"],
                "source": meta["source"],
                "page": meta["page"] if meta["page"] != -1 else None,
                "section": meta["section"] or None,
                "score": round(score, 3),
            }
        )
    return out


def list_documents() -> dict:
    data = _collection().get(include=["metadatas"])
    counts = {}
    for m in data["metadatas"]:
        counts[m["source"]] = counts.get(m["source"], 0) + 1
    return {"documents": counts, "total_chunks": sum(counts.values())}
