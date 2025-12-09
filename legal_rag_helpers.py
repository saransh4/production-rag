"""Helper utilities extracted and refactored from Legal_rag.ipynb
This module contains lightweight, well-documented helpers intended to be imported
by the production RAG Flask app (keeps notebook logic separate and testable).

Contents:
- DocumentChunk dataclass
- load_text_from_pdf_bytes(path/bytes) and load_text_from_file
- chunk_text_chars (character-based chunking with overlap)
- safe JSONL metadata save/load helpers
- simple create_faiss_index helper
- optional Ollama generator wrapper (uses local Ollama API if available)

Note: This module intentionally keeps I/O and external-service calls minimal and
explicit so the production app can choose how and when to call them.
"""

from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Iterable
import json
import os
import io
import logging

from pypdf import PdfReader

logger = logging.getLogger(__name__)


@dataclass
class DocumentChunk:
    """Metadata container for a chunk of text.

    Fields:
      - id: unique integer id (optional until persisted)
      - source: original source identifier (filename, url, etc.)
      - chunk_id: index of the chunk within the source
      - text: the actual chunk text
      - extra: optional dict for additional metadata
    """
    id: Optional[int]
    source: str
    chunk_id: int
    text: str
    extra: Optional[Dict] = None


# ---------- Loaders ----------

def load_text_from_pdf_bytes(b: bytes) -> str:
    """Extract text from PDF bytes using pypdf.

    Returns the concatenated text of all pages.
    """
    try:
        reader = PdfReader(io.BytesIO(b))
        pages = []
        for p in reader.pages:
            t = p.extract_text() or ""
            pages.append(t)
        return "\n\n".join(pages)
    except Exception as e:
        logger.exception("Failed to read PDF bytes: %s", e)
        return ""


def load_text_from_file(path: str, encoding: str = "utf-8") -> str:
    """Load text from a plain text file path.

    If the file looks like a PDF (endswith .pdf), raise ValueError; use
    `load_text_from_pdf_bytes` when you have PDF bytes (e.g., uploaded file).
    """
    if path.lower().endswith('.pdf'):
        raise ValueError("Path appears to be a PDF; pass bytes to load_text_from_pdf_bytes instead")
    with open(path, 'r', encoding=encoding) as f:
        return f.read()


# ---------- Chunking (character-based) ----------

def chunk_text_chars(text: str, chunk_size_chars: int = 2000, overlap_chars: int = 200) -> List[str]:
    """Split text into chunks by characters with a fixed overlap.

    This is suitable for legal documents or other long-form text where preserving
    sentence/paragraph boundaries exactly may be less critical than ensuring
    deterministic chunk sizes.
    """
    if chunk_size_chars <= 0:
        raise ValueError("chunk_size_chars must be > 0")
    if overlap_chars >= chunk_size_chars:
        raise ValueError("overlap_chars must be smaller than chunk_size_chars")

    chunks = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size_chars, length)
        chunk = text[start:end]
        chunks.append(chunk)
        if end == length:
            break
        start = end - overlap_chars
    return chunks


# ---------- Metadata persistence helpers (JSONL) ----------

def save_metadata_jsonl(chunks: Iterable[DocumentChunk], path: str) -> None:
    """Save an iterable of DocumentChunk to a JSONL file (each line is a JSON object).

    Overwrites the file atomically by writing to a temporary file and renaming.
    """
    tmp = path + ".tmp"
    with open(tmp, 'w', encoding='utf-8') as f:
        for c in chunks:
            obj = asdict(c)
            # ensure serializable
            json.dump(obj, f, ensure_ascii=False)
            f.write('\n')
    os.replace(tmp, path)


def load_metadata_jsonl(path: str) -> List[DocumentChunk]:
    """Load JSONL metadata saved by save_metadata_jsonl.

    Returns a list of DocumentChunk objects.
    """
    if not os.path.exists(path):
        return []
    out = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            out.append(DocumentChunk(**obj))
    return out


# ---------- FAISS helper ----------
def create_faiss_index(dim: int):
    """Create a simple FAISS IndexFlatIP index for cosine-similarity (normalized vectors expected).

    Return value: a new faiss index object.
    """
    try:
        import faiss
    except Exception as e:
        raise RuntimeError("faiss is required for create_faiss_index") from e
    return faiss.IndexFlatIP(dim)


# ---------- Optional Ollama (local LLM) helper ----------
def generate_with_ollama(prompt: str, model: str = "llama2", max_tokens: int = 512, host: str = "http://localhost:11434") -> str:
    """Generate text using a local Ollama server if available.

    This function uses the Ollama HTTP API convention (POST /api/generate) if that
    server is running locally. If the server is not reachable, it raises a ConnectionError.
    """
    import requests
    url = f"{host}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
    }
    try:
        resp = requests.post(url, json=payload, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        # Ollama responses vary; prefer `text` or join `choices` if available
        if isinstance(data, dict) and data.get('text'):
            return data['text']
        if isinstance(data, dict) and data.get('choices'):
            parts = []
            for c in data['choices']:
                if isinstance(c, dict) and 'text' in c:
                    parts.append(c['text'])
            return '\\n'.join(parts)
        return json.dumps(data)
    except requests.RequestException as e:
        logger.exception("Ollama generation failed: %s", e)
        raise
