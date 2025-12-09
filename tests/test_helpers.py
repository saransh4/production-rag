"""Unit tests for legal_rag_helpers.py
Run with: pytest -q
"""
import os
import tempfile
from legal_rag_helpers import chunk_text_chars, DocumentChunk, save_metadata_jsonl, load_metadata_jsonl


def test_chunking_basic():
    text = "".join([str(i) for i in range(1000)])
    chunks = chunk_text_chars(text, chunk_size_chars=100, overlap_chars=10)
    assert len(chunks) > 0
    # ensure overlap behavior: consecutive chunks should share overlap_chars chars
    if len(chunks) >= 2:
        assert chunks[0][-10:] == chunks[1][:10]


def test_metadata_jsonl_roundtrip(tmp_path):
    p = tmp_path / "meta.jsonl"
    chunks = [DocumentChunk(id=None, source='s', chunk_id=0, text='hello', extra={'a':1}), DocumentChunk(id=None, source='s', chunk_id=1, text='world', extra=None)]
    save_metadata_jsonl(chunks, str(p))
    loaded = load_metadata_jsonl(str(p))
    assert len(loaded) == 2
    assert loaded[0].text == 'hello'
    assert loaded[1].text == 'world'
