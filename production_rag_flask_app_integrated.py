"""Integrated production RAG Flask app that uses notebook-derived helpers (legal_rag_helpers.py).
- Uses character-based chunking and DocumentChunk metadata for ingestion
- Persists metadata as JSONL and FAISS index to disk
- Generator supports OpenAI, local HF, and Ollama backends with configurable priority
- Provides Flask endpoints: /ingest, /query, /reload-index, /health, /stats

Run with:
  export OPENAI_API_KEY=...
  gunicorn -w 4 -b 0.0.0.0:8000 production_rag_flask_app_integrated:app

This file depends on the helper module legal_rag_helpers.py.
"""
import os
import io
import json
import time
import logging
from typing import List, Dict, Any, Optional

from flask import Flask, request, jsonify
from flask_cors import CORS

import numpy as np
import faiss

# import notebook-derived helpers
from legal_rag_helpers import (
    DocumentChunk,
    load_text_from_pdf_bytes,
    chunk_text_chars,
    save_metadata_jsonl,
    load_metadata_jsonl,
    create_faiss_index,
    generate_with_ollama,
)

# Generation: optional OpenAI and HF local
import openai
from sentence_transformers import SentenceTransformer
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

# ---------- Config & logging ----------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
logging.basicConfig(level=LOG_LEVEL)
logger = logging.getLogger(__name__)

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
META_JSONL_PATH = os.getenv("META_JSONL_PATH", "./metadata.jsonl")
FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH", "./faiss.index")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE_CHARS", "2000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP_CHARS", "200"))
TOP_K = int(os.getenv("TOP_K", "10"))
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "5"))

# Generator config
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
HF_LOCAL_GENERATOR = os.getenv("HF_LOCAL_GENERATOR")
OLLAMA_HOST = os.getenv("OLLAMA_HOST")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama2")
# Comma-separated preferred backends, e.g. "ollama,openai,hf"
GENERATOR_BACKENDS = [b.strip() for b in os.getenv("GENERATOR_BACKENDS", "ollama,openai,hf").split(',') if b.strip()]

if OPENAI_API_KEY:
    openai.api_key = OPENAI_API_KEY

# ---------- DocumentStore using helpers ----------
class DocumentStore:
    def __init__(self, embedding_model_name: str = EMBEDDING_MODEL, meta_path: str = META_JSONL_PATH,
                 faiss_path: str = FAISS_INDEX_PATH):
        self.meta_path = meta_path
        self.faiss_path = faiss_path
        self.embedder = SentenceTransformer(embedding_model_name)
        self.dim = self.embedder.get_sentence_embedding_dimension()

        # load metadata and faiss index if available
        self.metadata: List[DocumentChunk] = load_metadata_jsonl(self.meta_path)
        if os.path.exists(self.faiss_path):
            try:
                self.index = faiss.read_index(self.faiss_path)
            except Exception:
                logger.exception("Failed to read FAISS index, creating new")
                self.index = create_faiss_index(self.dim)
        else:
            self.index = create_faiss_index(self.dim)

        # next id
        self.next_id = max([c.id or -1 for c in self.metadata], default=-1) + 1

    def persist(self):
        # write faiss and metadata
        faiss.write_index(self.index, self.faiss_path)
        save_metadata_jsonl(self.metadata, self.meta_path)
        logger.info("Persisted index and metadata (count=%d)", len(self.metadata))

    def add_chunks(self, chunks: List[DocumentChunk]):
        texts = [c.text for c in chunks]
        embs = self.embedder.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        faiss.normalize_L2(embs)
        self.index.add(embs.astype('float32'))

        for c in chunks:
            if c.id is None:
                c.id = self.next_id
                self.next_id += 1
            self.metadata.append(c)

        self.persist()

    def query(self, query: str, top_k: int = TOP_K):
        q_emb = self.embedder.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(q_emb)
        D, I = self.index.search(q_emb.astype('float32'), top_k)
        results = []
        for score, idx in zip(D[0], I[0]):
            if idx < 0:
                continue
            meta = self.metadata[idx]
            results.append({"id": meta.id, "score": float(score), "text": meta.text, "meta": meta})
        return results

# ---------- Retriever & (optional) reranker ----------
from sentence_transformers import CrossEncoder

class Retriever:
    def __init__(self, store: DocumentStore, reranker_model: Optional[str] = None):
        self.store = store
        self.reranker = CrossEncoder(reranker_model) if reranker_model else None

    def retrieve(self, query: str, top_k: int = TOP_K, rerank_k: int = RERANK_TOP_K):
        candidates = self.store.query(query, top_k=top_k)
        if self.reranker and candidates:
            pairs = [(query, c['text']) for c in candidates]
            scores = self.reranker.predict(pairs)
            for c, s in zip(candidates, scores):
                c['rerank_score'] = float(s)
            candidates = sorted(candidates, key=lambda x: x.get('rerank_score', 0), reverse=True)[:rerank_k]
        else:
            candidates = candidates[:rerank_k]
        return candidates

# ---------- Augmentor ----------
class Augmentor:
    def __init__(self, template: Optional[str] = None):
        self.template = template or (
            "You are a helpful assistant. Use only the context below to answer the question.\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"
        )

    def build_context(self, retrieved: List[Dict[str, Any]]) -> str:
        parts = []
        for i, it in enumerate(retrieved):
            parts.append(f"[Source {i} | id={it['id']} | score={it['score']:.3f}]\n{it['text']}")
        return "\n\n".join(parts)

    def build_prompt(self, question: str, retrieved: List[Dict[str, Any]]) -> str:
        ctx = self.build_context(retrieved)
        # naive trim
        if len(ctx) > 20000:
            ctx = ctx[:20000]
        return self.template.format(context=ctx, question=question)

# ---------- Generator with Ollama backend support ----------
class Generator:
    def __init__(self, backends: List[str] = GENERATOR_BACKENDS):
        self.backends = backends
        self.hf_pipeline = None
        if HF_LOCAL_GENERATOR:
            try:
                tok = AutoTokenizer.from_pretrained(HF_LOCAL_GENERATOR)
                model = AutoModelForCausalLM.from_pretrained(HF_LOCAL_GENERATOR)
                self.hf_pipeline = pipeline("text-generation", model=model, tokenizer=tok, device=-1)
            except Exception:
                logger.exception("Failed to load local HF model")
                self.hf_pipeline = None

    def generate_via_openai(self, prompt: str, max_tokens: int = 512, temperature: float = 0.0) -> str:
        if not OPENAI_API_KEY:
            raise RuntimeError("OpenAI API key not configured")
        resp = openai.ChatCompletion.create(
            model=os.getenv('OPENAI_MODEL', 'gpt-4o-mini'),
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return resp['choices'][0]['message']['content'].strip()

    def generate_via_hf(self, prompt: str, max_tokens: int = 512) -> str:
        if not self.hf_pipeline:
            raise RuntimeError("HF local model not configured")
        out = self.hf_pipeline(prompt, max_length=max_tokens, do_sample=False)
        return out[0]['generated_text']

    def generate_via_ollama(self, prompt: str, max_tokens: int = 512) -> str:
        if not OLLAMA_HOST:
            raise RuntimeError("OLLAMA_HOST not configured")
        return generate_with_ollama(prompt, model=OLLAMA_MODEL, max_tokens=max_tokens, host=OLLAMA_HOST)

    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.0) -> str:
        last_exc = None
        for b in self.backends:
            try:
                if b == 'ollama':
                    return self.generate_via_ollama(prompt, max_tokens=max_tokens)
                if b == 'openai':
                    return self.generate_via_openai(prompt, max_tokens=max_tokens, temperature=temperature)
                if b == 'hf':
                    return self.generate_via_hf(prompt, max_tokens=max_tokens)
            except Exception as e:
                logger.warning("Backend %s failed: %s", b, e)
                last_exc = e
                continue
        if last_exc:
            raise last_exc
        raise RuntimeError("No generator backends available")

# ---------- RAG Pipeline ----------
class RAGPipeline:
    def __init__(self):
        self.store = DocumentStore()
        self.retriever = Retriever(self.store, reranker_model=os.getenv('RERANKER_MODEL'))
        self.augmentor = Augmentor()
        self.generator = Generator()

    def ingest_text(self, text: str, source: str = 'inline') -> int:
        text = text or ''
        chunks = chunk_text_chars(text, chunk_size_chars=CHUNK_SIZE, overlap_chars=CHUNK_OVERLAP)
        doc_chunks = [DocumentChunk(id=None, source=source, chunk_id=i, text=chunk) for i, chunk in enumerate(chunks)]
        self.store.add_chunks(doc_chunks)
        return len(doc_chunks)

    def ingest_pdf_bytes(self, b: bytes, source: str = 'pdf') -> int:
        text = load_text_from_pdf_bytes(b)
        return self.ingest_text(text, source=source)

    def query(self, question: str, top_k: int = TOP_K, rerank_k: int = RERANK_TOP_K, max_tokens: int = 512) -> Dict[str, Any]:
        retrieved = self.retriever.retrieve(question, top_k=top_k, rerank_k=rerank_k)
        prompt = self.augmentor.build_prompt(question, retrieved)
        answer = self.generator.generate(prompt, max_tokens=max_tokens)
        return {"query": question, "answer": answer, "prompt": prompt, "retrieved": retrieved}

# ---------- Flask API ----------
app = Flask(__name__)
CORS(app)

pipeline = RAGPipeline()

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "index_size": len(pipeline.store.metadata)})

@app.route('/ingest', methods=['POST'])
def ingest():
    source = request.form.get('source', 'api')
    if 'file' in request.files:
        f = request.files['file']
        data = f.read()
        count = pipeline.ingest_pdf_bytes(data, source=source)
        return jsonify({"ingested_chunks": count})
    data = request.form.get('text') or (request.get_json(silent=True) or {}).get('text')
    if data:
        count = pipeline.ingest_text(data, source=source)
        return jsonify({"ingested_chunks": count})
    return jsonify({"error": "no file or text provided"}), 400

@app.route('/query', methods=['POST'])
def query():
    payload = request.get_json(force=True)
    q = payload.get('query')
    if not q:
        return jsonify({"error": "query required"}), 400
    res = pipeline.query(q, top_k=int(payload.get('top_k', TOP_K)), rerank_k=int(payload.get('rerank_k', RERANK_TOP_K)), max_tokens=int(payload.get('max_tokens', 512)))
    return jsonify(res)

@app.route('/reload-index', methods=['POST'])
def reload_index():
    try:
        pipeline.store = DocumentStore()
        pipeline.retriever = Retriever(pipeline.store, reranker_model=os.getenv('RERANKER_MODEL'))
        return jsonify({"status": "reloaded", "index_size": len(pipeline.store.metadata)})
    except Exception as e:
        logger.exception("reload failed: %s", e)
        return jsonify({"error": "reload failed"}), 500

@app.route('/stats', methods=['GET'])
def stats():
    return jsonify({"index_size": len(pipeline.store.metadata), "documents": len(pipeline.store.metadata)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.getenv('PORT', 8000)), debug=os.getenv('FLASK_DEBUG', '0') == '1')
