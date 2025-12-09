# Production RAG Flask App (GitHub-ready project)

This repository contains a production-structured Retrieval-Augmented-Generation (RAG) system with:

- FAISS vector store with SentenceTransformers embeddings
- Character-based chunking optimized for legal documents
- Flask API with ingestion, query, health endpoints
- Generator backends: Ollama (local), OpenAI, HF local
- Async ingestion via Celery + Redis
- Docker + Docker Compose for local development
- GitHub Actions CI (pytest)

## Quickstart (local)

1. Copy environment variables into a `.env` file (example):

```
OPENAI_API_KEY=sk-...
GENERATOR_BACKENDS=ollama,openai,hf
OLLAMA_HOST=http://localhost:11434
CELERY_BROKER=redis://redis:6379/0
```

2. Build and run with Docker Compose:

```bash
docker-compose up --build
```

3. Ingest a PDF (async):

```bash
curl -X POST -F "file=@sample.pdf" "http://localhost:8000/ingest?async=true"
```

4. Query:

```bash
curl -X POST -H "Content-Type: application/json" -d '{"query":"what is the delivery timeline?"}' http://localhost:8000/query
```

## CI
GitHub Actions workflow at `.github/workflows/ci.yml` runs `pytest`.

## Notes
- Ollama integration assumes a running Ollama server (see https://ollama.com for instructions).
- The Docker Compose file includes an `ollama` service using `ollama/ollama:latest` — verify image name and licensing.
- For production deployment, replace Redis with a managed service, secure secrets with a secrets manager, and run behind a proper WAF/load balancer.
