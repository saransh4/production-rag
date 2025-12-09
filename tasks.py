"""Celery tasks for background ingestion.
This module expects `production_rag_flask_app_integrated` (or the celery-enabled app module)
to expose a global `pipeline` object that has `ingest_pdf_bytes` and `ingest_text` methods.

Tasks accept base64-encoded bytes for file uploads to avoid binary transport issues.
"""
import os
import base64
from celery_app import celery

# Import the pipeline from the integrated app. This will initialize models on import.
try:
    from production_rag_flask_app_integrated import pipeline
except Exception:
    # fallback if using the celery-enabled variant
    from production_rag_flask_app_celery import pipeline


@celery.task(bind=True)
def ingest_pdf_task(self, b64_file: str, source: str = 'async_upload') -> dict:
    """Decode base64 PDF bytes and ingest into the pipeline. Returns metadata about ingestion."""
    try:
        raw = base64.b64decode(b64_file)
        count = pipeline.ingest_pdf_bytes(raw, source=source)
        return {'status': 'ok', 'ingested_chunks': count}
    except Exception as e:
        return {'status': 'error', 'error': str(e)}


@celery.task(bind=True)
def ingest_text_task(self, text: str, source: str = 'async_text') -> dict:
    try:
        count = pipeline.ingest_text(text, source=source)
        return {'status': 'ok', 'ingested_chunks': count}
    except Exception as e:
        return {'status': 'error', 'error': str(e)}
