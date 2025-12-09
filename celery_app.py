"""Celery app configuration for RAG ingestion worker.
Usage: ensure REDIS is reachable at CELERY_BROKER and import tasks which uses `celery`.
"""
import os
from celery import Celery

broker = os.getenv('CELERY_BROKER', 'redis://redis:6379/0')
backend = os.getenv('CELERY_BACKEND', broker)

celery = Celery('rag_tasks', broker=broker, backend=backend)
celery.conf.update(
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='UTC',
    enable_utc=True,
)
