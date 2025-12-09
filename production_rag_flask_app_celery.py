"""Variant of the integrated production RAG Flask app with Celery-aware async ingestion endpoint.
- POST /ingest supports ?async=true which enqueues a Celery task and returns task_id.
- Uses tasks.ingest_pdf_task or tasks.ingest_text_task when worker is configured.

Note: to run async ingestion, start Redis + Celery worker (see docker-compose.yml) and ensure
CELERY_BROKER env var is set (e.g., redis://redis:6379/0).
"""

import os
import io
import json
import logging
import base64
from flask import Flask, request, jsonify
from flask_cors import CORS

from production_rag_flask_app_integrated import RAGPipeline, pipeline as sync_pipeline

logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Try to import tasks and celery; if not available, async endpoints will return error
try:
    from tasks import ingest_pdf_task, ingest_text_task
    ASYNC_AVAILABLE = True
except Exception:
    ASYNC_AVAILABLE = False

pipeline = sync_pipeline

@app.route('/ingest', methods=['POST'])
def ingest():
    source = request.form.get('source', 'api')
    async_flag = request.args.get('async', 'false').lower() in ('1', 'true', 'yes')

    if 'file' in request.files:
        f = request.files['file']
        data = f.read()
        if async_flag:
            if not ASYNC_AVAILABLE:
                return jsonify({'error': 'async ingestion not configured'}), 500
            b64 = base64.b64encode(data).decode('ascii')
            task = ingest_pdf_task.delay(b64, source)
            return jsonify({'status': 'queued', 'task_id': task.id}), 202
        else:
            count = pipeline.ingest_pdf_bytes(data, source=source)
            return jsonify({'ingested_chunks': count})

    text = request.form.get('text') or (request.get_json(silent=True) or {}).get('text')
    if text:
        if async_flag:
            if not ASYNC_AVAILABLE:
                return jsonify({'error': 'async ingestion not configured'}), 500
            task = ingest_text_task.delay(text, source)
            return jsonify({'status': 'queued', 'task_id': task.id}), 202
        else:
            count = pipeline.ingest_text(text, source=source)
            return jsonify({'ingested_chunks': count})

    return jsonify({'error': 'no file or text provided'}), 400

# forward other endpoints to the original app by importing or re-implementing as needed
from production_rag_flask_app_integrated import app as sync_app

# register other endpoints from sync_app
for rule in list(sync_app.url_map.iter_rules()):
    if rule.rule in ['/ingest']:  # skip ingest since we replaced it
        continue
    # copy view function
    view_func = sync_app.view_functions[rule.endpoint]
    app.add_url_rule(rule.rule, endpoint=rule.endpoint, view_func=view_func, methods=list(rule.methods - {'HEAD','OPTIONS'}))

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.getenv('PORT', 8000)), debug=os.getenv('FLASK_DEBUG', '0') == '1')
