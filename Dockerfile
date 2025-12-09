# Dockerfile for production RAG Flask app
FROM python:3.11-slim

WORKDIR /app

# system deps for faiss and ttf, and build essentials
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# copy files
COPY . /app

# install runtime deps
RUN pip install --no-cache-dir -r requirements.txt

EXPOSE 8000

# Use gunicorn in production
CMD ["gunicorn", "-w", "4", "-b", "0.0.0.0:8000", "production_rag_flask_app_integrated:app"]
