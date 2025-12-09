#!/bin/bash

# === CONFIGURATION ===
# Replace with your GitHub repo (SSH or HTTPS)
GITHUB_REPO_URL="https://github.com/saransh4/production-rag"

# === SCRIPT START ===

echo "Initializing git repo..."
git init

echo "Setting default branch to main..."
git branch -M main

echo "Adding all files..."
git add .

echo "Creating initial commit..."
git commit -m "Initial RAG App: FAISS + Flask + Celery + Ollama + Docker Compose + CI"

echo "Adding remote origin..."
git remote add origin $GITHUB_REPO_URL

echo "Pushing to GitHub..."
git push -u origin main

echo "Done! Your production RAG system is now pushed to GitHub."
