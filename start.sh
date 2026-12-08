#!/usr/bin/env bash
# Start the local RAG stack and the UI.  Usage: ./start.sh   (Ctrl+C stops the UI; containers keep running)
set -euo pipefail
cd "$(dirname "$0")"

echo "1/4 Checking Ollama..."
if ! curl -sf -m 3 http://127.0.0.1:11434/api/version >/dev/null; then
  echo "    Ollama is not running. Starting the Ollama app..."
  open -a Ollama
  for _ in {1..20}; do curl -sf -m 2 http://127.0.0.1:11434/api/version >/dev/null && break; sleep 1; done
fi
for m in qwen2.5:7b-instruct bge-m3; do
  ollama list | grep -q "^$m" || { echo "    Pulling $m..."; ollama pull "$m"; }
done

echo "    Preparing .env and config/s3.json..."
python3 scripts/init_env.py

echo "2/4 Starting containers (S3, Qdrant, Postgres)..."
docker compose up -d
for _ in {1..30}; do
  curl -sf -m 2 http://127.0.0.1:6333/healthz >/dev/null && break; sleep 1
done

echo "3/4 Checking Python environment..."
[ -x .venv/bin/python ] || { echo "    .venv missing. See RUNBOOK.md step 3."; exit 1; }

echo "4/4 Starting UI at http://localhost:8501"
exec .venv/bin/streamlit run ui/app.py --server.address 127.0.0.1 --server.headless true
