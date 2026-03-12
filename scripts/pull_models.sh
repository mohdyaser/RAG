#!/bin/bash
# Pull required Ollama models on first startup
set -e

OLLAMA_HOST="${OLLAMA_HOST:-http://ollama:11434}"

echo "Waiting for Ollama to be ready..."
until curl -sf "$OLLAMA_HOST/" > /dev/null 2>&1; do
    sleep 2
done

echo "Pulling LLM model: qwen3.5:4b ..."
curl -sf "$OLLAMA_HOST/api/pull" -d '{"name": "qwen3.5:4b"}' | while read -r line; do
    status=$(echo "$line" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('status',''))" 2>/dev/null || true)
    [ -n "$status" ] && echo "  $status"
done

echo "Pulling embedding model: nomic-embed-text-v2-moe ..."
curl -sf "$OLLAMA_HOST/api/pull" -d '{"name": "nomic-embed-text-v2-moe"}' | while read -r line; do
    status=$(echo "$line" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('status',''))" 2>/dev/null || true)
    [ -n "$status" ] && echo "  $status"
done

echo "All models pulled successfully."
