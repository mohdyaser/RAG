#!/bin/bash
# Helper script to run the indexer natively (outside of Docker)
# Defaults to localhost for services instead of Docker container names

export POSTGRES_HOST="${POSTGRES_HOST:-localhost}"
export POSTGRES_PORT="${POSTGRES_PORT:-5432}"
export POSTGRES_USER="${POSTGRES_USER:-raguser}"
export POSTGRES_PASSWORD="${POSTGRES_PASSWORD:-changeme}"
export POSTGRES_DB="${POSTGRES_DB:-ragdb}"

export OLLAMA_HOST="${OLLAMA_HOST:-http://localhost:11434}"

# Run the indexer with passed arguments
python main.py "$@"
