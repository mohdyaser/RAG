-- =============================================================
-- Agentic RAG — Database Init
-- Runs on first container startup via docker-entrypoint-initdb.d
-- Only enables extensions; tables are managed by Django models.
-- =============================================================

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
