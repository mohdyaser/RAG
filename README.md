# Agentic RAG Pipeline

This project implements an Agentic RAG (Retrieval-Augmented Generation) pipeline consisting of a Django backend, a Streamlit frontend, a document indexer, an evaluation script, and local LLM/embedding inference via Ollama.

## Architecture Overview


```mermaid
graph TB
    subgraph Docker Compose
        subgraph Frontend
            Streamlit["Streamlit<br/>(Chat UI)"]
        end
        subgraph Backend
            Django["Django + DRF<br/>REST API + Swagger"]
            LangGraph["LangGraph<br/>Agentic Orchestration"]
        end
        subgraph Storage
            PG["PostgreSQL<br/>+ PGVector"]
        end
        subgraph Models
            Ollama["Ollama<br/>LLM + Embeddings"]
        end
    end

    Streamlit -->|HTTP /api/*| Django
    Django --> LangGraph
    LangGraph --> PG
    LangGraph --> Ollama
    Django --> PG
```

- **Backend (`backend/`)**: Django REST Framework API routing via LangGraph for document retrieval, generation, clarification, and answer evaluation.
- **Frontend (`frontend/`)**: Interactive Streamlit chat interface.
- **Database (`db/`)**: PostgreSQL with the `pgvector` extension for storing document embeddings and chat memory.
- **Local Inference (`ollama`)**: Ollama running locally providing `qwen3.5:4b` for text generation and `nomic-embed-text-v2-moe` for text embeddings.
- **Tools**: Separate containers for processing/indexing PDFs (`indexer/`) and for verifying metrics via `ragas` (`evaluator/`).

## Agent Workflow

![Agent Workflow](./agent_workflow.png)

The agent workflow is governed by a LangGraph state machine. It begins by deciding whether a direct conversational response is appropriate or if document retrieval is needed. If retrieval is triggered, the agent queries the vector store, grades the retrieved documents for relevance, and generates an answer. If the documents are not relevant, it can returns the same query (the plan was to rewrite it) hoping to retrieve better context. If the generated answer is determined to be a hallucination or irrelevant to the original question, the agent re-evaluates and regenerates. Depending on the routing, it may also ask the user for clarification. Once a satisfactory, grounded answer is produced, it yields the final response.

## Prerequisites
- Docker and Docker Compose (`docker compose`)
- NVIDIA Container Toolkit (if running Ollama with GPU acceleration, as natively configured in `docker-compose.yml`)

## Setup Instructions

1. **Clone the repository** and navigate to the root directory.
2. **Configure Environment Variables**:
   Copy the example environment file and adjust if necessary.
   ```bash
   cp .env.example .env
   ```
3. **Add Documents**:
   Place any PDF documents you wish to index into the `pdf/` directory.

## Running the Application


### Docker Compose
To start just the main components (Postgres, Ollama, Backend, Frontend) directly:
```bash
docker compose up -d
```

### Indexing Documents
To process the PDFs in the `pdf/` directory, chunk them, embed them, and store them in the PostgreSQL database, run the `indexer` profile:
```bash
docker compose --profile tools run --rm indexer
```

### Pull Required Models
Ollama requires you to download the specific models before use. You can do this by running the provided script (setting the host to localhost):
```bash
OLLAMA_HOST=http://localhost:11434 ./scripts/pull_models.sh
```

Once running, the services will be available at:
- **Frontend (Streamlit Chat)**: [http://localhost:8501](http://localhost:8501)
- **Backend API**: [http://localhost:8000](http://localhost:8000)
- **Ollama API**: [http://localhost:11434](http://localhost:11434)



## Evaluating the RAG Pipeline
An evaluator script using `ragas` is provided to check the exact `faithfulness`, `context_precision`, and `context_recall` of the RAG system based on tests against predefined ground-truth QA pairs.

```bash
docker compose --profile tools run --rm evaluator python main.py
```

## Notes
- **Missing:** Due to the short time some parts of the assignment were kept out like langfuse.
- **Timeouts:** Due to the nature of local GPU inference via Ollama, backend requests (Gunicorn and requests wrappers) are configured with generous timeouts (120s - 300s) to prevent ungraceful 500 disconnects while models generate text.
- **Clean up:** To entirely wipe data volumes and start fresh, use `docker compose down -v`.
