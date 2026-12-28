# CampusMate: University Helpdesk RAG Assistant
Name: Shahwaiz Hussain
ID: F25CSC066
CampusMate answers student questions from university documents using Retrieval Augmented Generation (RAG). It runs locally with Ollama.

## Features
- Chat page with sample questions, streaming answers, source tags, copy, retry and new chat
- Reads `.txt` and `.pdf` files (scanned PDFs are not supported)
- Paragraph-based chunking
- Hybrid search (embeddings + BM25) combined with reciprocal rank fusion
- Cross-encoder reranking, with a score cut-off for unrelated questions
- Shows only the files cited in the answer
- Answer cache: Redis in Docker, in memory otherwise
- Docker setup with an Nginx load balancer
- Optional Prometheus and Grafana monitoring
- Retrieval evaluation and load test scripts

## How it works
Question > cache > hybrid search > reranker > LLM (llama3.2) > streamed answer

## Requirements
- Python 3.11 or 3.12
- Ollama, then `ollama pull llama3.2`
- Docker Desktop with WSL (only for the Docker method)

## Run without Docker (Windows)
    python -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt
    uvicorn app.main:app

## Run with Docker
    docker compose up -d --build
    docker compose down

Open http://127.0.0.1:5500. Use one method at a time, as both use port 8000.

## Monitoring (optional, needs more RAM)
    docker compose --profile monitoring up -d

Prometheus: http://127.0.0.1:9090. Grafana: http://127.0.0.1:3000 (admin / admin), add data source http://prometheus:9090.

## API
- `POST /ask`: full answer as JSON
- `POST /stream`: answer streamed as JSON lines
- Body: `{"question": "When are fees due?"}`
- Interactive API docs: `/docs`

## Adding documents
Put files in `data/` and restart (with Docker: `docker compose up -d --build`). The included text files are **sample data**, not real university rules.

## Testing
Run with `.venv` active. The load tests need the server running.

    python evaluate.py
    python staged.py real
    python loadtest.py

In `questions.csv`, leave `source` empty for questions that should be refused.

## Settings (environment variables)
| Name | Default | Use |
|---|---|---|
| MOCK_LLM | 0 | 1 skips the real model, for testing |
| LLM_MODEL | llama3.2 | Ollama model (without Docker) |
| MIN_SCORE | -5 | Reranker cut-off (without Docker) |

## Project files
    app/            API, search logic and chat page
    data/           documents
    evaluate.py     retrieval accuracy
    staged.py       staged load test
    loadtest.py     simple load test

## Limitations
- Each question is answered on its own (no follow-ups)
- English only
- The search index is held in memory and rebuilt at startup
- Tested as a small prototype, not at 3,000 QPS

## Scaling design (not implemented)
Target: 10,000 users and 3,000 QPS. This would need many stateless API servers, shared Redis, a replicated vector database (Qdrant or Milvus), a search server, Kubernetes autoscaling and GPU model serving (vLLM). Assuming 40% cache hits and 3,000 output tokens per second per GPU, the LLM alone needs about 180 GPUs. These are estimates, not measurements.

## Author
Shahwaiz Hussain
