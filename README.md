
# LexRAG

A Retrieval-Augmented Generation (RAG) application for searching and answering questions about Reserve Bank of India (RBI) regulatory circulars.

## Overview

LexRAG combines document processing, semantic search, keyword retrieval, reranking and Large Language Models to provide answers grounded in RBI regulatory documents.

## Features

- Document ingestion and PDF parsing
- Text chunking and metadata extraction
- Semantic retrieval using Sentence Transformers
- Vector database powered by Qdrant
- BM25 keyword-based retrieval
- Hybrid retrieval and reranking
- Groq-powered answer generation
- Source citations with document and page references
- Streamlit user interface
- Docker-based deployment

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.11 |
| Frontend | Streamlit |
| LLM provider | Groq |
| LLM integration | OpenAI-compatible API |
| Embeddings | BAAI/bge-base-en-v1.5 |
| Vector database | Qdrant |
| Keyword retrieval | BM25 |
| Reranking | Sentence Transformers |
| Deployment | Docker and Docker Compose |

## Architecture

1. RBI regulatory PDFs are ingested.
2. Documents are parsed and divided into chunks.
3. Embeddings are generated for each chunk.
4. Embeddings are stored in Qdrant.
5. BM25 retrieves relevant keyword matches.
6. Hybrid retrieval combines the results.
7. A reranker selects the most relevant passages.
8. Groq generates an answer using the retrieved context.
9. Citations connect the answer to source documents.

## Project Structure

```text
LexRAG/
├── frontend/
├── src/
│   ├── generation/
│   ├── retrieval/
│   ├── config.py
│   ├── cli.py
│   └── schemas.py
├── data/
│   ├── raw/
│   └── processed/
├── logs/
├── config.yaml
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .gitignore
├── .env.example
└── README.md
```

## Prerequisites

- Python 3.11
- Docker Desktop
- A Groq API key
- A Hugging Face account and read token

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/LexRAG.git
cd LexRAG
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment Variables

Create a local `.env` file:

```bash
cp .env.example .env
```

Configure your credentials:

```env
GROQ_API_KEY=your_groq_api_key
HF_TOKEN=your_huggingface_token
QDRANT_API_KEY=
LOG_LEVEL=INFO
```

Never commit `.env` or expose API keys publicly.

## Configuration

Update `config.yaml` with your preferred:

- Embedding model
- Qdrant collection
- Retrieval parameters
- Reranking model
- Groq model

## Run with Docker

Start the application:

```bash
docker compose up -d --build
```

Open:

http://localhost:8501

Check container status:

```bash
docker compose ps
```

View application logs:

```bash
docker compose logs -f lexrag
```

## Run locally

Start Qdrant using Docker:

```bash
docker compose up -d qdrant
```

Then run Streamlit locally:

```bash
streamlit run frontend/app.py
```

## CLI Usage

Run a question through the command-line interface:

```bash
python -m src.cli "What are the KYC requirements for customer identification?"
```

## Security

- Store credentials in `.env`.
- Never commit API keys.
- Keep downloaded model weights and sensitive datasets out of Git.
- Use environment variables for deployment secrets.

## Future Improvements

- Support additional regulatory document sources.
- Improve citation verification.
- Add evaluation datasets and retrieval metrics.
- Optimize model loading and inference.
- Add authentication and user-level access controls.

## License

Specify your chosen license here.
