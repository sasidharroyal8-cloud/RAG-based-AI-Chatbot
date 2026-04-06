# RAG-Based AI Chatbot

This sample project implements a Retrieval-Augmented Generation (RAG) system using:
- FastAPI for API endpoints
- LangChain for document splitting, embeddings, and prompt chaining
- FAISS for vector similarity search
- Hugging Face sentence-transformers for embedding generation

## Project structure

- `app/main.py` - FastAPI application entrypoint
- `app/api/routes.py` - API route definitions and endpoint wiring
- `app/schemas.py` - request and response validation models
- `app/services/rag_service.py` - ingestion and query business logic
- `app/core/` - shared RAG helpers (config, storage, embeddings, LLM prompt, splitting)
- `vector_store/` - persisted FAISS index data generated at runtime

## Setup

1. Create a Python environment:

```bash
python -m venv .venv
.\.venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Set environment variables:

```bash
set GROQ_API_KEY=your_groq_api_key
set GROQ_MODEL=llama-3.1-8b-instant
```

4. Run the API server:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## API Endpoints

- `GET /health` - health check
- `POST /ingest` - ingest documents into FAISS
- `POST /query` - ask a query and receive a context-aware answer

## Example ingest request

```json
{
  "documents": [
    {
      "id": "doc1",
      "text": "LangChain makes it straightforward to build RAG applications.",
      "metadata": {"source": "example", "category": "tutorial"}
    }
  ]
}
```

## Example query request

```json
{
  "query": "How can I build a RAG chatbot?",
  "top_k": 4
}
```
