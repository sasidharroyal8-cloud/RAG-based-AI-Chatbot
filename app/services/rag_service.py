from typing import Any, Dict, List

from fastapi import HTTPException
from langchain_core.documents import Document

from app.core.config import MAX_DOCUMENT_LENGTH, DEFAULT_TOP_K
from app.core.llm import build_chat_model, create_prompt
from app.core.splitter import split_document
from app.core.storage import create_vector_store, load_vector_store, save_vector_store
from app.schemas import DocumentInput


def build_fallback_answer(query: str, results: List[Document]) -> str:
    snippets = [
        f"{index + 1}. {doc.page_content.strip()}"
        for index, doc in enumerate(results)
        if doc.page_content.strip()
    ]
    if not snippets:
        return (
            "No direct answer could be generated, but matching documents were retrieved."
        )

    return (
        "Groq is not configured, so this is a retrieval-only response.\n\n"
        f"Question: {query}\n\n"
        "Relevant document excerpts:\n"
        + "\n".join(snippets)
    )


def ingest_documents(documents: List[DocumentInput]) -> Dict[str, Any]:
    if not documents:
        raise HTTPException(status_code=400, detail="At least one document must be provided.")

    chunked_documents: List[Document] = []

    for doc in documents:
        if len(doc.text) > MAX_DOCUMENT_LENGTH:
            raise HTTPException(
                status_code=413,
                detail=f"Document {doc.id} exceeds maximum length of {MAX_DOCUMENT_LENGTH} characters.",
            )

        chunks = split_document(doc.text)
        for chunk_index, chunk in enumerate(chunks):
            metadata = {
                "source_id": doc.id,
                "chunk_index": chunk_index,
                **(doc.metadata or {}),
            }
            chunked_documents.append(
                Document(page_content=chunk.page_content, metadata=metadata)
            )

    document_store = load_vector_store()
    if document_store is None:
        document_store = create_vector_store(chunked_documents)
    else:
        document_store.add_documents(chunked_documents)

    save_vector_store(document_store)
    return {
        "status": "success",
        "ingested_chunks": len(chunked_documents),
        "document_count": len(documents),
    }


def query_documents(query: str, top_k: int = DEFAULT_TOP_K) -> Dict[str, Any]:
    store = load_vector_store()
    if store is None or store.index.ntotal == 0:
        raise HTTPException(status_code=404, detail="No documents have been ingested yet.")

    results = store.similarity_search(query, k=top_k)
    if not results:
        raise HTTPException(status_code=404, detail="No relevant documents found for the query.")

    prompt = create_prompt(query, results)
    try:
        chat_model = build_chat_model()
        response = chat_model.invoke(prompt).content
    except EnvironmentError as exc:
        response = build_fallback_answer(query, results)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"LLM generation failed: {exc}")

    return {
        "answer": response.strip(),
        "retrieved_documents": [
            {
                "source_id": doc.metadata.get("source_id"),
                "chunk_index": doc.metadata.get("chunk_index"),
                "snippet": doc.page_content[:500],
            }
            for doc in results
        ],
    }
