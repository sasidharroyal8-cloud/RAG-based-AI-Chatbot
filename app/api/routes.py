from typing import Any

from fastapi import APIRouter, Body, HTTPException
from pydantic import ValidationError

from app.core.config import DEFAULT_TOP_K
from app.core.storage import vector_store_exists
from app.schemas import DocumentInput, IngestRequest, QueryRequest, QueryResponse
from app.services.rag_service import ingest_documents, query_documents


router = APIRouter()


def normalize_ingest_payload(payload: Any) -> IngestRequest:
    try:
        if isinstance(payload, dict) and "documents" in payload:
            return IngestRequest.model_validate(payload)
        if isinstance(payload, dict):
            single_document = DocumentInput.model_validate(payload)
            return IngestRequest(documents=[single_document])
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()) from exc

    raise HTTPException(
        status_code=422,
        detail=(
            "Invalid ingest body. Send either "
            "{'documents': [...]} or a single {'id', 'text', 'metadata'} object."
        ),
    )


def normalize_query_payload(payload: Any) -> QueryRequest:
    if isinstance(payload, str):
        payload = {"query": payload}
    elif isinstance(payload, dict) and "query" not in payload and "question" in payload:
        payload = {**payload, "query": payload["question"]}

    try:
        return QueryRequest.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()) from exc


@router.get("/health")
def health_check() -> dict:
    return {"status": "ok", "vector_store_loaded": vector_store_exists()}


@router.post("/ingest")
def ingest_documents_endpoint(payload: Any = Body(...)) -> dict:
    request = normalize_ingest_payload(payload)
    return ingest_documents(request.documents)


@router.post("/query", response_model=QueryResponse)
def query_documents_endpoint(payload: Any = Body(...)) -> dict:
    request = normalize_query_payload(payload)
    return query_documents(request.query, request.top_k or DEFAULT_TOP_K)
