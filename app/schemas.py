from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, constr


class DocumentInput(BaseModel):
    id: constr(strip_whitespace=True, min_length=1) = Field(
        ...,
        description="A unique document ID.",
        examples=["doc1"],
    )
    text: constr(strip_whitespace=True, min_length=1) = Field(
        ...,
        description="The document text to store for retrieval.",
        examples=["FastAPI serves the API and FAISS stores vector embeddings."],
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default_factory=dict,
        description="Optional key-value metadata for the document.",
        examples=[{"source": "sample", "topic": "rag"}],
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "id": "doc1",
                "text": "FastAPI serves the API and FAISS stores vector embeddings.",
                "metadata": {"source": "sample", "topic": "rag"},
            }
        }
    }


class IngestRequest(BaseModel):
    documents: List[DocumentInput] = Field(
        ...,
        min_items=1,
        description="One or more documents to ingest into the vector store.",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "documents": [
                    {
                        "id": "doc1",
                        "text": "FastAPI serves the API and FAISS stores vector embeddings.",
                        "metadata": {"source": "sample", "topic": "rag"},
                    }
                ]
            }
        }
    }


class QueryRequest(BaseModel):
    query: constr(strip_whitespace=True, min_length=1, max_length=512) = Field(
        ...,
        description="The user question to search against the ingested documents.",
        examples=["What does this system use?"],
    )
    top_k: Optional[int] = Field(
        3,
        ge=1,
        le=10,
        description="How many matching chunks to retrieve.",
        examples=[3],
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "query": "What does this system use?",
                "top_k": 3,
            }
        }
    }


class QueryResponse(BaseModel):
    answer: str
    retrieved_documents: List[Dict[str, Any]]
