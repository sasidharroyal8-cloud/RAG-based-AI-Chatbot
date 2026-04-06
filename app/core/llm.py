import os
from typing import List

from langchain_core.documents import Document
from langchain_groq import ChatGroq


def build_chat_model() -> ChatGroq:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError("GROQ_API_KEY is required for the chat model.")
    return ChatGroq(
        model=os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant"),
        temperature=0.2,
        api_key=api_key,
    )


def create_prompt(query: str, context_chunks: List[Document]) -> str:
    retrieved_context = "\n\n".join(
        [f"Source {i + 1}: {chunk.page_content}" for i, chunk in enumerate(context_chunks)]
    )
    return (
        "You are a helpful and safe AI assistant. Use the retrieved document excerpts to answer the user's question. "
        "If the answer is not contained in the context, respond that you could not find a reliable answer from the documents. "
        "Avoid hallucinations and keep the response concise.\n\n"
        f"Context:\n{retrieved_context}\n\n"
        f"Question: {query}\n\nAnswer:"
    )
