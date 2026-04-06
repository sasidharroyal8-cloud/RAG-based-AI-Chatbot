from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from app.core.embeddings import get_embeddings
from app.core.config import VECTOR_STORE_DIR


def vector_store_exists() -> bool:
    return (
        VECTOR_STORE_DIR.exists()
        and (VECTOR_STORE_DIR / "index.faiss").exists()
        and (VECTOR_STORE_DIR / "index.pkl").exists()
    )


def load_vector_store() -> Optional[FAISS]:
    embeddings = get_embeddings()
    if vector_store_exists():
        return FAISS.load_local(
            str(VECTOR_STORE_DIR),
            embeddings,
            allow_dangerous_deserialization=True,
        )
    return None


def create_vector_store(documents: list[Document]) -> FAISS:
    return FAISS.from_documents(documents, get_embeddings())


def save_vector_store(store: FAISS) -> None:
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    store.save_local(str(VECTOR_STORE_DIR))
