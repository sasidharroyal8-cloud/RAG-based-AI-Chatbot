from fastapi import FastAPI

from app.api.routes import router
from app.core.config import VECTOR_STORE_DIR


def create_app() -> FastAPI:
    app = FastAPI(
        title="RAG Chatbot API",
        description="A LangChain + FAISS retrieval augmented generation API",
        version="1.0.0",
    )

    @app.on_event("startup")
    def startup_event() -> None:
        VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

    app.include_router(router)
    return app


app = create_app()
