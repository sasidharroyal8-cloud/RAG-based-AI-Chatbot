from typing import List

import numpy as np
from langchain_core.embeddings import Embeddings
from sklearn.feature_extraction.text import HashingVectorizer

from app.core.config import EMBEDDING_DIMENSION


class LocalHashEmbeddings(Embeddings):
    def __init__(self, n_features: int = EMBEDDING_DIMENSION) -> None:
        self.vectorizer = HashingVectorizer(
            n_features=n_features,
            alternate_sign=False,
            norm="l2",
        )

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        matrix = self.vectorizer.transform(texts)
        return matrix.astype(np.float32).toarray().tolist()

    def embed_query(self, text: str) -> List[float]:
        matrix = self.vectorizer.transform([text])
        return matrix.astype(np.float32).toarray()[0].tolist()


def get_embeddings() -> Embeddings:
    return LocalHashEmbeddings()
