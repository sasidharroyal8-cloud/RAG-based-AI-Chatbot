from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent
VECTOR_STORE_DIR = DATA_DIR / "vector_store"
EMBEDDING_DIMENSION = 384
DEFAULT_TOP_K = 3
MAX_QUERY_LENGTH = 512
MAX_DOCUMENT_LENGTH = 10000
