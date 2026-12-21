from functools import lru_cache
from qdrant_client import QdrantClient
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from app.config import (
    OPENAI_API_KEY, EMBEDDING_MODEL, QDRANT_URL,
    QDRANT_API_KEY, QDRANT_COLLECTION
)

@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    if not OPENAI_API_KEY:
        raise RuntimeError("Set OPENAI_API_KEY in your .env file.")
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=OPENAI_API_KEY,
    )

@lru_cache(maxsize=1)
def get_vector_store() -> QdrantVectorStore:
    return QdrantVectorStore(
        client=QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY),
        collection_name=QDRANT_COLLECTION,
        embedding=get_embeddings(),
    )

def index_documents(chunks) -> int:
    if not chunks:
        return 0
    store = get_vector_store()
    store.add_documents(chunks)
    return len(chunks)

def check_qdrant() -> bool:
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=3)
    client.get_collections()
    return True
