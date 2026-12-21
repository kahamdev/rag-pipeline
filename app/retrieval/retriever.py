from app.config import RETRIEVAL_K
from app.retrieval.vector_store import get_vector_store

def search_documents(query: str, k: int | None = None) -> list[dict]:
    store = get_vector_store()
    docs = store.similarity_search(query, k=k or RETRIEVAL_K)
    results = []
    for doc in docs:
        results.append({
            "content": doc.page_content,
            "source": doc.metadata.get("source", "unknown"),
            "page": doc.metadata.get("page"),
            "metadata": doc.metadata,
            "kind": "document",
        })
    return results
