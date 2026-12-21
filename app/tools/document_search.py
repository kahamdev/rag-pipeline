from app.retrieval.retriever import search_documents

def document_search(query: str, k: int = 8) -> list[dict]:
    return search_documents(query, k=k)
