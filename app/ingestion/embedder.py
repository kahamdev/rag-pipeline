from app.retrieval.vector_store import index_documents

def embed_and_store(chunks) -> int:
    # The vector store's embedding integration embeds each chunk before storage.
    return index_documents(chunks)
