import os

from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore

def create_vector_store(chunks):

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    vector_store = QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        url=os.getenv("QDRANT_URL"),
        api_key=os.getenv("QDRANT_API_KEY") or None,
        collection_name="knowledge_base"
    )

    return vector_store