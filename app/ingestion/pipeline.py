from app.ingestion.loader import load_file
from app.ingestion.cleaner import clean_documents
from app.ingestion.chunker import chunk_documents
from app.ingestion.embedder import embed_and_store

def ingest_file(file_path: str) -> dict:
    loaded = load_file(file_path)
    cleaned = clean_documents(loaded)
    chunks = chunk_documents(cleaned)
    stored_count = embed_and_store(chunks)
    return {
        "loaded_pages_or_files": len(loaded),
        "cleaned_documents": len(cleaned),
        "chunks_created": len(chunks),
        "chunks_stored": stored_count,
    }
