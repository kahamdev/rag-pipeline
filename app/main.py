"""FastAPI entrypoint for the RAG pipeline."""

from fastapi import FastAPI

app = FastAPI(title="RAG Pipeline")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
