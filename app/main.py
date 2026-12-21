from pathlib import Path
from uuid import uuid4
import shutil

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field

from app.config import UPLOAD_DIR
from app.ingestion.pipeline import ingest_file
from app.agents.graph import ask_agent
from app.retrieval.vector_store import check_qdrant

app = FastAPI(
    title="Agentic RAG API",
    description="Document ingestion and LangGraph-powered question answering.",
    version="1.0.0",
)

class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=4000)
    thread_id: str = Field(default="default", min_length=1, max_length=200)

@app.get("/")
def root():
    return {"message": "Agentic RAG API is running", "docs": "/docs"}

@app.get("/health")
def health():
    try:
        check_qdrant()
        qdrant_status = "connected"
    except Exception as exc:
        qdrant_status = f"unavailable: {type(exc).__name__}"
    return {"status": "ok", "qdrant": qdrant_status}

@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    allowed = {".pdf", ".txt", ".md"}
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(status_code=400, detail="Only PDF, TXT and MD files are supported.")

    upload_dir = Path(UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{uuid4().hex}{suffix}"
    destination = upload_dir / safe_name

    try:
        with destination.open("wb") as output:
            shutil.copyfileobj(file.file, output)
        result = ingest_file(str(destination))
        return {"filename": file.filename, "stored_as": safe_name, **result}
    except Exception as exc:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc
    finally:
        await file.close()

@app.post("/chat")
def chat(request: ChatRequest):
    try:
        return ask_agent(request.question, request.thread_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from exc
