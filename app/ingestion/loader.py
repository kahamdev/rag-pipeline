from pathlib import Path
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}

def load_file(file_path: str) -> list[Document]:
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        docs = PyPDFLoader(str(path)).load()
    elif suffix in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8", errors="replace")
        docs = [Document(page_content=text, metadata={"source": path.name})]
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    for doc in docs:
        doc.metadata["source"] = path.name
    return docs
