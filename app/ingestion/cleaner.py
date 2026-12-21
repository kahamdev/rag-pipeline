import re
from langchain_core.documents import Document

def clean_documents(documents: list[Document]) -> list[Document]:
    cleaned = []
    for doc in documents:
        text = doc.page_content.replace("\x00", " ")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = text.strip()
        if text:
            cleaned.append(
                Document(page_content=text, metadata=dict(doc.metadata))
            )
    return cleaned
