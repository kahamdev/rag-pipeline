from typing import TypedDict, Literal

class AgentState(TypedDict, total=False):
    question: str
    search_query: str
    source_choice: Literal["documents", "web", "both"]
    documents: list[dict]
    relevance: str
    retry_count: int
    answer: str
    citations: list[dict]
    quality: dict
    error: str
