"""Shared graph state for the RAG agent."""

from typing import TypedDict


class AgentState(TypedDict):
    """State passed between graph nodes."""

    query: str
    documents: list
    answer: str
