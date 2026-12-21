"""LangGraph orchestration for the agentic RAG flow."""

from typing import Literal
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

from app.config import OPENAI_API_KEY, OPENAI_MODEL, MAX_RETRIES, TAVILY_API_KEY
from app.agents.state import AgentState
from app.agents.prompts import REWRITE_PROMPT, ANSWER_PROMPT
from app.tools.document_search import document_search
from app.tools.web_search import web_search
from app.retrieval.reranker import rerank_results
from app.evaluation.relevance import grade_relevance
from app.evaluation.answer_quality import evaluate_answer

class RouteDecision(BaseModel):
    source: Literal["documents", "web", "both"] = Field(
        description="Best evidence source for the question"
    )

def _llm():
    if not OPENAI_API_KEY:
        raise RuntimeError("Set OPENAI_API_KEY in .env")
    return ChatOpenAI(model=OPENAI_MODEL, temperature=0, api_key=OPENAI_API_KEY)

def analyze_question(state: AgentState) -> dict:
    question = state["question"]
    if not TAVILY_API_KEY:
        return {"source_choice": "documents", "search_query": question}
    router = _llm().with_structured_output(RouteDecision)
    decision = router.invoke(
        "Choose the best retrieval source. Use documents for private/internal knowledge, "
        "web for current public facts, and both if both are needed. "
        f"Question: {question}"
    )
    return {"source_choice": decision.source, "search_query": question}

def retrieve_documents(state: AgentState) -> dict:
    query = state.get("search_query") or state["question"]
    found = document_search(query)
    return {"documents": found}

def search_public_web(state: AgentState) -> dict:
    query = state.get("search_query") or state["question"]
    found = web_search(query)
    return {"documents": state.get("documents", []) + found}

def merge_and_rerank(state: AgentState) -> dict:
    ranked = rerank_results(
        state.get("search_query") or state["question"],
        state.get("documents", []),
        top_n=6,
    )
    return {"documents": ranked}

def grade_documents(state: AgentState) -> dict:
    result = grade_relevance(state["question"], state.get("documents", []))
    return {"relevance": "relevant" if result.relevant else "not_relevant"}

def rewrite_query(state: AgentState) -> dict:
    retry_count = state.get("retry_count", 0) + 1
    rewritten = _llm().invoke(
        REWRITE_PROMPT.format(question=state["question"])
    ).content
    return {
        "search_query": str(rewritten).strip(),
        "retry_count": retry_count,
        "documents": [],
    }

def generate_answer(state: AgentState) -> dict:
    docs = state.get("documents", [])
    if not docs:
        answer = (
            "I could not find sufficient evidence in the connected knowledge sources "
            "to answer this question. Please add relevant documents or provide more context."
        )
        return {"answer": answer, "citations": []}

    evidence_parts = []
    citations = []
    for index, item in enumerate(docs, start=1):
        source = item.get("source", "unknown")
        title = item.get("title", "")
        label = f"{source}" + (f" — {title}" if title else "")
        evidence_parts.append(f"[{index}] Source: {label}\n{item.get('content', '')}")
        citations.append({
            "id": index,
            "source": source,
            "title": title,
            "kind": item.get("kind", "document"),
            "page": item.get("page"),
        })

    context = "\n\n".join(evidence_parts)
    answer = _llm().invoke(
        ANSWER_PROMPT.format(question=state["question"], context=context)
    ).content
    return {"answer": str(answer), "citations": citations}

def evaluate_final_answer(state: AgentState) -> dict:
    quality = evaluate_answer(
        state["question"],
        state.get("answer", ""),
        state.get("documents", []),
    )
    return {"quality": quality}

def route_source(state: AgentState) -> Literal["documents", "web", "both"]:
    return state.get("source_choice", "documents")

def after_relevance(state: AgentState) -> Literal["generate", "rewrite"]:
    if state.get("relevance") == "relevant":
        return "generate"
    if state.get("retry_count", 0) >= MAX_RETRIES:
        return "generate"
    return "rewrite"

def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("analyze", analyze_question)
    graph.add_node("retrieve_documents", retrieve_documents)
    graph.add_node("search_web", search_public_web)
    graph.add_node("merge_rerank", merge_and_rerank)
    graph.add_node("grade", grade_documents)
    graph.add_node("rewrite", rewrite_query)
    graph.add_node("generate", generate_answer)
    graph.add_node("evaluate", evaluate_final_answer)

    graph.add_edge(START, "analyze")
    graph.add_conditional_edges(
        "analyze",
        route_source,
        {
            "documents": "retrieve_documents",
            "web": "search_web",
            "both": "retrieve_documents",
        },
    )

    graph.add_conditional_edges(
        "retrieve_documents",
        lambda state: "web" if state.get("source_choice") == "both" else "merge",
        {"web": "search_web", "merge": "merge_rerank"},
    )
    graph.add_edge("search_web", "merge_rerank")
    graph.add_edge("merge_rerank", "grade")
    graph.add_conditional_edges(
        "grade",
        after_relevance,
        {"generate": "generate", "rewrite": "rewrite"},
    )
    graph.add_conditional_edges(
        "rewrite",
        lambda state: "documents",
        {"documents": "retrieve_documents"},
    )
    graph.add_edge("generate", "evaluate")
    graph.add_edge("evaluate", END)

    return graph.compile()

agent_graph = build_graph()

def ask_agent(question: str, thread_id: str = "default") -> dict:
    result = agent_graph.invoke(
        {
            "question": question,
            "search_query": question,
            "retry_count": 0,
            "documents": [],
        },
        config={"configurable": {"thread_id": thread_id}},
    )
    return {
        "answer": result.get("answer", ""),
        "citations": result.get("citations", []),
        "quality": result.get("quality", {}),
        "retrieval_attempts": result.get("retry_count", 0) + 1,
    }

