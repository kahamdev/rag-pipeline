import re

def _terms(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9_]+", text.lower()))

def rerank_results(query: str, results: list[dict], top_n: int = 6) -> list[dict]:
    # Transparent baseline: rank by query-term overlap.
    # Replace with a cross-encoder/model reranker after benchmarking.
    query_terms = _terms(query)
    scored = []
    for item in results:
        content_terms = _terms(item.get("content", ""))
        overlap = len(query_terms & content_terms)
        score = overlap / max(len(query_terms), 1)
        scored.append(({**item, "rerank_score": round(score, 4)}, score))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return [item for item, _ in scored[:top_n]]
