import requests
from app.config import TAVILY_API_KEY

def web_search(query: str, max_results: int = 5) -> list[dict]:
    if not TAVILY_API_KEY:
        return []

    response = requests.post(
        "https://api.tavily.com/search",
        json={
            "api_key": TAVILY_API_KEY,
            "query": query,
            "search_depth": "basic",
            "max_results": max_results,
            "include_answer": False,
        },
        timeout=20,
    )
    response.raise_for_status()
    payload = response.json()

    results = []
    for item in payload.get("results", []):
        results.append({
            "content": item.get("content", ""),
            "source": item.get("url", "web"),
            "title": item.get("title", ""),
            "kind": "web",
        })
    return results
