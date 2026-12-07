from langchain_core.tools import tool
from typing import List, Dict
import os
import time
import hashlib
from datetime import datetime

# Simple in-memory cache for Tavily results (query -> (timestamp, results))
_SEARCH_CACHE: Dict[str, tuple] = {}
_CACHE_TTL = int(os.getenv("TAVILY_CACHE_TTL", "600"))  # 10 minutes


def _cache_key(query: str, max_results: int, depth: str) -> str:
    raw = f"{query}|{max_results}|{depth}"
    return hashlib.md5(raw.encode()).hexdigest()


def _get_cached(query: str, max_results: int, depth: str):
    key = _cache_key(query, max_results, depth)
    if key in _SEARCH_CACHE:
        ts, data = _SEARCH_CACHE[key]
        if time.time() - ts < _CACHE_TTL:
            return data
        del _SEARCH_CACHE[key]
    return None


def _set_cache(query: str, max_results: int, depth: str, data):
    key = _cache_key(query, max_results, depth)
    _SEARCH_CACHE[key] = (time.time(), data)


def web_search_structured(
    query: str,
    max_results: int = 5,
    search_depth: str = "basic",
) -> List[Dict]:
    """Search with caching, configurable depth/results, and proper error handling."""
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        return []

    cached = _get_cached(query, max_results, search_depth)
    if cached is not None:
        return cached

    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=api_key)
        results = client.search(
            query=query,
            max_results=max_results,
            search_depth=search_depth,
            include_answer=False,
        )
        sources = []
        for i, r in enumerate(results.get("results", [])):
            url = r.get("url", "")
            domain = ""
            if url:
                try:
                    domain = url.split("/")[2]
                except Exception:
                    domain = ""
            sources.append({
                "source_id": f"W{i+1}",
                "title": r.get("title", "Untitled"),
                "url": url,
                "domain": domain,
                "content": (r.get("content") or "")[:800],
                "retrieved_date": datetime.now().strftime("%Y-%m-%d"),
                "credibility": "web",
                "query": query,
            })
        _set_cache(query, max_results, search_depth, sources)
        return sources
    except Exception as e:
        print(f"Tavily search error for '{query[:60]}': {e}")
        return []


@tool
def web_search(query: str) -> str:
    """Search the web using Tavily and return structured results with URLs"""
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        return "TAVILY_API_KEY not set. Skipping live web search."
    try:
        sources = web_search_structured(query, max_results=5, search_depth="basic")
        if not sources:
            return "No results found"
        parts = []
        for s in sources:
            parts.append(
                f"Title: {s.get('title', '')}\n"
                f"URL: {s.get('url', '')}\n"
                f"Content: {s.get('content', '')[:700]}"
            )
        return "\n\n---\n\n".join(parts)
    except Exception as e:
        return f"Web search error: {str(e)}"


@tool
def document_search(query: str) -> str:
    """Search the local document knowledge base"""
    try:
        from tools.rag_store import retrieve
        docs = retrieve(query, k=4)
        if not docs:
            return "No relevant documents found in knowledge base"
        return "\n\n".join([f"[Doc] {d}" for d in docs])
    except Exception as e:
        return f"Document search failed: {str(e)}"


def clear_search_cache():
    global _SEARCH_CACHE
    _SEARCH_CACHE = {}
