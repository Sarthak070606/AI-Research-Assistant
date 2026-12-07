from typing import TypedDict, List, Dict, Annotated, Any
from langgraph.graph.message import add_messages
import operator


def _merge_lists(left: List, right: List) -> List:
    """Append only new unique items (by question or url) to avoid duplicate accumulation."""
    if not left:
        return right or []
    if not right:
        return left
    # For research_results, dedupe by question
    if right and isinstance(right[0], dict) and "question" in right[0]:
        seen = {item.get("question") for item in left if isinstance(item, dict)}
        merged = list(left)
        for item in right:
            q = item.get("question") if isinstance(item, dict) else None
            if q and q not in seen:
                merged.append(item)
                seen.add(q)
            elif not q:
                merged.append(item)
        return merged
    # For sources, dedupe by url
    if right and isinstance(right[0], dict) and "url" in right[0]:
        seen = {item.get("url") for item in left if isinstance(item, dict) and item.get("url")}
        merged = list(left)
        for item in right:
            url = item.get("url") if isinstance(item, dict) else None
            if url and url not in seen:
                merged.append(item)
                seen.add(url)
            elif not url:
                merged.append(item)
        return merged
    return left + right


class ResearchState(TypedDict):
    query: str
    plan: List[str]
    subquestions: List[str]
    research_results: Annotated[List[Dict], _merge_lists]
    sources: Annotated[List[Dict], _merge_lists]
    documents: Annotated[List[Dict], operator.add]
    retrieved_context: str
    analysis: str
    contradictions: List[Dict]
    verification: Dict
    quality_score: float
    missing_questions: List[str]
    report: str
    messages: Annotated[list, add_messages]
    iteration: int
    max_iterations: int
    approved: bool
    human_feedback: str
    status: str
    thread_id: str
    mode: str
    timings: Dict[str, Any]
