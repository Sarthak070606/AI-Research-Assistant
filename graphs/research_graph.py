from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from graphs.state import ResearchState
from agents.supervisor import create_plan
from agents.researcher import research_topic
from agents.analyst import analyze_findings
from agents.verifier import verify_quality
from agents.reporter import generate_report
from agents.contradiction import detect_contradictions
from typing import Optional, Dict, Any
import uuid
import os
import time

_CHECKPOINTER = None
_COMPILED = None


def get_checkpointer():
    global _CHECKPOINTER
    if _CHECKPOINTER is not None:
        return _CHECKPOINTER
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
        import sqlite3
        db_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "checkpoints.db")
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        conn = sqlite3.connect(db_path, check_same_thread=False)
        _CHECKPOINTER = SqliteSaver(conn)
        if hasattr(_CHECKPOINTER, "setup"):
            _CHECKPOINTER.setup()
    except Exception as exc:
        print(f"SQLite checkpointer unavailable; using in-memory: {exc}")
        _CHECKPOINTER = MemorySaver()
    return _CHECKPOINTER


def retrieve_context(state: ResearchState) -> dict:
    t0 = time.time()
    missing = state.get("missing_questions") or []
    if state.get("iteration", 0) > 0 and missing:
        queries = missing
    else:
        queries = state.get("subquestions") or state.get("plan") or [state.get("query", "")]
    context = ""
    try:
        from tools.rag_store import retrieve_for_queries
        context = retrieve_for_queries(queries, k=3)
    except Exception as e:
        print(f"RAG retrieve error: {e}")
        try:
            from tools.rag_store import retrieve
            context = "\n\n".join(retrieve(state.get("query", ""), k=4))
        except Exception as e2:
            print(f"RAG fallback error: {e2}")
            context = ""
    elapsed = round(time.time() - t0, 2)
    timings = dict(state.get("timings") or {})
    timings["retrieve"] = elapsed
    return {"retrieved_context": context, "status": "context_retrieved", "timings": timings}


def should_continue(state: ResearchState) -> str:
    score = state.get("quality_score", 0)
    iteration = state.get("iteration", 0)
    max_iter = state.get("max_iterations", 1)
    mode = state.get("mode", "quick")
    # Quick mode: stop early
    threshold = 6.5 if mode == "quick" else 6.8
    if score >= threshold or iteration >= max_iter:
        return "report"
    # Only loop if there are specific missing questions
    missing = state.get("missing_questions") or []
    if not missing:
        return "report"
    return "research"


def route_after_supervisor(state: ResearchState) -> str:
    if state.get("approved"):
        return "retrieve"
    return "wait_human"


def wait_human_node(state: ResearchState) -> dict:
    return {"status": "waiting_approval"}


def timed_node(fn, name: str):
    """Wrap a node to record execution time."""
    def wrapper(state: ResearchState) -> dict:
        t0 = time.time()
        out = fn(state)
        elapsed = round(time.time() - t0, 2)
        timings = dict(state.get("timings") or {})
        if isinstance(out, dict):
            # Merge any timings returned by the node
            node_timings = out.pop("timings", {}) or {}
            timings.update(node_timings)
            timings[name] = elapsed
            out["timings"] = timings
            return out
        timings[name] = elapsed
        return {"timings": timings}
    return wrapper


def build_graph(force_rebuild: bool = False):
    global _COMPILED
    if _COMPILED is not None and not force_rebuild:
        return _COMPILED

    graph = StateGraph(ResearchState)

    graph.add_node("supervisor", timed_node(create_plan, "supervisor"))
    graph.add_node("wait_human", wait_human_node)
    graph.add_node("retrieve", retrieve_context)
    graph.add_node("research", timed_node(research_topic, "research"))
    graph.add_node("contradiction", timed_node(detect_contradictions, "contradiction"))
    graph.add_node("analyze", timed_node(analyze_findings, "analyze"))
    graph.add_node("verify", timed_node(verify_quality, "verify"))
    graph.add_node("report", timed_node(generate_report, "report"))

    graph.set_entry_point("supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {"retrieve": "retrieve", "wait_human": "wait_human"}
    )
    graph.add_edge("wait_human", END)
    graph.add_edge("retrieve", "research")
    graph.add_edge("research", "contradiction")
    graph.add_edge("contradiction", "analyze")
    graph.add_edge("analyze", "verify")
    graph.add_conditional_edges(
        "verify",
        should_continue,
        {"research": "retrieve", "report": "report"}
    )
    graph.add_edge("report", END)

    checkpointer = get_checkpointer()
    _COMPILED = graph.compile(checkpointer=checkpointer)
    return _COMPILED


def _base_state(query: str, max_iterations: int = 1, approved: bool = False,
                human_feedback: str = "", plan: list = None, thread_id: str = None,
                mode: str = "quick") -> dict:
    if thread_id is None:
        thread_id = str(uuid.uuid4())
    # Mode defaults
    if mode == "quick":
        max_iterations = min(max_iterations, 1)
    else:
        max_iterations = min(max(max_iterations, 1), 3)
    return {
        "query": query,
        "plan": plan or [],
        "subquestions": plan or [],
        "research_results": [],
        "sources": [],
        "documents": [],
        "retrieved_context": "",
        "analysis": "",
        "contradictions": [],
        "verification": {},
        "quality_score": 0.0,
        "missing_questions": [],
        "report": "",
        "messages": [],
        "iteration": 0,
        "max_iterations": max_iterations,
        "approved": approved,
        "human_feedback": human_feedback,
        "status": "started",
        "thread_id": thread_id,
        "mode": mode,
        "timings": {}
    }


def get_plan_only(query: str, thread_id: Optional[str] = None, mode: str = "quick") -> dict:
    """Generate a plan without full graph execution."""
    if thread_id is None:
        thread_id = str(uuid.uuid4())
    state = _base_state(query=query, approved=False, thread_id=thread_id, mode=mode)
    plan_state = create_plan(state)
    return {
        "plan": plan_state.get("plan", []),
        "thread_id": thread_id,
        "status": "plan_created"
    }


def run_research(
    query: str,
    max_iterations: int = 1,
    approved: bool = True,
    human_feedback: str = "",
    plan: list = None,
    thread_id: Optional[str] = None,
    mode: str = "quick"
) -> dict:
    if not query or not query.strip():
        return {"error": "Empty query", "status": "error"}
    app = build_graph()
    max_iterations = max(1, min(int(max_iterations), 3))
    if thread_id is None:
        thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    initial = _base_state(
        query=query.strip(),
        max_iterations=max_iterations,
        approved=approved,
        human_feedback=human_feedback,
        plan=plan,
        thread_id=thread_id,
        mode=mode
    )
    t0 = time.time()
    result = app.invoke(initial, config)
    total = round(time.time() - t0, 2)
    timings = dict(result.get("timings") or {})
    timings["total"] = total
    result["timings"] = timings
    return result
