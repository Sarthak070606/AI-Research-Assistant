from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

app = FastAPI(title="Research Platform API", version="0.4")


class ResearchRequest(BaseModel):
    query: str
    max_iterations: Optional[int] = 1
    approved: Optional[bool] = True
    human_feedback: Optional[str] = ""
    plan: Optional[List[str]] = None
    mode: Optional[str] = "quick"  # quick | deep


class ResearchResponse(BaseModel):
    report: str
    quality_score: float
    plan: list
    status: str
    iteration: int
    thread_id: str
    sources_count: int
    contradictions_count: int
    timings: Optional[Dict[str, Any]] = None


@app.get("/")
def home():
    return {"message": "Research Platform API", "status": "running", "version": "0.4"}


@app.post("/research", response_model=ResearchResponse)
def do_research(req: ResearchRequest):
    if not req.query or not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    mode = req.mode if req.mode in ("quick", "deep") else "quick"
    try:
        from graphs.research_graph import run_research
        result = run_research(
            req.query.strip(),
            max_iterations=req.max_iterations or 1,
            approved=req.approved if req.approved is not None else True,
            human_feedback=req.human_feedback or "",
            plan=req.plan,
            mode=mode
        )
        if result.get("error"):
            raise HTTPException(status_code=400, detail=result["error"])
        return ResearchResponse(
            report=result.get("report", ""),
            quality_score=result.get("quality_score", 0.0),
            plan=result.get("plan", []),
            status=result.get("status", "unknown"),
            iteration=result.get("iteration", 0),
            thread_id=result.get("thread_id", ""),
            sources_count=len(result.get("sources", [])),
            contradictions_count=len(result.get("contradictions", [])),
            timings=result.get("timings")
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health():
    import httpx
    from utils.config import OLLAMA_URL, LLM_MODEL
    try:
        response = httpx.get(f"{OLLAMA_URL.rstrip('/')}/api/tags", timeout=3.0)
        response.raise_for_status()
        models = [item.get("name", "") for item in response.json().get("models", [])]
        ollama_ok = True
        model_available = any(
            name == LLM_MODEL or name.startswith(LLM_MODEL.split(":")[0] + ":")
            for name in models
        )
    except Exception:
        models = []
        ollama_ok = False
        model_available = False
    return {
        "status": "ok" if ollama_ok and model_available else "degraded",
        "ollama_connected": ollama_ok,
        "configured_model": LLM_MODEL,
        "model_available": model_available,
        "tavily_enabled": bool(os.getenv("TAVILY_API_KEY", "").strip())
    }


@app.get("/diagnostics")
def diagnostics():
    """Lightweight diagnostics endpoint."""
    results = {}
    # Ollama
    try:
        import httpx
        url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        r = httpx.get(f"{url.rstrip('/')}/api/tags", timeout=4.0)
        results["ollama"] = {"ok": r.status_code == 200, "models": [m["name"] for m in r.json().get("models", [])][:8]}
    except Exception as e:
        results["ollama"] = {"ok": False, "error": str(e)}
    # Tavily
    key = os.getenv("TAVILY_API_KEY", "").strip()
    if not key:
        results["tavily"] = {"ok": False, "error": "not configured"}
    else:
        try:
            from tavily import TavilyClient
            client = TavilyClient(api_key=key)
            client.search(query="ping", max_results=1, search_depth="basic")
            results["tavily"] = {"ok": True}
        except Exception as e:
            results["tavily"] = {"ok": False, "error": str(e)}
    # Chroma
    try:
        from tools.rag_store import get_collection
        col = get_collection()
        results["chroma"] = {"ok": col is not None, "count": col.count() if col else 0}
    except Exception as e:
        results["chroma"] = {"ok": False, "error": str(e)}
    return results
