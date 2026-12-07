from langchain_core.prompts import ChatPromptTemplate
from typing import Dict, List
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import time
from utils.llm import get_llm


def _research_one(question: str, retrieved: str, max_results: int = 4, depth: str = "basic") -> Dict:
    t0 = time.time()
    sources = []
    web_context = ""
    try:
        from tools.search_tools import web_search_structured
        sources = web_search_structured(question, max_results=max_results, search_depth=depth)
        if sources:
            web_context = "\n\n".join([
                f"[{s['source_id']}] {s['title']}\nURL: {s['url']}\n{s['content']}"
                for s in sources
            ])
        else:
            web_context = "No live web results available."
    except Exception as e:
        web_context = f"Web search unavailable ({e}). Using model knowledge + documents."

    llm = get_llm(temperature=0.3)
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a research agent. Use the provided web results and document context.
Write concise, clear findings (max 250 words). Cite sources using [W1], [W2] when possible.
If evidence is weak or missing, say so. Do not invent URLs or sources."""),
        ("human", """Question: {question}

Web results:
{web}

Document context:
{docs}

Write the research findings:""")
    ])
    chain = prompt | llm
    response = chain.invoke({
        "question": question,
        "web": web_context[:2500],
        "docs": (retrieved or "None")[:1200]
    })
    elapsed = round(time.time() - t0, 2)
    return {
        "question": question,
        "findings": response.content,
        "type": "research",
        "sources": sources,
        "elapsed": elapsed
    }


def research_topic(state: Dict) -> Dict:
    mode = state.get("mode", "quick")
    missing = state.get("missing_questions") or []
    if state.get("iteration", 0) > 0 and missing:
        subqs = missing
    else:
        subqs = state.get("subquestions") or state.get("plan") or [state["query"]]

    # Mode limits
    if mode == "quick":
        subqs = subqs[:3]
        max_results = 3
        depth = "basic"
        workers = 1  # sequential LLM for low VRAM
    else:
        subqs = subqs[:5]
        max_results = 5
        depth = "advanced"
        workers = int(os.getenv("RESEARCH_WORKERS", "1"))

    retrieved = state.get("retrieved_context", "")
    results = []
    all_sources = []
    timings = []

    # Prefer sequential for RTX 3050 6GB to avoid GPU thrashing
    if workers <= 1:
        for q in subqs:
            try:
                res = _research_one(q, retrieved, max_results=max_results, depth=depth)
                results.append({
                    "question": res["question"],
                    "findings": res["findings"],
                    "type": res["type"],
                    "elapsed": res.get("elapsed", 0)
                })
                all_sources.extend(res.get("sources", []))
                timings.append(res.get("elapsed", 0))
            except Exception as e:
                results.append({
                    "question": q,
                    "findings": f"Research failed: {e}",
                    "type": "error",
                    "elapsed": 0
                })
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(_research_one, q, retrieved, max_results, depth): q
                for q in subqs
            }
            for fut in as_completed(futures):
                try:
                    res = fut.result()
                    results.append({
                        "question": res["question"],
                        "findings": res["findings"],
                        "type": res["type"],
                        "elapsed": res.get("elapsed", 0)
                    })
                    all_sources.extend(res.get("sources", []))
                    timings.append(res.get("elapsed", 0))
                except Exception as e:
                    q = futures[fut]
                    results.append({
                        "question": q,
                        "findings": f"Research failed: {e}",
                        "type": "error",
                        "elapsed": 0
                    })

    return {
        "research_results": results,
        "sources": all_sources,
        "status": "research_done",
        "timings": {"research": sum(timings), "per_question": timings}
    }
