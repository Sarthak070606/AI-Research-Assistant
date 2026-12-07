from langchain_core.prompts import ChatPromptTemplate
from typing import Dict
from datetime import datetime
from utils.llm import get_llm


def generate_report(state: Dict) -> Dict:
    llm = get_llm(temperature=0.3)
    mode = state.get("mode", "quick")

    findings_text = "\n\n".join([
        f"### {r['question']}\n{r['findings'][:600]}" for r in state.get("research_results", [])[:6]
    ])

    sources = state.get("sources", [])
    source_list = ""
    seen_urls = set()
    for i, s in enumerate(sources):
        url = s.get("url", "")
        if url and url not in seen_urls:
            seen_urls.add(url)
            source_list += f"- [{s.get('source_id', f'S{i+1}')}] {s.get('title', 'Source')} — {url}\n"

    contradictions = state.get("contradictions", [])
    contra_section = ""
    if contradictions:
        contra_section = "\nDisagreements:\n" + str(contradictions)[:600]

    if mode == "quick":
        system = """Write a concise research report (max 400 words) with these sections:
1. Summary
2. Key Findings
3. Limitations
4. Sources
Cite [W# Be honest about weak evidence."""
    else:
        system = """Write a clear structured research report with:
1. Executive Summary
2. Key Findings
3. Detailed Analysis
4. Contradictions / Open Questions
5. Limitations
6. Recommendations
7. Sources
Cite [W#]. Be honest about weak evidence."""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system),
        ("human", """Question: {query}

Plan: {plan}

Findings:
{findings}

Analysis:
{analysis}
{contra}

Quality: {score}/10

Sources:
{sources}

Write the report:""")
    ])
    chain = prompt | llm
    response = chain.invoke({
        "query": state["query"],
        "plan": "; ".join(state.get("plan", [])[:5]),
        "findings": findings_text[:3000],
        "analysis": (state.get("analysis") or "")[:1200],
        "contra": contra_section,
        "score": state.get("quality_score", 0),
        "sources": source_list[:1200] or "No live web sources"
    })

    timings = state.get("timings") or {}
    timing_note = ""
    if timings.get("total"):
        timing_note = f"**Total time:** {timings.get('total')}s  \n"

    report = f"""# Research Report
**Query:** {state['query']}  
**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}  
**Quality:** {state.get('quality_score', 'N/A')}/10  
**Mode:** {mode} | **Iterations:** {state.get('iteration', 0)}  
{timing_note}
---

{response.content}

---

## Sources
{source_list if source_list else "_No structured web sources (local mode)_"}
"""
    return {
        "report": report,
        "status": "completed"
    }
