
from langchain_core.prompts import ChatPromptTemplate
from typing import Dict
import json
import re
from utils.llm import get_llm


def verify_quality(state: Dict) -> Dict:

    llm = get_llm(temperature=0.1)

    analysis = state.get("analysis", "")
    findings = state.get("research_results", [])
    sources = state.get("sources", [])

    source_count = len(sources)
    mode = state.get("mode", "quick")

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """Score research quality. Return ONLY valid JSON:

{{
  "relevance": 7,
  "completeness": 6,
  "evidence": 5,
  "citation": 6,
  "issues": ["..."],
  "missing_questions": ["specific missing question if any"],
  "sufficient": true
}}

Be strict on evidence.
Only list missing_questions that are truly needed."""
        ),
        (
            "human",
            """Query: {query}
Findings count: {count}
Sources count: {src}
Mode: {mode}

Analysis:
{analysis}"""
        )
    ])

    chain = prompt | llm

    response = chain.invoke({
        "query": state["query"],
        "count": len(findings),
        "src": source_count,
        "mode": mode,
        "analysis": analysis[:1500]
    })

    # Parse LLM JSON response
    try:
        content = re.sub(
            r"```(?:json)?\s*|\s*```",
            "",
            response.content.strip()
        ).strip()

        match = re.search(r'\{.*\}', content, re.DOTALL)

        data = json.loads(match.group()) if match else {}

        if not isinstance(data, dict):
            data = {}

    except (json.JSONDecodeError, AttributeError, TypeError):
        data = {}

    # Safely extract scores
    def get_score(key, default):
        try:
            value = float(data.get(key, default))

            if not 0 <= value <= 10:
                return default

            return value

        except (ValueError, TypeError):
            return default

    r = get_score("relevance", 6.5)
    c = get_score("completeness", 6.0)
    e = get_score(
        "evidence",
        5.5 if source_count else 4.0
    )
    s = get_score(
        "citation",
        6.0 if source_count else 4.0
    )

    # Calculate weighted quality score
    score = (
        0.25 * r +
        0.20 * c +
        0.35 * e +
        0.20 * s
    )

    sufficient = data.get("sufficient", score >= 6.5)

    # Quick mode: stop after first verification
    if mode == "quick":
        sufficient = True
        missing = []
    else:
        missing = data.get("missing_questions", [])

        if not isinstance(missing, list):
            missing = []

        missing = missing[:2]

    return {
        "verification": {
            "relevance": r,
            "completeness": c,
            "evidence": e,
            "citation": s,
            "score": round(score, 2),
            "issues": data.get("issues", []),
            "sufficient": sufficient
        },
        "quality_score": round(score, 2),
        "missing_questions": missing,
        "status": "verified",
        "iteration": state.get("iteration", 0) + 1
    }
