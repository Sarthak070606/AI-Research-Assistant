
from langchain_core.prompts import ChatPromptTemplate
from typing import Dict
import json
import re
from utils.llm import get_llm


def detect_contradictions(state: Dict) -> Dict:

    findings = state.get("research_resultsa", [])

    if len(findings) < 2:
        return {
            "contradictions": [],
            "status": "no_contradictions"
        }

    # Skip LLM call in quick mode if few findings
    mode = state.get("mode", "quick")

    if mode == "quick" and len(findings) <= 2:
        return {
            "contradictions": [],
            "status": "skipped_quick"
        }

    text = "\n\n".join([
        f"Q: {f.get('question')}\nFindings: {f.get('findings', '')[:400]}"
        for f in findings[:5]
    ])

    llm = get_llm(temperature=0.1)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """Detect real contradictions between findings.

Return ONLY a JSON list.

Each item must have this structure:
{{"topic": "...", "claim_1": "...", "claim_2": "...", "reason": "..."}}

If no contradictions exist, return [].
"""
        ),
        (
            "human",
            "Findings:\n{findings}"
        )
    ])

    chain = prompt | llm

    response = chain.invoke({
        "findings": text[:2500]
    })

    try:
        content = re.sub(
            r"```(?:json)?\s*|\s*```",
            "",
            response.content.strip()
        ).strip()

        match = re.search(r'\[.*\]', content, re.DOTALL)

        data = json.loads(match.group()) if match else []

        if not isinstance(data, list):
            data = []

    except (json.JSONDecodeError, AttributeError, TypeError):
        data = []

    return {
        "contradictions": data,
        "status": "contradictions_checked"
    }
