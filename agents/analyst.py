from langchain_core.prompts import ChatPromptTemplate
from typing import Dict
from utils.llm import get_llm


def analyze_findings(state: Dict) -> Dict:
    llm = get_llm(temperature=0.2)
    findings = state.get("research_results", [])
    # Keep prompt short
    findings_text = "\n\n".join([
        f"Q: {r['question']}\nA: {r['findings'][:500]}" for r in findings[:6]
    ])
    contradictions = state.get("contradictions", [])
    contra_text = ""
    if contradictions:
        contra_text = "\nKnown contradictions: " + str(contradictions)[:400]

    prompt = ChatPromptTemplate.from_messages([
        ("system", """Synthesize research findings into a clear analysis (max 300 words).
Cover: key themes, agreements, disagreements, gaps. Cite [W#] when relevant."""),
        ("human", "Query: {query}\n\nFindings:\n{findings}{contra}")
    ])
    chain = prompt | llm
    response = chain.invoke({
        "query": state["query"],
        "findings": findings_text[:2800],
        "contra": contra_text
    })
    return {
        "analysis": response.content,
        "status": "analysis_done"
    }
