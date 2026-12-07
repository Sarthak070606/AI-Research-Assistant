from langchain_core.prompts import ChatPromptTemplate
from typing import Dict
import json
from utils.llm import get_llm


def create_plan(state: Dict) -> Dict:
    # If plan already exists and approved, reuse it
    if state.get("plan") and len(state.get("plan", [])) > 0 and state.get("approved"):
        return {
            "subquestions": state["plan"],
            "status": "plan_ready",
            "iteration": state.get("iteration", 0)
        }

    mode = state.get("mode", "quick")
    n_questions = 3 if mode == "quick" else 5

    llm = get_llm(temperature=0.2)
    feedback = state.get("human_feedback", "")
    extra = ""
    if feedback:
        extra = f"\nUser feedback: {feedback}\nAdjust accordingly."

    missing = state.get("missing_questions", [])
    if missing:
        extra += f"\nAlso cover these missing points: {missing}"

    prompt = ChatPromptTemplate.from_messages([
        ("system", f"""You are a research supervisor. Break the user query into exactly {n_questions} clear, focused research subquestions.
Return ONLY a valid JSON list of strings. No extra text or markdown.
Example: ["What is GraphRAG?", "How does it compare to traditional RAG?", "What are memory requirements?"]""" + extra),
        ("human", "Research query: {query}")
    ])
    chain = prompt | llm
    response = chain.invoke({"query": state["query"]})
    try:
        content = response.content.strip()
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
            content = content.strip()
        plan = json.loads(content)
        if not isinstance(plan, list):
            plan = [state["query"]]
        plan = [str(p).strip() for p in plan if str(p).strip()][:n_questions]
    except Exception:
        plan = [
            f"Background and definition of {state['query']}",
            f"Key advantages and use cases of {state['query']}",
            f"Limitations and challenges of {state['query']}",
        ]
        if mode != "quick":
            plan.append(f"Comparison with alternatives for {state['query']}")
            plan.append(f"Practical recommendations for {state['query']}")

    already_approved = state.get("approved", False)
    return {
        "plan": plan,
        "subquestions": plan,
        "status": "plan_created" if not already_approved else "plan_ready",
        "iteration": state.get("iteration", 0),
        "approved": already_approved
    }
