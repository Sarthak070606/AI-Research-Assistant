
import time
from utils.llm import get_llm


def generate_model_answers(query, research_result, selected_models):

    results = {}

    report = research_result.get("report", "")

    findings = research_result.get("research_results", [])

    findings_text = "\n\n".join(
        [
            f"Question: {item.get('question', '')}\n"
            f"Findings: {item.get('findings', '')}"
            for item in findings
        ]
    )

    sources = research_result.get("sources", [])

    seen_urls = set()
    unique_sources = []

    for source in sources:
        url = source.get("url", "")

        if url and url not in seen_urls:
            seen_urls.add(url)
            unique_sources.append(source)

    sources_text = "\n".join(
        [
            f"[{source.get('source_id', '')}] "
            f"{source.get('title', 'Source')} - "
            f"{source.get('url', '')}"
            for source in unique_sources
        ]
    )

    research_context = f"""
RESEARCH QUESTION:
{query}

FINAL RESEARCH REPORT:
{report}

RESEARCH FINDINGS:
{findings_text}

RESEARCH SOURCES:
{sources_text}
"""

    research_context = research_context[:16000]

    prompt = f"""
You are an independent AI research assistant.

Answer the following research question using the provided
research information.

{research_context}

INSTRUCTIONS:

1. Answer the original research question directly.
2. Use the research findings and evidence.
3. Explain important concepts clearly.
4. Organize your answer using Markdown headings.
5. Include relevant examples where useful.
6. Do not invent statistics, facts or references.
7. Mention limitations and missing information.
8. Include source references when relevant.
9. Do not claim that you performed additional web searches.

Generate a complete, detailed research answer.
"""

    for model_name in selected_models:

        start_time = time.time()

        try:
            llm = get_llm(
                temperature=0.2,
                model=model_name
            )

            response = llm.invoke(prompt)

            answer = response.content

            if isinstance(answer, list):
                answer = "\n".join(
                    str(item) for item in answer
                )

            results[model_name] = {
                "answer": str(answer),
                "time": round(time.time() - start_time, 2),
                "status": "success"
            }

        except Exception as exc:

            results[model_name] = {
                "answer": str(exc),
                "time": round(time.time() - start_time, 2),
                "status": "error"
            }

    return results
