import os
import json
from dotenv import load_dotenv
load_dotenv()

from eval.sample_questions import SAMPLE_QUESTIONS

def create_langsmith_dataset():
    api_key = os.getenv("LANGCHAIN_API_KEY") or os.getenv("LANGSMITH_API_KEY")
    if not api_key:
        print("No LANGCHAIN_API_KEY found. Skipping dataset creation.")
        print("Set it in .env to enable LangSmith.")
        return None
    try:
        from langsmith import Client
        client = Client()
        dataset_name = "research-platform-eval-v1"
        try:
            dataset = client.read_dataset(dataset_name=dataset_name)
            print(f"Dataset already exists: {dataset_name}")
        except Exception:
            dataset = client.create_dataset(
                dataset_name=dataset_name,
                description="Sample research questions for multi-agent research platform"
            )
            print(f"Created dataset: {dataset_name}")

        for item in SAMPLE_QUESTIONS:
            client.create_example(
                inputs={"query": item["query"]},
                outputs={"expected_points": item["expected_points"]},
                dataset_id=dataset.id
            )
        print(f"Added {len(SAMPLE_QUESTIONS)} examples")
        return dataset
    except Exception as e:
        print(f"LangSmith error: {e}")
        return None

def run_local_eval():
    from graphs.research_graph import run_research
    results = []
    for item in SAMPLE_QUESTIONS[:2]:
        print(f"\nEvaluating: {item['query'][:60]}...")
        try:
            res = run_research(item["query"], max_iterations=1, approved=True)
            score = res.get("quality_score", 0)
            report = res.get("report", "")
            hits = sum(1 for p in item["expected_points"] if p.lower() in report.lower())
            results.append({
                "query": item["query"],
                "quality_score": score,
                "expected_hits": hits,
                "total_expected": len(item["expected_points"])
            })
            print(f"  score={score:.1f}  expected_hits={hits}/{len(item['expected_points'])}")
        except Exception as e:
            print(f"  failed: {e}")
            results.append({"query": item["query"], "error": str(e)})
    out_path = os.path.join(os.path.dirname(__file__), "eval_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {out_path}")
    return results

if __name__ == "__main__":
    print("1. Creating / updating LangSmith dataset...")
    create_langsmith_dataset()
    print("\n2. Running local evaluation (first 2 questions)...")
    run_local_eval()
