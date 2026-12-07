import os
from dotenv import load_dotenv
load_dotenv()

from graphs.research_graph import run_research, get_plan_only

def main():
    print("=" * 50)
    print("  Research Platform - Multi Agent System")
    print("=" * 50)
    print()

    query = input("Enter your research question: ").strip()
    if not query:
        query = "Compare GraphRAG with traditional RAG and recommend best option for low memory devices"

    use_approval = input("Require plan approval? (y/n) [n]: ").strip().lower() == "y"

    if use_approval:
        print("\nCreating plan...")
        plan_res = get_plan_only(query)
        plan = plan_res.get("plan", [])
        thread_id = plan_res.get("thread_id")
        print("\nProposed plan:")
        for i, p in enumerate(plan, 1):
            print(f"  {i}. {p}")
        ans = input("\nApprove? (y to approve / or type edits as numbered list): ").strip()
        if ans.lower() == "n":
            print("Cancelled.")
            return
        if ans.lower() != "y" and ans:
            lines = [l.strip() for l in ans.split("\n") if l.strip()]
            new_plan = []
            for l in lines:
                if ". " in l[:5]:
                    new_plan.append(l.split(". ", 1)[-1])
                else:
                    new_plan.append(l)
            if new_plan:
                plan = new_plan
        print("\nRunning research with shared checkpoint...")
        result = run_research(query, max_iterations=2, approved=True, plan=plan, thread_id=thread_id)
    else:
        print("\nStarting research (no approval)...\n")
        result = run_research(query, max_iterations=2, approved=True)

    print("\n" + "=" * 50)
    print("FINAL REPORT")
    print("=" * 50)
    print(result.get("report", "No report generated"))
    print("\nQuality Score:", result.get("quality_score"))
    print("Iterations:", result.get("iteration"))
    print("Sources captured:", len(result.get("sources", [])))
    print("Contradictions:", len(result.get("contradictions", [])))
    print("Status:", result.get("status"))
    print("Thread ID:", result.get("thread_id"))

if __name__ == "__main__":
    main()
