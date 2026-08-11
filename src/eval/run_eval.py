"""
Runs EVAL_QUESTIONS through the live graph (retrieve -> answer -> attribute)
and logs confidence scores and escalation behavior for each question.

Note: this is NOT the chain-of-thought ablation study -- that's a separate,
heavier offline analysis (perturbing/removing claims to test whether
they're load-bearing) still to be built. This script only exercises the
live path with a small question set, as a lighter sanity check.

Usage: python -m src.eval.run_eval
"""

from src.eval.eval_set import EVAL_QUESTIONS
from src.graph.build_graph import build_graph


def main():
    if not EVAL_QUESTIONS:
        print("EVAL_QUESTIONS is empty -- add some questions to src/eval/eval_set.py first.")
        return

    app = build_graph()
    correct = 0

    for item in EVAL_QUESTIONS:
        result = app.invoke({"query": item["question"], "k": 5})
        actual_behavior = "escalate" if result.get("escalate") else "answer"
        match = actual_behavior == item["expected_behavior"]
        correct += match

        print(f"Q: {item['question']}")
        print(f"  expected: {item['expected_behavior']}  actual: {actual_behavior}  {'OK' if match else 'MISMATCH'}")
        print(f"  confidence: {result.get('confidence', 0):.3f}")
        print(f"  answer: {(result.get('answer_text') or '')[:150]}")
        print()

    print(f"{correct}/{len(EVAL_QUESTIONS)} matched expected behavior")


if __name__ == "__main__":
    main()
