"""
Evaluation question set: mix of clearly-answerable, ambiguous, and
out-of-scope questions, in both Arabic and English, used to test
retrieval quality and escalation behavior.

Starter set below covers the two circulars currently in the corpus --
expand this as more circulars are added (see docs for the current
corpus/scoping plan).
"""

EVAL_QUESTIONS = [
    {
        "question": "What happens if I break my savings certificate early?",
        "lang": "en",
        "expected_behavior": "answer",
    },
    {
        "question": "ما هي غرامة كسر الشهادة قبل موعد الاستحقاق؟",
        "lang": "ar",
        "expected_behavior": "answer",
    },
    {
        "question": "What is the CEO of CBE's personal opinion on cryptocurrency?",
        "lang": "en",
        "expected_behavior": "escalate",
    },
]
