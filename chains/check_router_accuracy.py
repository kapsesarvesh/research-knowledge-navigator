"""
Router accuracy check: runs a fixed set of 10 varied sample questions per
intent (30 total) through chains/router.py's classify_intent() ONLY — no
retrieval, no generation — and reports the routed intent for each, plus
overall and per-intent accuracy.

Why this exists: a single anecdotal failing example ("What NSF-funded
projects involve artificial intelligence research?" routing to
publication_search instead of funding_lookup) isn't enough to know whether
a prompt change actually helps, or just shuffles which questions fail. This
gives a real, repeatable accuracy number to compare before and after a
router prompt change.

The funding_lookup questions deliberately lean on words like "research" and
"projects" — the same words that show up constantly in publication_search
questions too ("research on X", "research projects studying Y") — since
that lexical overlap looks like the actual source of the misrouting: the
original router prompt gave the model no explicit signal that "research"
appearing in a question doesn't by itself mean "this question is about
papers." See chains/router.py's docstring for the fix this test was used
to validate.

Not named test_*.py / *_test.py on purpose (see chains/manual_smoke_test.py)
so it isn't auto-collected by pytest — it makes real Groq API calls.

Usage:
    python chains/check_router_accuracy.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from groq import Groq

from chains.router import Intent, classify_intent

TEST_CASES = [
    # --- publication_search ---
    ("What have recent papers found about large language model hallucination?", Intent.PUBLICATION_SEARCH),
    ("Can you summarize research on transformer attention mechanisms?", Intent.PUBLICATION_SEARCH),
    ("Are there any studies on the effectiveness of retrieval-augmented generation?", Intent.PUBLICATION_SEARCH),
    ("What does the literature say about few-shot learning in NLP?", Intent.PUBLICATION_SEARCH),
    ("Find papers about clinical NLP for electronic health records.", Intent.PUBLICATION_SEARCH),
    ("What research has been published on adversarial robustness in vision models?", Intent.PUBLICATION_SEARCH),
    ("Summarize findings from papers on prompt engineering techniques.", Intent.PUBLICATION_SEARCH),
    ("What do recent publications say about bias in language models?", Intent.PUBLICATION_SEARCH),
    ("Is there research comparing BERT and GPT architectures?", Intent.PUBLICATION_SEARCH),
    ("What papers discuss scaling laws for neural networks?", Intent.PUBLICATION_SEARCH),
    # --- funding_lookup (deliberately overlapping "research"/"projects" wording) ---
    ("What NSF-funded projects involve artificial intelligence research?", Intent.FUNDING_LOOKUP),
    ("Are there any grants available for machine learning research?", Intent.FUNDING_LOOKUP),
    ("What funding opportunities exist for clinical NLP research projects?", Intent.FUNDING_LOOKUP),
    ("Which NSF awards have funded natural language processing research?", Intent.FUNDING_LOOKUP),
    ("Is there a grant for early-career researchers working on AI safety?", Intent.FUNDING_LOOKUP),
    ("What research funding is available through grants.gov for data science projects?", Intent.FUNDING_LOOKUP),
    ("Are there any funded research projects on human-AI collaboration?", Intent.FUNDING_LOOKUP),
    ("What NIH funding opportunities support biomedical research projects?", Intent.FUNDING_LOOKUP),
    ("Can you find grants for postdoctoral research fellowships in computer science?", Intent.FUNDING_LOOKUP),
    ("What is the deadline for the NSF CAREER award research funding program?", Intent.FUNDING_LOOKUP),
    # --- irb_policy ---
    ("What does informed consent require for human research subjects?", Intent.IRB_POLICY),
    ("What counts as minimal risk under IRB policy?", Intent.IRB_POLICY),
    ("How does the IRB handle research involving vulnerable populations?", Intent.IRB_POLICY),
    ("What are the requirements for expedited IRB review?", Intent.IRB_POLICY),
    ("Do I need IRB approval for a survey study?", Intent.IRB_POLICY),
    ("What documentation does the IRB require for informed consent forms?", Intent.IRB_POLICY),
    ("How long does IRB approval last before renewal is needed?", Intent.IRB_POLICY),
    ("What are the rules for research involving children under IRB policy?", Intent.IRB_POLICY),
    ("Does secondary data analysis require IRB review?", Intent.IRB_POLICY),
    ("What is the process for reporting an adverse event to the IRB?", Intent.IRB_POLICY),
]


def run() -> list[tuple[str, Intent, Intent | None]]:
    client = Groq()
    results = []
    for question, expected in TEST_CASES:
        try:
            routed = classify_intent(question, client=client)
        except Exception as exc:
            print(f"ERROR classifying {question!r}: {exc}")
            routed = None
        results.append((question, expected, routed))
    return results


def report(results: list[tuple[str, Intent, Intent | None]]) -> None:
    print(f"{'':4} {'expected':<20} {'routed':<20} question")
    print("-" * 100)

    correct = 0
    per_intent_total: dict[Intent, int] = {}
    per_intent_correct: dict[Intent, int] = {}

    for question, expected, routed in results:
        is_correct = routed == expected
        correct += is_correct
        per_intent_total[expected] = per_intent_total.get(expected, 0) + 1
        per_intent_correct[expected] = per_intent_correct.get(expected, 0) + is_correct

        mark = "OK" if is_correct else "X"
        routed_str = routed.value if routed else "ERROR"
        print(f"{mark:4} {expected.value:<20} {routed_str:<20} {question}")

    print("-" * 100)
    print(f"Overall accuracy: {correct}/{len(results)} ({100 * correct / len(results):.1f}%)")
    for intent in Intent:
        total = per_intent_total.get(intent, 0)
        c = per_intent_correct.get(intent, 0)
        if total:
            print(f"  {intent.value:<20}: {c}/{total} ({100 * c / total:.1f}%)")


if __name__ == "__main__":
    report(run())
