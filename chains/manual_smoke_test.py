"""
Manual Phase 2 smoke test: runs one sample question per intent through the
full router -> retrieve -> generate chain, and prints the routed intent, the
retrieved chunk(s), and the generated answer for each — so routing and
grounding can both be eyeballed in a single pass before moving to Phase 3.

Not named test_*.py / *_test.py on purpose: this is a manual, human-read
script (it makes real Groq API calls and needs a populated index), not a
pytest suite that should get auto-collected.

Requires:
  - A populated FAISS index — run the Phase 1 pipeline first (fetch_*.py /
    load_policy_pdfs.py -> chunk.py -> build_index.py).
  - GROQ_API_KEY set, either in the environment or in a .env file at the
    project root (see .env.example).

Usage:
    python chains/manual_smoke_test.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # retrieved text may contain non-cp1252 Unicode

from groq import Groq

from chains.rag_chain import answer_question, load_retrieval_backend

# One question per intent, so a single run exercises all three routing paths and
# all three prompt templates.
SAMPLE_QUESTIONS = [
    ("publication_search", "What have recent papers found about large language model hallucination?"),
    ("funding_lookup", "Are there any NSF grants or awards related to AI safety research?"),
    ("irb_policy", "What does informed consent require for human research subjects?"),
]


def main() -> None:
    client = Groq()
    index, metadata, embed_model = load_retrieval_backend()
    print(f"Loaded index with {index.ntotal} chunks.\n")

    for expected_intent, question in SAMPLE_QUESTIONS:
        result = answer_question(question, client=client, index=index, metadata=metadata, embed_model=embed_model)

        routed_ok = "OK" if result["intent"] == expected_intent else "MISMATCH"
        print("=" * 80)
        print(f"Question: {question}")
        print(f"Expected intent: {expected_intent}  |  Routed intent: {result['intent']}  [{routed_ok}]")
        print(f"Retrieved {len(result['retrieved_chunks'])} chunk(s):")
        for c in result["retrieved_chunks"]:
            snippet = c["chunk_text"][:200].replace("\n", " ")
            print(f"  - ({c['source_type']}) {c['title']}  [score={c['score']:.4f}]")
            print(f"    {snippet}...")
        print(f"\nAnswer:\n{result['answer']}\n")


if __name__ == "__main__":
    main()
