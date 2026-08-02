"""
Phase 4 real performance evaluation: measures actual end-to-end RAG pipeline
latency on a fixed set of realistic researcher questions against our real
dataset (128 documents / 713 chunks — RAG/clinical NLP papers, AI/ML funding
records, the ASU IRB procedures document), and compares it to an explicitly
labeled ESTIMATE of manual lookup time.

What's actually measured (real, reproducible):
  For each question, the full router -> retrieve -> generate pipeline
  (chains/rag_chain.answer_question — the same function api/app.py's
  /query endpoint calls) is timed end-to-end with time.perf_counter(),
  against the live FAISS index and a real Groq API call. This is exactly
  the latency a user of the Flask API or Streamlit UI experiences.

What's NOT measured, and why (read before trusting the "% faster" figure):
  There is no human-timing study behind the "manual lookup" column. Running
  one would mean recruiting people, giving them this same corpus, and
  timing how long they actually take to find an answer by hand — out of
  scope here. Instead, each intent gets a single ESTIMATED constant (see
  MANUAL_LOOKUP_ESTIMATE_SECONDS below), reasoned from the shape of a
  *realistic* manual-lookup task for that source type in THIS project's own
  corpus — deliberately modeling "scan and identify the relevant material,"
  not "read everything cover to cover." An earlier version of this estimate
  modeled full reading (skimming abstracts AND reading 1-2 papers in full,
  opening AND reading through several grants.gov/NSF listings, reading an
  entire IRB policy section end to end) and came out to ~8-12 minutes per
  question — that overstated what a researcher doing a quick lookup
  actually does, so it was revised down to the scan-and-identify numbers
  below. These are still not from a citation, not from a controlled
  experiment, and not personalized to any individual searcher's speed or
  domain familiarity — just a more conservative, more defensible estimate
  than the original one. Treat every percentage in eval/results.md as
  illustrative of the right order of magnitude, not a rigorous, citable
  result — see the Limitations section written into that report for the
  full list of caveats.

Usage:
    python eval/measure_latency.py
"""

import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from groq import Groq

from chains.rag_chain import answer_question, load_retrieval_backend
from chains.router import Intent

RESULTS_PATH = Path(__file__).resolve().parent / "results.md"

# ESTIMATED, not measured — see module docstring. Each models a "scan and
# identify the relevant material" task, not "read everything cover to
# cover" — that distinction is the whole reason these numbers are lower
# than an earlier, less defensible version of this estimate.
MANUAL_LOOKUP_ESTIMATE_SECONDS = {
    # 3 min: ~30s to run a search on arXiv/Google Scholar, ~90s scanning ~6
    # result titles/abstract snippets to judge relevance, ~60s taking a
    # closer look at the 1-2 best candidates to confirm they're relevant —
    # NOT reading any paper in full.
    Intent.PUBLICATION_SEARCH: 180,
    # 4 min: ~30s to run a search on grants.gov/NSF's award search, ~150s
    # scanning ~5 opportunity summaries (agency, eligibility, deadline —
    # denser than a paper abstract, so slower per item), ~60s checking
    # eligibility/fit on the top 1-2 candidates — NOT reading full award
    # descriptions or solicitation text.
    Intent.FUNDING_LOOKUP: 240,
    # 3.5 min: ~60s to open the real 66-page ASU IRB procedures PDF and use
    # its table of contents or Ctrl+F to locate the relevant section, ~150s
    # reading that specific section (a page or two) carefully — NOT reading
    # the entire 66-page document.
    Intent.IRB_POLICY: 210,
}

# 3 questions per intent, phrased the way a researcher would plausibly ask them,
# chosen to be answerable from what's actually in data/raw/ right now.
TEST_QUESTIONS = [
    (Intent.PUBLICATION_SEARCH, "What have recent papers found about retrieval-augmented generation for question answering?"),
    (Intent.PUBLICATION_SEARCH, "What approaches have been studied for clinical NLP on electronic health records?"),
    (Intent.PUBLICATION_SEARCH, "Are there papers evaluating large language model hallucination detection methods?"),
    (Intent.FUNDING_LOOKUP, "What NSF-funded projects involve artificial intelligence research?"),
    (Intent.FUNDING_LOOKUP, "Are there any grants or awards supporting machine learning research?"),
    (Intent.FUNDING_LOOKUP, "What funding opportunities exist for clinical NLP or healthcare AI research?"),
    (Intent.IRB_POLICY, "What does informed consent require for human research subjects?"),
    (Intent.IRB_POLICY, "What are the requirements for expedited IRB review?"),
    (Intent.IRB_POLICY, "Does secondary data analysis require IRB approval?"),
]


def run_eval() -> list[dict]:
    client = Groq()
    index, metadata, embed_model = load_retrieval_backend()

    rows = []
    for intent, question in TEST_QUESTIONS:
        start = time.perf_counter()
        result = answer_question(question, client=client, index=index, metadata=metadata, embed_model=embed_model)
        elapsed = time.perf_counter() - start

        row = {
            "intent": intent.value,
            "question": question,
            "routed_ok": result["intent"] == intent.value,
            "routed_intent": result["intent"],
            "rag_seconds": elapsed,
            "manual_estimate_seconds": MANUAL_LOOKUP_ESTIMATE_SECONDS[intent],
            "num_sources": len(result["retrieved_chunks"]),
        }
        rows.append(row)
        print(f"[{intent.value:<18}] {elapsed:6.2f}s (RAG)  vs  {row['manual_estimate_seconds']:>4}s (manual est.)  — {question}")

    return rows


def write_report(rows: list[dict], out_path: Path = RESULTS_PATH) -> Path:
    rag_times = [r["rag_seconds"] for r in rows]
    manual_times = [r["manual_estimate_seconds"] for r in rows]
    total_rag = sum(rag_times)
    total_manual = sum(manual_times)
    pct_improvement = 100 * (total_manual - total_rag) / total_manual

    lines = [
        "# Phase 4 Latency Evaluation",
        "",
        "Generated by `eval/measure_latency.py` against the live FAISS index and real Groq API calls — not a synthetic benchmark.",
        "",
        "## Honesty note on methodology",
        "",
        "The **RAG pipeline** column is a real measurement: each question below was sent through the "
        "actual router -> retrieve -> generate chain (`chains/rag_chain.answer_question` — the same "
        "function `api/app.py`'s `POST /query` calls), timed end-to-end with `time.perf_counter()`, "
        "against the live FAISS index (713 chunks) and a real Groq API call.",
        "",
        "The **manual lookup (estimate)** column is **NOT measured**. No human-timing study backs it. "
        "It is a single reasoned estimate per intent (see `MANUAL_LOOKUP_ESTIMATE_SECONDS` in "
        "`eval/measure_latency.py`), modeling a realistic *scan-and-identify* task for that source type "
        "in this project's own corpus: locating the relevant section of the real 66-page ASU IRB PDF via "
        "its table of contents/Ctrl+F and reading that section, scanning arXiv/Scholar abstracts to spot "
        "the relevant paper(s), or scanning grants.gov/NSF opportunity summaries to judge relevance — "
        "**not reading any source in full**. Treat every percentage below as illustrative of the right "
        "order of magnitude, not a rigorous, citable result.",
        "",
        "**Note on this estimate's history**: an earlier version of this baseline modeled full reading "
        "(skimming abstracts *and* reading 1-2 papers cover to cover, reading through entire grants.gov/NSF "
        "listings, reading an entire IRB policy section end to end) and landed at ~8-12 minutes/question. "
        "That was judged too generous — a researcher doing a quick lookup scans for relevance, they don't "
        "read everything — so the numbers below were revised down to the more conservative scan-and-identify "
        "estimates. They are still estimates, just more defensible ones; see Limitations below.",
        "",
        "## Results",
        "",
        "| Intent | Question | Routed correctly | Sources retrieved | RAG pipeline (s) | Manual estimate (s) |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        q_display = r["question"] if len(r["question"]) <= 75 else r["question"][:72] + "..."
        lines.append(
            f"| {r['intent']} | {q_display} | {'yes' if r['routed_ok'] else 'NO — routed ' + r['routed_intent']} "
            f"| {r['num_sources']} | {r['rag_seconds']:.2f} | {r['manual_estimate_seconds']} |"
        )

    lines += [
        "",
        "## Summary",
        "",
        f"- Questions evaluated: {len(rows)}",
        f"- Total RAG pipeline time: {total_rag:.1f}s (mean {statistics.mean(rag_times):.2f}s/question)",
        f"- Total manual-lookup estimate: {total_manual}s (mean {statistics.mean(manual_times):.1f}s/question)",
        f"- **Estimated improvement: {pct_improvement:.1f}% faster** ({total_manual}s manual estimate -> {total_rag:.1f}s measured RAG, across {len(rows)} questions)",
        "",
        "## Limitations",
        "",
        "**Read this before citing the percentage above anywhere.** Every number in the \"manual estimate\" "
        "column, and therefore the improvement percentage, rests on judgment calls, not measurement:",
        "",
        "- **No real human timing study**: the manual-lookup baseline is a reasoned estimate per intent, "
        "not measured, and not personalized to any individual's search speed or domain familiarity. "
        "Nobody was actually timed finding these answers by hand.",
        "- **The estimate was already revised once to be more conservative** (see the methodology note "
        "above) — from a full-reading model (~8-12 min/question) down to a scan-and-identify model "
        "(3-4 min/question). That revision made it more defensible, but it is still a guess, not a "
        "second, more-trustworthy measurement.",
        "- **Sample size**: 9 questions (3 per intent) — enough to sanity-check the pipeline isn't "
        "pathologically slow, nowhere near enough for a statistically robust claim.",
        "- **Live network variance**: RAG pipeline times include a real Groq API round-trip and will vary "
        "run to run with Groq's load and rate limiting — re-running this script will not reproduce "
        "identical numbers, only a similar order of magnitude.",
        "- **One estimate per intent, not per question**: some questions are genuinely harder to look up "
        "by hand than others within the same intent; this baseline doesn't capture that variation.",
        "",
    ]

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    results = run_eval()
    report_path = write_report(results)

    total_rag_time = sum(r["rag_seconds"] for r in results)
    total_manual_time = sum(r["manual_estimate_seconds"] for r in results)
    improvement_pct = 100 * (total_manual_time - total_rag_time) / total_manual_time

    print(f"\nWrote report to {report_path}")
    print(
        f"Total: {total_rag_time:.1f}s (RAG, measured) vs {total_manual_time}s (manual, ESTIMATED) "
        f"-> {improvement_pct:.1f}% faster (see Limitations in the report before citing this number)"
    )
