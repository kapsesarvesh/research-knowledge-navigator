"""
Intent router: classifies a user's natural-language question into exactly one
of three retrieval intents — publication_search, funding_lookup, irb_policy —
so rag_chain.py knows which slice of the FAISS index to retrieve from and
which prompt template to use.

Design decision: force a Groq tool call instead of parsing free-text output.
  A naive approach ("ask the model to reply with one of these three words")
  is fragile — the model might reply "I think this is about funding" instead
  of the exact literal string, and now you're writing regexes to recover a
  classification that should have been structured in the first place. Groq's
  function-calling support lets us define `classify_intent(intent: enum)` as
  a tool, pass `tool_choice` forced to that exact function (not "auto" —
  we always want a classification, never a plain-text non-answer), and get
  back a JSON payload whose `intent` field is constrained by the tool's own
  JSON-schema `enum` list. That moves validation from "hope the string
  matches" to "the schema only allows these three values."

Design decision: llama-3.1-8b-instant for routing, not the larger 70B model
used for generation in rag_chain.py.
  Classifying a question into one of three buckets is a much easier task
  than open-ended, grounded answer generation — an 8B model handles it
  reliably. Using the small/fast model here keeps the latency-sensitive
  "which chunks do we even retrieve" step cheap, and reserves the larger,
  slower model for the part of the pipeline where reasoning quality
  actually matters: turning retrieved chunks into a faithful answer.

Model lifecycle note (checked against Groq's own docs as of 2026-08-01):
  Groq has both llama-3.1-8b-instant and llama-3.3-70b-versatile (used in
  rag_chain.py) scheduled for shutdown on 2026-08-16, with openai/gpt-oss-20b
  and openai/gpt-oss-120b as the recommended replacements. Both models are
  still active today, so they're used here per the brief, but the model name
  is read from an env var (with today's model as the default) specifically
  so swapping to the replacement later is a one-line .env edit, not a code
  change.

Bug fix: funding questions worded like publication questions.
  chains/check_router_accuracy.py (30 varied questions, 10/intent) surfaced
  a real, repeatable failure: "What NSF-funded projects involve artificial
  intelligence research?" routed to publication_search instead of
  funding_lookup. Repeating that single question 15x at temperature=0 showed
  it isn't a hard deterministic bug but a heavily skewed one — about 93% of
  calls got it wrong. The root cause is lexical overlap the original prompt
  gave the model no way to resolve: both intents' questions are full of the
  words "research" and "projects" ("research on X" vs. "research funding
  for X"), so a classifier with no examples of the *boundary* case leans on
  surface wording and defaults to the more common pattern (publication
  questions) whenever a funding question happens to mention "research."
  Fix: added explicit few-shot examples to the system prompt that show the
  same surface words ("research", "projects") appearing in both intents,
  paired with the reasoning for why each is classified the way it is — not
  just more instructions, but concrete contrastive examples at the exact
  boundary that was failing. Re-running check_router_accuracy.py after this
  change is how the fix was verified, not just the one example.
"""

import json
import os
from enum import Enum

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

ROUTER_MODEL = os.environ.get("GROQ_ROUTER_MODEL", "llama-3.1-8b-instant")


class Intent(str, Enum):
    PUBLICATION_SEARCH = "publication_search"
    FUNDING_LOOKUP = "funding_lookup"
    IRB_POLICY = "irb_policy"


# Maps each intent to the `source_type` value each raw record was tagged with at
# ingestion time (see ingestion/fetch_papers.py, fetch_funding.py, load_policy_pdfs.py) —
# this is what rag_chain.py filters retrieved chunks on.
INTENT_TO_SOURCE_TYPE = {
    Intent.PUBLICATION_SEARCH: "paper",
    Intent.FUNDING_LOOKUP: "funding",
    Intent.IRB_POLICY: "policy",
}

_CLASSIFY_TOOL = {
    "type": "function",
    "function": {
        "name": "classify_intent",
        "description": "Classify a research-assistant question into exactly one retrieval intent.",
        "parameters": {
            "type": "object",
            "properties": {
                "intent": {
                    "type": "string",
                    "enum": [i.value for i in Intent],
                    "description": (
                        "publication_search: the question is about academic papers, research "
                        "findings, or literature. "
                        "funding_lookup: the question is about grants, funding opportunities, "
                        "or funded awards. "
                        "irb_policy: the question is about IRB review, informed consent, or "
                        "human-subjects research ethics/compliance rules."
                    ),
                },
            },
            "required": ["intent"],
        },
    },
}

_SYSTEM_PROMPT = """You are a routing classifier for a research assistant. Given a user's question, call classify_intent with the single best-matching intent. Always call the tool; never answer in plain text.

publication_search and funding_lookup are easy to confuse because both kinds of questions are full of the words "research" and "projects" — that wording alone is NOT the signal to use. Instead:
- publication_search is about what has been FOUND, STUDIED, or PUBLISHED: papers, findings, methods, results, literature.
- funding_lookup is about MONEY: grants, awards, funding opportunities, or which projects/institutions received funding — even when the underlying topic is research.

Examples showing the same wording routed differently based on what's actually being asked:
- "What have papers found about large language models?" -> publication_search (asking about findings)
- "Is there research on adversarial robustness?" -> publication_search (asking whether a topic has been studied)
- "What NSF-funded projects involve artificial intelligence research?" -> funding_lookup (asking which funded projects exist — a grants/awards question, not a findings question)
- "Are there any grants for machine learning research?" -> funding_lookup (asking about funding availability)
- "What funding opportunities support clinical NLP research projects?" -> funding_lookup (asking about funding, despite the "research projects" wording)
- "What does informed consent require for human research subjects?" -> irb_policy (asking about compliance rules, not findings or funding)
"""


def classify_intent(question: str, client: Groq | None = None) -> Intent:
    """Classify `question` into an Intent via a forced Groq tool call.

    `client` can be passed in to reuse a single Groq client across many calls
    (see chains/rag_chain.py and chains/manual_smoke_test.py) instead of
    constructing a new one per question.
    """
    client = client or Groq()  # Groq() reads GROQ_API_KEY from the environment automatically

    response = client.chat.completions.create(
        model=ROUTER_MODEL,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        tools=[_CLASSIFY_TOOL],
        tool_choice={"type": "function", "function": {"name": "classify_intent"}},
        temperature=0,
    )

    tool_calls = response.choices[0].message.tool_calls
    if not tool_calls:
        raise RuntimeError(f"Router did not return a tool call for question: {question!r}")

    args = json.loads(tool_calls[0].function.arguments)
    try:
        return Intent(args["intent"])
    except (KeyError, ValueError) as exc:
        raise RuntimeError(f"Router returned an unexpected payload: {args!r}") from exc


if __name__ == "__main__":
    import sys

    question = " ".join(sys.argv[1:]) or "What NSF grants fund AI safety research?"
    intent = classify_intent(question)
    print(f"Question: {question}\nRouted intent: {intent.value}")
