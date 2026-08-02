"""
Retrieve-then-generate chain: routes a question to an intent, retrieves the
matching chunks from the FAISS index built in Phase 1, injects them into that
intent's prompt template, and calls Groq for the final grounded answer.

Design decision: one shared FAISS index + client-side source_type filter,
rather than three separate per-intent indexes.
  embeddings/build_index.py already embeds every chunk (paper/funding/policy)
  into a single FAISS IndexFlatIP. Rather than rebuilding Phase 1 into three
  indexes, retrieval here over-fetches (top_k * OVERFETCH_FACTOR) from the
  single index, then filters client-side to the intent's source_type and
  takes the first top_k matches. At this corpus scale, IndexFlatIP is exact
  brute-force search anyway (see build_index.py's docstring), so an
  over-fetch is a cheap constant-factor cost, not a new complexity class —
  and it means Phase 1's index/metadata artifacts don't have to change to
  support Phase 2's routing.

Design decision: system message = grounding instructions + context,
user message = the actual question.
  This mirrors normal chat-completion structure (system sets behavior and
  provides reference material, user asks the actual thing) rather than
  concatenating everything into one big user turn — it keeps the
  intent-specific grounding rules (in chains/prompts/*.txt) separate from
  the question, which also makes each part easier to eyeball independently
  when debugging (see chains/manual_smoke_test.py).

Model lifecycle note: see chains/router.py's docstring — llama-3.3-70b-versatile
is scheduled for Groq shutdown on 2026-08-16 (replacement: openai/gpt-oss-120b).
The generation model name is env-overridable for the same reason the router
model is.
"""

import os
import sys
from pathlib import Path

# Needed so `from embeddings...` resolves regardless of how this file is invoked
# (direct script execution only puts this file's own directory on sys.path).
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

from chains.router import INTENT_TO_SOURCE_TYPE, Intent, classify_intent
from embeddings.build_index import EMBEDDING_MODEL_NAME
from embeddings.query_index import load_index_and_metadata

load_dotenv()

GENERATION_MODEL = os.environ.get("GROQ_GENERATION_MODEL", "llama-3.3-70b-versatile")

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
_TEMPLATE_FILENAMES = {
    Intent.PUBLICATION_SEARCH: "publication_search.txt",
    Intent.FUNDING_LOOKUP: "funding_lookup.txt",
    Intent.IRB_POLICY: "irb_policy.txt",
}

TOP_K = 5
OVERFETCH_FACTOR = 5  # how many extra candidates to pull before filtering by source_type


def load_retrieval_backend():
    """Load the FAISS index, its chunk metadata, and the embedding model once,
    so a caller running many questions (e.g. the smoke test) doesn't reload
    ~80MB of model weights per question."""
    index, metadata = load_index_and_metadata()
    embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return index, metadata, embed_model


def retrieve(question: str, intent: Intent, index, metadata: list[dict], embed_model: SentenceTransformer, top_k: int = TOP_K) -> list[dict]:
    """Embed the question, search the shared index, and keep only chunks whose
    source_type matches the routed intent (see module docstring)."""
    source_type = INTENT_TO_SOURCE_TYPE[intent]
    query_vec = embed_model.encode([question], convert_to_numpy=True, normalize_embeddings=True)

    fetch_n = min(index.ntotal, top_k * OVERFETCH_FACTOR)
    scores, indices = index.search(query_vec, fetch_n)

    hits = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        chunk = metadata[idx]
        if chunk["source_type"] != source_type:
            continue
        hits.append({"score": float(score), **chunk})
        if len(hits) >= top_k:
            break
    return hits


def build_context(hits: list[dict]) -> str:
    if not hits:
        return "(no matching documents were retrieved)"
    return "\n\n---\n\n".join(f"[{h['title']}]\n{h['chunk_text']}" for h in hits)


def load_prompt_template(intent: Intent) -> str:
    path = PROMPTS_DIR / _TEMPLATE_FILENAMES[intent]
    return path.read_text(encoding="utf-8")


def generate_answer(question: str, intent: Intent, hits: list[dict], client: Groq | None = None) -> str:
    client = client or Groq()
    system_prompt = load_prompt_template(intent).format(context=build_context(hits))

    response = client.chat.completions.create(
        model=GENERATION_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        temperature=0.2,  # low but non-zero: grounded answers should be consistent, not robotic
    )
    return response.choices[0].message.content


def answer_question(
    question: str,
    top_k: int = TOP_K,
    client: Groq | None = None,
    index=None,
    metadata: list[dict] | None = None,
    embed_model: SentenceTransformer | None = None,
) -> dict:
    """Full router -> retrieve -> generate pipeline for one question.

    `index`/`metadata`/`embed_model`/`client` can be preloaded and passed in
    (see load_retrieval_backend()) to avoid reloading them per question.
    """
    client = client or Groq()
    if index is None or metadata is None or embed_model is None:
        index, metadata, embed_model = load_retrieval_backend()

    intent = classify_intent(question, client=client)
    hits = retrieve(question, intent, index, metadata, embed_model, top_k=top_k)
    answer = generate_answer(question, intent, hits, client=client)

    return {
        "question": question,
        "intent": intent.value,
        "retrieved_chunks": hits,
        "answer": answer,
    }


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What NSF grants fund AI safety research?"
    result = answer_question(question)
    print(f"Question: {result['question']}")
    print(f"Routed intent: {result['intent']}")
    print(f"Retrieved {len(result['retrieved_chunks'])} chunk(s)")
    print(f"\nAnswer:\n{result['answer']}")
