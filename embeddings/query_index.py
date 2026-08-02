"""
Manual sanity-check tool: query the raw FAISS index directly, with no LLM in
the loop. This is the "run a few manual queries against the raw index before
any LLM is involved" step from the Phase 1 plan — it lets us validate that
retrieval itself is sane (right documents, sensible similarity scores,
reasonable chunk boundaries) before adding a generation step on top, which
would otherwise make retrieval bugs harder to isolate from generation bugs.

Usage:
    python embeddings/query_index.py "what counts as minimal risk under 45 CFR 46?"
    python embeddings/query_index.py                      # interactive REPL loop
"""

import argparse
import json
import sys
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

# Retrieved chunk text can contain arbitrary Unicode (bullets, smart quotes, etc. are
# common in real funding-opportunity and policy text). Windows' default console encoding
# (cp1252) can't represent a lot of that and would otherwise crash this print-heavy CLI
# tool on real-world data.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Sibling import when run directly (`python embeddings/query_index.py` puts this
# file's own directory on sys.path); qualified import when imported as a module
# from elsewhere (e.g. chains/rag_chain.py, which puts the project root on
# sys.path instead) — this file needs to work both ways.
try:
    from embeddings.build_index import EMBEDDING_MODEL_NAME, INDEX_PATH, METADATA_PATH
except ImportError:
    from build_index import EMBEDDING_MODEL_NAME, INDEX_PATH, METADATA_PATH


def load_index_and_metadata() -> tuple[faiss.Index, list[dict]]:
    if not INDEX_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError(f"Index not found at {INDEX_PATH} — run embeddings/build_index.py first.")
    index = faiss.read_index(str(INDEX_PATH))
    metadata = json.loads(Path(METADATA_PATH).read_text(encoding="utf-8"))
    return index, metadata


def search(query: str, index: faiss.Index, metadata: list[dict], model: SentenceTransformer, top_k: int = 5) -> list[dict]:
    query_vec = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    scores, indices = index.search(query_vec, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        chunk = metadata[idx]
        results.append({"score": float(score), **chunk})
    return results


def print_results(results: list[dict]) -> None:
    for rank, r in enumerate(results, start=1):
        snippet = r["chunk_text"][:300].replace("\n", " ")
        print(f"\n[{rank}] score={r['score']:.4f}  ({r['source_type']}) {r['title']}")
        print(f"    {snippet}...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Manually query the FAISS index (no LLM involved).")
    parser.add_argument("query", nargs="?", default=None, help="If omitted, starts an interactive REPL loop.")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    index, metadata = load_index_and_metadata()
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    print(f"Loaded index with {index.ntotal} chunks.")

    if args.query:
        print_results(search(args.query, index, metadata, model, args.top_k))
    else:
        print("Interactive sanity-check mode. Empty input to quit.")
        while True:
            try:
                q = input("\nquery> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q:
                break
            print_results(search(q, index, metadata, model, args.top_k))
