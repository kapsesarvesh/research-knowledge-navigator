"""
Embed chunks and build a FAISS index.

Design decision: why all-MiniLM-L6-v2 for embeddings?
  - It's free, runs entirely locally on CPU (no API calls, no GPU required),
    and is small (~80MB, 6 layers) so batch-embedding thousands of chunks on
    a laptop is fast (order of ms per chunk on CPU).
  - It's a strong quality/speed tradeoff for general semantic-similarity
    search — it's the most widely validated "default" sentence-transformers
    model for exactly this kind of dense-retrieval RAG use case, well ahead
    of e.g. raw BERT-base pooled embeddings, at a fraction of the compute
    cost of larger embedding models (e5-large, bge-large, etc.), which
    would be overkill for a personal/small-lab research assistant corpus.
  - Its main limitation is a 256 wordpiece max_seq_length: text beyond that
    is silently truncated before embedding. ingestion/chunk.py measures
    chunk size with this model's own tokenizer and targets ~200 tokens with
    a hard validation step precisely so nothing reaching this script can
    hit that ceiling; see that module's docstring for the full reasoning.

Design decision: FAISS IndexFlatIP (exact search) over IVF/HNSW (approximate).
  - IndexFlat does brute-force exact nearest-neighbor search. That's O(n)
    per query, which sounds bad, but for a corpus of thousands to low tens
    of thousands of chunks (papers' abstracts + funding synopses + IRB
    policy sections — this is not web-scale data) a flat index search still
    takes single-digit milliseconds on CPU. Approximate indexes (IVF,
    HNSW) trade recall for speed, and that trade only starts paying off
    past roughly 100k-1M+ vectors. Introducing that complexity (choosing
    nlist/nprobe or M/efConstruction, retraining as the corpus grows) has
    no upside at this scale and a real downside: exact search is always at
    least as accurate, so we default to it and would only revisit this if
    the corpus grows far larger than a single research group's papers,
    funding opportunities, and policy documents.
  - IP (inner product) instead of L2: sentence-transformers embeddings are
    L2-normalized here before indexing, so inner product is exactly cosine
    similarity. Cosine similarity is the standard/expected similarity
    measure for sentence-transformer embeddings (it's what the model was
    effectively trained/evaluated with), which is why we normalize + use IP
    rather than raw L2 distance on unnormalized vectors.

Output: data/processed/faiss_index/index.faiss (the vector index) and
data/processed/faiss_index/chunk_metadata.json (row i -> full chunk record,
i.e. the mapping FAISS itself doesn't store) so a search hit can be resolved
back to its source document, title, and provenance.
"""

import argparse
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parents[1]
CHUNKS_PATH = BASE_DIR / "data" / "processed" / "chunks.jsonl"
INDEX_DIR = BASE_DIR / "data" / "processed" / "faiss_index"
INDEX_PATH = INDEX_DIR / "index.faiss"
METADATA_PATH = INDEX_DIR / "chunk_metadata.json"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


def load_chunks(chunks_path: Path = CHUNKS_PATH) -> list[dict]:
    if not chunks_path.exists():
        raise FileNotFoundError(f"{chunks_path} not found — run ingestion/chunk.py first.")
    with chunks_path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_index(chunks: list[dict], model_name: str = EMBEDDING_MODEL_NAME) -> tuple[faiss.Index, SentenceTransformer]:
    model = SentenceTransformer(model_name)
    texts = [c["chunk_text"] for c in chunks]

    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,  # L2-normalize so inner product == cosine similarity
    ).astype(np.float32)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index, model


def save_index(index: faiss.Index, chunks: list[dict]) -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    METADATA_PATH.write_text(json.dumps(chunks, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Embed data/processed/chunks.jsonl and build a FAISS index.")
    parser.add_argument("--model", default=EMBEDDING_MODEL_NAME)
    args = parser.parse_args()

    chunks = load_chunks()
    if not chunks:
        print(f"No chunks found in {CHUNKS_PATH}. Run ingestion/chunk.py first.")
        raise SystemExit(1)

    print(f"Embedding {len(chunks)} chunks with {args.model} ...")
    index, _ = build_index(chunks, args.model)
    save_index(index, chunks)

    print(f"Saved FAISS index ({index.ntotal} vectors, dim={index.d}) to {INDEX_PATH}")
    print(f"Saved chunk metadata to {METADATA_PATH}")
    print("\nSanity check next: python embeddings/query_index.py \"your test question\"")
