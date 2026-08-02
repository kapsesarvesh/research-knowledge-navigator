"""
Chunking: turns raw source JSON (papers / funding / policies) into a single
common schema of overlapping text chunks, ready for embedding.

Design decision: RecursiveCharacterTextSplitter (LangChain).
  It tries a prioritized list of separators — "\n\n", then "\n", then ". ",
  then " ", then "" — falling back to a coarser split only when a finer one
  can't hit the target size. In practice that means it breaks on paragraph
  boundaries when it can, sentence boundaries when it can't, and only cuts
  mid-sentence as a last resort. That matters for embedding quality: a chunk
  that ends mid-sentence produces a noisier embedding than one that ends on
  a natural semantic boundary, since the embedding model is trained on
  coherent text spans, not arbitrary substrings. This is why we don't use a
  naive fixed-width character splitter.

Design decision: measure chunk size with the embedding model's *own*
tokenizer, not an approximate proxy.
  An earlier version of this module counted tokens with tiktoken
  (OpenAI's BPE tokenizer, used only as a local, offline counter — no API
  calls) and targeted 500 tokens. That was a real bug: tiktoken's token
  boundaries don't match all-MiniLM-L6-v2's wordpiece tokenizer, and
  MiniLM has a hard max_seq_length of 256 wordpiece tokens — anything
  beyond that is silently truncated by sentence-transformers before
  embedding, with no error. A "500-tiktoken-token" chunk could easily be
  300+ real wordpiece tokens, well past the ceiling: the full chunk text
  is still stored and still reaches the LLM as context, but its *retrieval*
  similarity score would only reflect roughly its first half, silently.
  Fix: load the actual tokenizer MiniLM uses
  (`sentence-transformers/all-MiniLM-L6-v2`, via `transformers.AutoTokenizer`
  — this only downloads small tokenizer/vocab files, not model weights) and
  use it as the splitter's length function. This measures exactly what the
  model will see, so there's no proxy-tokenizer mismatch left to reason
  about.

Design decision: target ~200 tokens per chunk, not 256.
  256 is MiniLM's hard ceiling *including* the special tokens ([CLS] at the
  start, [SEP] at the end) it adds automatically when encoding — so the
  real budget for chunk content is 254 tokens, not 256. Targeting 200
  leaves ~54 tokens of headroom on top of that, which comfortably absorbs:
  the splitter's overlap tail sometimes landing a few tokens over target
  when merging text at a separator boundary, and any small counting
  differences at chunk edges. The overlap (30 tokens, ~15%) is scaled down
  proportionally from the same ratio as before, so consecutive chunks still
  share enough context to avoid losing meaning right at a chunk boundary.

Design decision: validate every chunk against the model's real limit before
writing anything to disk, and fail loudly (non-zero exit) if any chunk is
still over budget.
  This is the actual guarantee against silent truncation: rather than
  trusting the splitter's target size, every chunk's real MiniLM token
  count (content tokens + the 2 special tokens) is checked after splitting.
  If anything still exceeds 256 — which shouldn't happen given the 200
  target, but chunk.py should never again let that assumption go
  unverified — the run aborts before chunks.jsonl is written, with the
  offending chunk ids and counts printed, so build_index.py can never
  silently embed a truncated chunk again.
"""

import argparse
import json
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_MAX_SEQ_LENGTH = 256  # all-MiniLM-L6-v2's hard ceiling, INCLUDING special tokens
SPECIAL_TOKENS_OVERHEAD = 2  # BERT-style tokenizer adds [CLS] ... [SEP]

CHUNK_SIZE_TOKENS = 200
CHUNK_OVERLAP_TOKENS = 30

_tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_NAME)
# The splitter measures whole (pre-split) documents before it ever cuts them, which routinely
# exceeds the tokenizer's own unrelated model_max_length (512, a BERT positional-embedding
# limit) and triggers a spurious "sequence too long" warning. We're only ever counting tokens
# here, never feeding raw text to the model, so disable that check rather than have it fire on
# every document.
_tokenizer.model_max_length = int(1e9)


def _token_len(text: str) -> int:
    """Content-only token count (no [CLS]/[SEP]) — matches what the splitter should budget for."""
    return len(_tokenizer.encode(text, add_special_tokens=False))


def make_splitter(chunk_size: int = CHUNK_SIZE_TOKENS, chunk_overlap: int = CHUNK_OVERLAP_TOKENS) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=_token_len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def normalize_record(raw: dict) -> dict:
    """All three raw schemas (paper/funding/policy) already carry a `text` field
    (see fetch_papers.py, fetch_funding.py, load_policy_pdfs.py) — everything
    else is carried through as provenance metadata for citations."""
    metadata = {k: v for k, v in raw.items() if k not in ("text",)}
    return {
        "id": raw.get("id"),
        "source_type": raw.get("source_type"),
        "title": raw.get("title"),
        "text": raw.get("text", ""),
        "metadata": metadata,
    }


def load_raw_records(raw_dir: Path = RAW_DIR) -> list[dict]:
    records = []
    for subdir in ("papers", "funding", "policies"):
        for json_path in sorted((raw_dir / subdir).glob("*.json")):
            raw = json.loads(json_path.read_text(encoding="utf-8"))
            records.append(normalize_record(raw))
    return records


def chunk_records(records: list[dict], chunk_size: int = CHUNK_SIZE_TOKENS, chunk_overlap: int = CHUNK_OVERLAP_TOKENS) -> list[dict]:
    splitter = make_splitter(chunk_size, chunk_overlap)
    chunks = []
    for record in records:
        text = record["text"].strip()
        if not text:
            continue
        for i, chunk_text in enumerate(splitter.split_text(text)):
            chunks.append(
                {
                    "chunk_id": f"{record['id']}::chunk_{i}",
                    "source_id": record["id"],
                    "source_type": record["source_type"],
                    "title": record["title"],
                    "chunk_index": i,
                    "n_tokens": _token_len(chunk_text),
                    "chunk_text": chunk_text,
                    "metadata": record["metadata"],
                }
            )
    return chunks


def validate_chunk_sizes(chunks: list[dict], max_seq_length: int = MODEL_MAX_SEQ_LENGTH) -> None:
    """Hard gate: abort (non-zero exit) if any chunk would still get truncated by
    the embedding model. This is the check that makes truncation an immediate,
    visible failure instead of a silent retrieval-quality bug — it must run
    before save_chunks() so a bad chunks.jsonl is never written."""
    content_budget = max_seq_length - SPECIAL_TOKENS_OVERHEAD
    violations = [c for c in chunks if c["n_tokens"] > content_budget]
    if violations:
        print(
            f"ERROR: {len(violations)}/{len(chunks)} chunks exceed the model's real "
            f"capacity ({content_budget} content tokens + {SPECIAL_TOKENS_OVERHEAD} special "
            f"tokens = {max_seq_length} max). These would be SILENTLY TRUNCATED by "
            "all-MiniLM-L6-v2 at embedding time. Aborting before writing chunks.jsonl.\n"
        )
        for c in violations[:20]:
            print(f"  {c['chunk_id']}: {c['n_tokens']} tokens (budget: {content_budget})")
        if len(violations) > 20:
            print(f"  ... and {len(violations) - 20} more")
        print("\nFix: lower --chunk-size (currently targets {} tokens) and re-run.".format(CHUNK_SIZE_TOKENS))
        raise SystemExit(1)


def save_chunks(chunks: list[dict], out_path: Path = CHUNKS_PATH) -> None:
    """JSON Lines: one chunk per line. Chosen over a single JSON array so the
    file can be streamed/appended without loading the whole corpus into memory —
    the same property build_index.py relies on when embedding in batches."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chunk all raw source documents into data/processed/chunks.jsonl.")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE_TOKENS, help="Target chunk size in tokens")
    parser.add_argument("--chunk-overlap", type=int, default=CHUNK_OVERLAP_TOKENS, help="Overlap between chunks in tokens")
    args = parser.parse_args()

    records = load_raw_records()
    if not records:
        print(f"No raw records found under {RAW_DIR}. Run the fetch_*.py / load_policy_pdfs.py scripts first.")
        raise SystemExit(1)

    chunks = chunk_records(records, args.chunk_size, args.chunk_overlap)
    validate_chunk_sizes(chunks)
    save_chunks(chunks)

    token_counts = [c["n_tokens"] for c in chunks]
    print(f"Chunked {len(records)} documents into {len(chunks)} chunks -> {CHUNKS_PATH}")
    print(f"Chunk token count: min={min(token_counts)}, max={max(token_counts)}, avg={sum(token_counts)/len(token_counts):.1f}")
    print(f"All chunks verified within the {MODEL_MAX_SEQ_LENGTH}-token model limit (content + special tokens).")
