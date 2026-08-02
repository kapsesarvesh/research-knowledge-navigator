"""
arXiv API client.

Design decision: why arXiv's own API instead of scraping or a paid
literature-search API (Semantic Scholar with a key, etc.)?
  - arXiv's API is free, unauthenticated, and has stable rate limits
    (~1 request per 3 seconds, handled for us by the `arxiv` package).
  - It gives us structured metadata (title, authors, categories, dates) for
    free, which we want to keep as retrieval-time metadata/filters even
    though only the title+abstract text gets embedded in Phase 1.

We only ingest title + abstract here, not the full PDF text. Reasons:
  - The abstract is usually sufficient signal for "is this paper relevant to
    my question" style retrieval, which is the main use case for a research
    assistant doing paper discovery.
  - Downloading and OCR/parsing full PDFs for every arXiv hit is expensive
    and noisy (references, figure captions, OCR errors). If full-text
    retrieval is needed later, extend this script to download `pdf_url` and
    run it through the same PDF parsing path as load_policy_pdfs.py.
"""

import argparse
import json
import re
from pathlib import Path

import arxiv

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "papers"


def _safe_filename(entry_id: str) -> str:
    """arXiv entry_id is a full URL like .../abs/2401.12345v2 — turn it into a safe filename."""
    tail = entry_id.rstrip("/").rsplit("/", 1)[-1]
    return re.sub(r"[^A-Za-z0-9._-]", "_", tail)


def fetch_papers(query: str, max_results: int = 50, categories: list[str] | None = None) -> list[dict]:
    """Search arXiv and save one normalized JSON record per paper to data/raw/papers/.

    Each record carries a `text` field (title + abstract) — this is the field
    that ingestion/chunk.py will split and embeddings/build_index.py will embed.
    Everything else is kept as provenance/metadata for citations and filtering.
    """
    full_query = query
    if categories:
        cat_filter = " OR ".join(f"cat:{c}" for c in categories)
        full_query = f"({query}) AND ({cat_filter})"

    search = arxiv.Search(
        query=full_query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate,
    )

    client = arxiv.Client()
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    for result in client.results(search):
        title = result.title.strip()
        abstract = result.summary.strip()
        record = {
            "source_type": "paper",
            "id": result.entry_id,
            "entry_id": result.entry_id,
            "title": title,
            "authors": [a.name for a in result.authors],
            "categories": result.categories,
            "published": result.published.isoformat() if result.published else None,
            "updated": result.updated.isoformat() if result.updated else None,
            "pdf_url": result.pdf_url,
            "abstract": abstract,
            "text": f"{title}\n\n{abstract}",
        }
        records.append(record)

        out_path = RAW_DIR / f"{_safe_filename(result.entry_id)}.json"
        out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch papers from the arXiv API into data/raw/papers/.")
    parser.add_argument("query", help='Free-text query, e.g. "IRB informed consent AI research"')
    parser.add_argument("--max-results", type=int, default=50)
    parser.add_argument(
        "--categories",
        nargs="*",
        default=None,
        help="Optional arXiv category filter, e.g. --categories cs.CL cs.AI",
    )
    args = parser.parse_args()

    saved = fetch_papers(args.query, args.max_results, args.categories)
    print(f"Saved {len(saved)} papers to {RAW_DIR}")
