"""
PDF loader for IRB / institutional policy documents.

Unlike papers and funding, IRB policies have no public API — they're PDFs
the user drops into data/raw/policies/ (institutional IRB handbooks, consent
templates, federal Common Rule guidance PDFs, etc.). This script's only job
is local text extraction.

Design decision: pypdf over pdfplumber/PyMuPDF.
  - pypdf is pure-Python, MIT-licensed, and has no compiled/system
    dependencies to install — appropriate for a "free/open-source, keep it
    simple" stack. pdfplumber/PyMuPDF extract tables and layout more
    faithfully, but IRB policy PDFs are prose-heavy, not table-heavy, so the
    extra fidelity isn't worth the extra dependency weight here.
  - If a given PDF is a scanned image with no text layer, pypdf will return
    empty/near-empty text for it. This script does not OCR — it flags such
    files with a warning so the user notices and can re-scan/OCR them
    upstream rather than silently indexing empty content.

Design decision: keep whole-document text as one record rather than
per-page records. Page boundaries in a PDF are a layout artifact, not a
semantic one (a policy's "Definitions" section can span a page break) — the
real semantic splitting happens uniformly for all sources in chunk.py, so
we hand it the full document text and let it split on paragraph/sentence
boundaries instead of on page breaks.
"""

import argparse
import json
import re
from pathlib import Path

from pypdf import PdfReader

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "policies"


def _safe_stem(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def load_policy_pdf(pdf_path: Path) -> dict:
    """Extract text from a single PDF and return a normalized record (does not write to disk)."""
    reader = PdfReader(str(pdf_path))
    page_texts = [page.extract_text() or "" for page in reader.pages]
    full_text = "\n\n".join(t.strip() for t in page_texts if t.strip())

    if not full_text.strip():
        print(f"  warning: no extractable text in {pdf_path.name} (likely a scanned image PDF — needs OCR upstream)")

    return {
        "source_type": "policy",
        "id": _safe_stem(pdf_path.stem),
        "title": pdf_path.stem.replace("_", " ").replace("-", " ").strip(),
        "file_path": str(pdf_path),
        "num_pages": len(reader.pages),
        "text": full_text,
    }


def load_policy_pdfs(input_dir: Path | None = None) -> list[dict]:
    """Load every PDF in a directory (defaults to data/raw/policies/) and save one JSON record each."""
    input_dir = input_dir or RAW_DIR
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    pdf_paths = sorted(input_dir.glob("*.pdf"))
    if not pdf_paths:
        print(f"No PDFs found in {input_dir}. Drop IRB policy PDFs there and re-run.")
        return []

    records = []
    for pdf_path in pdf_paths:
        record = load_policy_pdf(pdf_path)
        records.append(record)

        out_path = RAW_DIR / f"{record['id']}.json"
        out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract text from IRB/policy PDFs into data/raw/policies/.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=RAW_DIR,
        help="Directory containing source PDFs (default: data/raw/policies/)",
    )
    args = parser.parse_args()

    saved = load_policy_pdfs(args.input_dir)
    print(f"Saved {len(saved)} policy documents to {RAW_DIR}")
