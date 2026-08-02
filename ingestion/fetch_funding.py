"""
Funding-opportunity clients: grants.gov and the NSF Award Search API.

Both are free, public, and require no API key — grants.gov's search2/
fetchOpportunity endpoints are the same ones grants.gov's own website calls,
and NSF's awards.json API has been a stable public endpoint for years.

Design decision: two-step grants.gov fetch.
  search2 (POST /v1/api/search2) only returns lightweight "hit" records —
  id, number, title, agency, open/close dates, status — it does NOT include
  the actual opportunity description. To get retrievable text we have to
  call fetchOpportunity (POST /v1/api/fetchOpportunity) per opportunity id
  to pull `data.synopsis.synopsisDesc`, which is where the real prose lives.
  This was confirmed against the live API (not just documentation, which is
  thin) before writing this client.

Design decision: NSF Award Search is a *separate*, already-funded-awards
database (not open solicitations like grants.gov). We include it because
"funding opportunities" for a research assistant plausibly means both
"what can I apply to" (grants.gov) and "what has NSF funded in this space
before / who funds this kind of work" (NSF awards) — both are useful
retrieval context. Its schema (id, title, abstractText, ...) is documented
at resources.research.gov and has been stable for years, so it's fetched
directly via `requests` rather than a dedicated client library.
"""

import argparse
import html
import json
import re
import time
from pathlib import Path

import requests

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "funding"

GRANTS_GOV_SEARCH_URL = "https://api.grants.gov/v1/api/search2"
GRANTS_GOV_FETCH_URL = "https://api.grants.gov/v1/api/fetchOpportunity"
NSF_AWARDS_URL = "https://api.nsf.gov/services/v1/awards.json"

NSF_PRINT_FIELDS = "id,title,abstractText,agency,awardeeName,date,startDate,expDate,fundsObligatedAmt,piFirstName,piLastName"


def _strip_html(text: str) -> str:
    """Grants.gov synopsis text is HTML-ish (has <ul>/<li>/<a> tags). Strip it to plain text
    for embedding — markup tokens add noise to the embedding without adding retrieval signal."""
    if not text:
        return ""
    no_tags = re.sub(r"<[^>]+>", " ", text)
    return html.unescape(re.sub(r"\s+", " ", no_tags)).strip()


def fetch_grants_gov(keyword: str, rows: int = 25, sleep_between_calls: float = 0.25) -> list[dict]:
    """Search grants.gov and save one normalized JSON record per opportunity."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    search_resp = requests.post(
        GRANTS_GOV_SEARCH_URL,
        json={"keyword": keyword, "rows": rows, "oppStatuses": "forecasted|posted"},
        timeout=30,
    )
    search_resp.raise_for_status()
    hits = search_resp.json().get("data", {}).get("oppHits", [])

    records = []
    for hit in hits:
        opp_id = hit.get("id")
        title = hit.get("title", "")
        description = ""

        if opp_id:
            try:
                detail_resp = requests.post(GRANTS_GOV_FETCH_URL, json={"opportunityId": opp_id}, timeout=30)
                detail_resp.raise_for_status()
                synopsis = detail_resp.json().get("data", {}).get("synopsis") or {}
                description = _strip_html(synopsis.get("synopsisDesc", ""))
            except requests.RequestException as exc:
                print(f"  warning: fetchOpportunity failed for id={opp_id}: {exc}")
            time.sleep(sleep_between_calls)  # be a polite API citizen; no documented rate limit but no key either

        record = {
            "source_type": "funding",
            "id": f"grants_gov_{opp_id}",
            "opportunity_number": hit.get("number"),
            "title": title,
            "agency": hit.get("agency"),
            "agency_code": hit.get("agencyCode"),
            "status": hit.get("oppStatus"),
            "open_date": hit.get("openDate"),
            "close_date": hit.get("closeDate"),
            "cfda_list": hit.get("cfdaList", []),
            "link": f"https://www.grants.gov/search-results-detail/{opp_id}" if opp_id else None,
            "description": description,
            "text": f"{title}\n\n{description}".strip(),
        }
        records.append(record)

        out_path = RAW_DIR / f"{record['id']}.json"
        out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    return records


def fetch_nsf_awards(keyword: str, rows: int = 25) -> list[dict]:
    """Search the NSF Award Search API and save one normalized JSON record per award."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    resp = requests.get(
        NSF_AWARDS_URL,
        params={"keyword": keyword, "rpp": rows, "printFields": NSF_PRINT_FIELDS},
        timeout=30,
    )
    resp.raise_for_status()
    awards = resp.json().get("response", {}).get("award", []) or []

    records = []
    for award in awards:
        title = award.get("title", "")
        abstract = award.get("abstractText", "")
        record = {
            "source_type": "funding",
            "id": f"nsf_award_{award.get('id')}",
            "title": title,
            "agency": "National Science Foundation",
            "awardee": award.get("awardeeName"),
            "pi_name": " ".join(filter(None, [award.get("piFirstName"), award.get("piLastName")])),
            "start_date": award.get("startDate"),
            "expiration_date": award.get("expDate"),
            "funds_obligated": award.get("fundsObligatedAmt"),
            "link": f"https://www.nsf.gov/awardsearch/showAward?AWD_ID={award.get('id')}" if award.get("id") else None,
            "abstract": abstract,
            "text": f"{title}\n\n{abstract}".strip(),
        }
        records.append(record)

        out_path = RAW_DIR / f"{record['id']}.json"
        out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch funding opportunities into data/raw/funding/.")
    parser.add_argument("keyword", help='e.g. "human subjects research AI"')
    parser.add_argument("--rows", type=int, default=25)
    parser.add_argument(
        "--source",
        choices=["grants_gov", "nsf", "both"],
        default="both",
    )
    args = parser.parse_args()

    if args.source in ("grants_gov", "both"):
        recs = fetch_grants_gov(args.keyword, args.rows)
        print(f"Saved {len(recs)} grants.gov opportunities to {RAW_DIR}")
    if args.source in ("nsf", "both"):
        recs = fetch_nsf_awards(args.keyword, args.rows)
        print(f"Saved {len(recs)} NSF awards to {RAW_DIR}")
