"""
Flask REST API in front of chains/rag_chain.py — this is the process
app/streamlit_app.py (and, later, any other client) talks to over HTTP.

Design decision: load the FAISS index, chunk metadata, embedding model, and
Groq client ONCE at process startup, as module-level state, instead of
per-request.
  The FAISS index and MiniLM's weights are static for the life of the
  process — nothing about handling a single /query request should require
  re-reading index.faiss/chunk_metadata.json from disk or re-loading
  MiniLM's ~80MB of weights. Doing that per-request would turn a
  single-digit-millisecond FAISS search into a multi-second request purely
  from I/O and model-loading overhead, for zero benefit (the data doesn't
  change between requests during a normal run). Rebuilding it would only
  ever be needed after re-running the Phase 1 pipeline, which means
  restarting this process — an acceptable tradeoff for a research-assistant
  workload that isn't ingesting new documents live.

Design decision: catch Groq's specific exception types, not a bare `except
Exception`, and map each to a clean JSON response + appropriate HTTP status.
  Groq's Python SDK (like OpenAI's, which it mirrors) raises typed
  exceptions for different failure modes — bad/missing key
  (AuthenticationError), too many requests (RateLimitError), network
  problems (APIConnectionError/APITimeoutError), and upstream 5xx
  (InternalServerError). Distinguishing these lets the API tell a caller
  *what actually went wrong* ("your key is invalid" vs. "you're being rate
  limited" vs. "Groq is down") instead of a generic 500 and a raw
  traceback, which is both unhelpful to a UI trying to show the user
  something sensible and a way to accidentally leak internals (stack
  traces, file paths) in a response body.
"""

import os
import sys
from pathlib import Path

# Needed so `from chains...` / `from embeddings...` resolve when this file is
# run directly (`python api/app.py` only puts api/'s own directory on sys.path).
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import groq
from flask import Flask, jsonify, request

from chains.rag_chain import answer_question, load_retrieval_backend

app = Flask(__name__)

# --- Loaded once at import time (i.e. once per process), per the design decision above. ---
print("Loading FAISS index, chunk metadata, and embedding model ...")
_index, _metadata, _embed_model = load_retrieval_backend()
_groq_client = groq.Groq()  # reads GROQ_API_KEY from the environment
print(f"Ready — {_index.ntotal} chunks loaded.")


def _chunk_to_source(chunk: dict) -> dict:
    """What a client needs to *display* a source, not the full raw chunk
    record (which also carries internal fields like chunk_id/metadata
    provenance that aren't the API's concern to expose)."""
    return {
        "source_type": chunk["source_type"],
        "title": chunk["title"],
        "snippet": chunk["chunk_text"],
        "score": round(chunk["score"], 4),
    }


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "chunks_loaded": _index.ntotal})


@app.route("/query", methods=["POST"])
def query():
    body = request.get_json(silent=True) or {}
    question = (body.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Request body must include a non-empty 'question' field."}), 400

    try:
        result = answer_question(
            question,
            client=_groq_client,
            index=_index,
            metadata=_metadata,
            embed_model=_embed_model,
        )
    except groq.AuthenticationError:
        return jsonify({"error": "Groq API key is missing or invalid. Check GROQ_API_KEY in your .env file."}), 502
    except groq.RateLimitError:
        return jsonify({"error": "Groq's rate limit was hit. Wait a moment and try again."}), 429
    except (groq.APIConnectionError, groq.APITimeoutError):
        return jsonify({"error": "Could not reach Groq's API. Check your network connection and try again."}), 502
    except groq.APIStatusError as exc:
        return jsonify({"error": f"Groq's API returned an error: {exc.message}"}), 502
    except Exception:
        app.logger.exception("Unexpected error while handling /query")
        return jsonify({"error": "An unexpected error occurred while generating the answer. Check the server logs."}), 500

    return jsonify(
        {
            "question": result["question"],
            "intent": result["intent"],
            "answer": result["answer"],
            "sources": [_chunk_to_source(c) for c in result["retrieved_chunks"]],
        }
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
