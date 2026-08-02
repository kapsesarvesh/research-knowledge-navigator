"""
Streamlit UI for Research Knowledge Navigator — talks to the Flask API in
api/app.py over HTTP; it does not import chains/rag_chain.py directly.

Design decision: go through the API instead of calling the chain in-process.
  This UI's job is to demo/exercise the real deployed system, not a
  shortcut around it — going through HTTP means this UI is exercising the
  exact same request path (Flask's request parsing, the error-handling
  branches in api/app.py, the load-once-at-startup FAISS/model state) that
  any other client would use. It also means this file has zero dependency
  on the retrieval/embedding stack (no FAISS, no sentence-transformers, no
  Groq client) — just `requests` and `streamlit` — and in Phase 4 it can
  point at a Dockerized API on a different host with a config change, not
  a code change (see API_BASE_URL below).

Design decision: API_BASE_URL is read from an environment variable (with a
sidebar override), not hardcoded.
  Today it's http://localhost:5000; once the API is containerized (Phase 4)
  the address changes (a Docker service name, a different port, eventually
  a real host) — that should never require touching this file.

Design decision: health-check before treating the API as available, and a
loading spinner + non-crashing error path around the actual query call.
  Groq calls are not instant (routing + retrieval + a 70B-model generation
  call routinely take a few seconds), so silently doing nothing while
  waiting would look broken; and if the API process isn't running at all
  (crashed, not started yet) a plain `requests.post` raises a connection
  error that would otherwise crash the whole Streamlit script on that run.
"""

import os

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

DEFAULT_API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:5000")

INTENT_LABELS = {
    "publication_search": "Publication search",
    "funding_lookup": "Funding lookup",
    "irb_policy": "IRB policy",
}

st.set_page_config(page_title="Research Knowledge Navigator", layout="centered")
st.title("Research Knowledge Navigator")
st.caption("Ask a question about papers, funding opportunities, or IRB policy. Answers are grounded only in retrieved source documents.")

with st.sidebar:
    st.subheader("Settings")
    api_base_url = st.text_input(
        "API base URL",
        value=DEFAULT_API_BASE_URL,
        help="Configurable so this UI can point at a Dockerized backend later without any code change.",
    ).rstrip("/")

    st.subheader("API status")
    try:
        health_resp = requests.get(f"{api_base_url}/health", timeout=3)
        if health_resp.ok:
            chunks_loaded = health_resp.json().get("chunks_loaded", "?")
            st.success(f"API is up ({chunks_loaded} chunks loaded)")
            api_available = True
        else:
            st.error(f"API responded with status {health_resp.status_code}")
            api_available = False
    except requests.RequestException:
        st.error("Cannot reach the API. Is it running? See README for the start command.")
        api_available = False

question = st.text_input("Your question", placeholder="e.g. What does informed consent require for human subjects?")
submitted = st.button("Ask", disabled=not api_available)

if submitted:
    if not question.strip():
        st.warning("Please enter a question first.")
    else:
        with st.spinner("Routing your question, retrieving sources, and generating an answer..."):
            try:
                response = requests.post(f"{api_base_url}/query", json={"question": question}, timeout=60)
            except requests.RequestException:
                st.error("Could not reach the API while sending the question. Is it still running?")
                response = None

        if response is not None:
            if response.ok:
                data = response.json()

                st.markdown(f"**Routed intent:** {INTENT_LABELS.get(data['intent'], data['intent'])}")
                st.subheader("Answer")
                st.write(data["answer"])

                st.subheader("Retrieved sources")
                sources = data.get("sources", [])
                if not sources:
                    st.info("No matching sources were retrieved for this question.")
                else:
                    for i, source in enumerate(sources, start=1):
                        header = f"{i}. ({source['source_type']}) {source['title']} — score {source['score']:.3f}"
                        with st.expander(header):
                            st.write(source["snippet"])
            else:
                try:
                    message = response.json().get("error", response.text)
                except ValueError:
                    message = response.text
                st.error(f"API error ({response.status_code}): {message}")
