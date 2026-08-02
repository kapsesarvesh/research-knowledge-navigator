# Streamlit UI container (app/streamlit_app.py).
#
# Design decision: python:3.11-slim base — same reasoning as Dockerfile.api;
#   streamlit and requests are pure-Python/prebuilt-wheel, no compiler needed.
#
# Design decision: requirements-app.txt, not the top-level requirements.txt.
#   app/streamlit_app.py only ever calls the Flask API over HTTP — a
#   deliberate Phase 3 design choice (see that file's docstring) that means
#   this container has zero need for FAISS, sentence-transformers, torch, or
#   Groq's SDK. That ML stack (in requirements-api.txt) is well over a
#   gigabyte; this is the single biggest lever on keeping this image small.
FROM python:3.11-slim

WORKDIR /app

COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY app/ ./app/

EXPOSE 8501

# --server.address=0.0.0.0: Streamlit must listen on all interfaces, not just
# localhost, to be reachable from outside this container (host port mapping,
# or another container on the same Compose network).
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.headless=true"]
