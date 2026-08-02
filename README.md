# Research Knowledge Navigator

A RAG assistant over academic papers, funding opportunities, and IRB/policy
documents — built on a 100% free/open-source stack:

- **LangChain** (text splitting)
- **sentence-transformers** (`all-MiniLM-L6-v2`) for embeddings — local, no API calls
- **FAISS** for vector storage — local, no server required
- **Groq API** for LLM generation — free tier, no paid APIs anywhere in this stack

## Status: Phase 1 + Phase 2 + Phase 3 + Phase 4 implemented

Data ingestion, chunking, FAISS index construction, intent routing, grounded
RAG generation via Groq, a Flask API, a Streamlit UI, Docker packaging, and a
real latency evaluation are all implemented, tested, and runnable end to end.
The dataset currently covers RAG/clinical NLP papers, AI/ML funding records,
and ASU's real IRB procedures document — 128 documents, 713 chunks.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows; use `source .venv/bin/activate` on macOS/Linux
pip install -r requirements.txt
cp .env.example .env         # add your GROQ_API_KEY — required from Phase 2 onward
```

**Groq model lifecycle note**: Phase 2 uses `llama-3.1-8b-instant` (routing) and
`llama-3.3-70b-versatile` (generation). As of 2026-08-01, Groq has both scheduled
for shutdown on **2026-08-16**, recommending `openai/gpt-oss-20b` and
`openai/gpt-oss-120b` respectively. Both still work today, but after that date
you'll need to override them — no code change required, just set in `.env`:
```
GROQ_ROUTER_MODEL=openai/gpt-oss-20b
GROQ_GENERATION_MODEL=openai/gpt-oss-120b
```

## Phase 1 pipeline

On a fresh clone, `data/` is intentionally empty (just `.gitkeep` placeholders
preserving the folder structure) — raw pulls and the built index aren't
committed, both because they're fully regenerable from the steps below and
because `data/raw/policies/` may end up holding a real institutional document
you don't have redistribution rights for. Run the steps below to populate it
yourself.

Each step writes into `data/`, so they run in this order:

**1. Fetch raw data** into `data/raw/{papers,funding,policies}/`:

```bash
python ingestion/fetch_papers.py "IRB informed consent AI research" --max-results 50
python ingestion/fetch_funding.py "human subjects research AI" --rows 25
```

For IRB/policy documents, there's no public API and **this repo doesn't ship a
sample PDF** — bring your own institutional policy document (an IRB handbook,
consent-process guide, etc.) and drop it into `data/raw/policies/`, then run:

```bash
python ingestion/load_policy_pdfs.py
```

**2. Chunk** everything in `data/raw/` into `data/processed/chunks.jsonl`:

```bash
python ingestion/chunk.py
```

**3. Embed + build the FAISS index** into `data/processed/faiss_index/`:

```bash
python embeddings/build_index.py
```

**4. Sanity-check retrieval** — no LLM involved yet, just raw nearest-neighbor
search, so retrieval bugs are visible before generation is added on top:

```bash
python embeddings/query_index.py "what counts as minimal risk under 45 CFR 46?"
# or, for a REPL:
python embeddings/query_index.py
```

## Phase 2 pipeline: routing + grounded generation

Requires a populated FAISS index (Phase 1 steps above) and `GROQ_API_KEY` set.

**Route a question to an intent** (`publication_search` / `funding_lookup` / `irb_policy`):

```bash
python chains/router.py "what does informed consent require?"
```

**Ask a question through the full chain** (route -> retrieve -> generate):

```bash
python chains/rag_chain.py "what does informed consent require for human subjects?"
```

**Run the 3-question smoke test** (one question per intent — prints the routed
intent, retrieved chunk(s), and generated answer for each, so routing and
grounding can both be checked in one pass):

```bash
python chains/manual_smoke_test.py
```

**Check router accuracy** (30 varied questions, 10 per intent — reports
per-question and per-intent accuracy; this is what caught and validated the
fix for a real funding/publication misrouting bug, see `chains/router.py`'s
docstring):

```bash
python chains/check_router_accuracy.py
```

## Phase 3: running the API + UI locally

Requires a populated FAISS index (Phase 1) and `GROQ_API_KEY` set (Phase 2).
Two terminals:

**Terminal 1 — start the Flask API** (loads the index + MiniLM once at startup):

```bash
python api/app.py
```

Wait for `Ready — N chunks loaded.` before moving on. It listens on
`http://localhost:5000` by default (override with `PORT` in `.env`).

**Terminal 2 — start the Streamlit UI:**

```bash
streamlit run app/streamlit_app.py
```

This opens `http://localhost:8501` in your browser. The sidebar should show
"API is up (N chunks loaded)" — if it instead shows a connection error,
check that Terminal 1 is still running.

**Sample questions to try** (one per intent, to see all three routing paths):

- *Publication search:* "What have recent papers found about large language model hallucination?"
- *Funding lookup:* "Are there any NSF grants or awards related to AI safety research?"
- *IRB policy:* "What does informed consent require for human research subjects?"

Each should show the routed intent, a grounded answer, and an expandable
"Retrieved sources" section underneath with the actual chunk text the answer
was built from.

You can also hit the API directly without the UI:

```bash
curl http://localhost:5000/health
curl -X POST http://localhost:5000/query -H "Content-Type: application/json" -d "{\"question\": \"what does informed consent require?\"}"
```

## Phase 4: running everything via Docker

From a clean state (no images built yet), from the project root:

```bash
docker compose -f docker/docker-compose.yml up --build -d
```

This builds both images and starts them wired together — `app` reaches `api`
by its Compose service name (`http://api:5000`, not `localhost`), `api`
listens on the same `localhost:5000` as the non-Docker setup, and `app` is
reachable at `http://localhost:8501` exactly as before. Requires:
`GROQ_API_KEY` set in `.env` (passed into both containers at runtime via
`env_file`, never baked into either image), and a FAISS index already built
on the host (`data/processed/faiss_index/` — Phase 1's pipeline) since the
`api` container mounts it read-only rather than copying it in (see
`docker/Dockerfile.api`'s comments for why).

Check it's up:

```bash
curl http://localhost:5000/health
```

Bring it down:

```bash
docker compose -f docker/docker-compose.yml down
```

If you re-run the Phase 1 ingestion pipeline to refresh the corpus, you only
need to restart the `api` container to pick up the new index — no rebuild:

```bash
docker compose -f docker/docker-compose.yml restart api
```

**Image sizes**: `docker-app` (Streamlit) is a few hundred MB — it only
talks to the API over HTTP, no ML dependencies at all. `docker-api` installs
PyTorch's CPU-only build explicitly (see `docker/Dockerfile.api`) rather
than letting pip pull PyPI's default GPU/CUDA build, which would otherwise
add several extra gigabytes this CPU-only service never uses.

## Phase 4: latency evaluation

```bash
python eval/measure_latency.py
```

Runs 9 real questions (3 per intent) through the actual RAG pipeline
(`chains/rag_chain.answer_question` — the same code path `api/app.py`
calls), timing each end to end against the live FAISS index and a real Groq
API call. Writes a full report to `eval/results.md`, comparing the measured
RAG time against an explicitly-labeled *estimate* of manual lookup time per
intent (a conservative "scan and identify the relevant material" model —
not "read every source in full"; see `eval/measure_latency.py`'s comments
for the reasoning behind each intent's specific number).

Latest run: **9.8s measured (RAG) vs. 1890s estimated (manual) → 99.5%
faster**, across the 9 questions. **Read the Honesty Note and Limitations
sections in `eval/results.md` before citing that percentage anywhere** — the
manual-lookup number is a reasoned estimate, not a measured baseline; see
"Known limitations" below.

## Known limitations

- **Demo-scale dataset**: 713 chunks across 128 documents is enough to
  exercise and validate the whole pipeline, but is far smaller than a
  production research-office corpus. Retrieval quality, FAISS's exact-search
  choice, and chunk-count assumptions throughout this README were validated
  at this scale, not at 100k+ chunks.
- **Router has a rare, load-dependent failure mode**: `chains/router.py`'s
  classification isn't perfectly deterministic even at `temperature=0` —
  `chains/check_router_accuracy.py` found one boundary case (funding
  questions phrased like publication questions) failing on ~93% of repeated
  calls before a prompt fix, verified at 100% (2/2 full-suite runs, 15/15
  repeated-trial runs) after it. The fix narrows this failure mode for the
  cases it was designed around; it does not prove the router is
  deterministic or that no other boundary case like it exists. Re-run
  `chains/check_router_accuracy.py` after any prompt change to verify, not
  just a single anecdotal question.
- **The eval script's manual-lookup baseline is an estimate, not measured —
  and it's already been revised once for being too generous.** An earlier
  version of `MANUAL_LOOKUP_ESTIMATE_SECONDS` modeled reading each source in
  full and landed at ~8-12 minutes/question, which overstated a realistic
  quick-lookup task and produced an indefensibly high improvement claim. The
  current numbers (3-4 min/question) model scanning and identifying relevant
  material instead — more conservative, but still a reasoned guess, not a
  second measurement. No human was ever actually timed doing this by hand,
  and the comparison is over just 9 questions with one baseline number per
  intent. Treat `eval/results.md`'s "% faster" figure (currently 99.5%) as
  directionally illustrative of the right order of magnitude, not a
  rigorous, citable benchmark result — the report itself states this in
  detail, and deliberately more prominently than a passing footnote.

## Key design decisions (see also the docstrings in each module)

- **Chunking**: recursive character splitting (paragraph -> sentence -> word
  boundaries), sized using `all-MiniLM-L6-v2`'s own tokenizer (not an
  approximate proxy) so chunk size is measured in exactly the tokens the
  embedding model will see. Targets ~200 tokens / ~30 overlap, well under
  the model's 256-token hard limit, and `ingestion/chunk.py` hard-fails
  (non-zero exit, before anything is written to disk) if any chunk still
  exceeds that limit — see that module's docstring for the full reasoning.
- **Embedding model**: `all-MiniLM-L6-v2` — free, local, CPU-fast, and the
  standard well-validated default for sentence-similarity RAG at small-to-
  medium corpus scale.
- **FAISS index type**: `IndexFlatIP` (exact cosine search via normalized
  inner product) rather than an approximate index (IVF/HNSW) — at a
  corpus size of thousands to low tens of thousands of chunks, exact search
  is still fast (single-digit ms/query) and strictly more accurate; ANN
  indexes only pay off past ~100k+ vectors.
- **grants.gov client**: schema was verified against the live API (not just
  docs, which are thin) — `search2` returns lightweight hits only, so a
  second `fetchOpportunity` call per hit is needed to retrieve the actual
  synopsis text.
- **Intent routing**: a Groq tool call *forced* to a `classify_intent`
  function with a 3-value JSON-schema `enum`, not free-text parsing — the
  schema itself guarantees the output is one of the three valid intents,
  rather than trusting the model to reply with an exact string. Uses the
  small/fast `llama-3.1-8b-instant`, since 3-way classification doesn't need
  the larger model reserved for generation.
- **Retrieval per intent**: one shared FAISS index (not three separate
  ones) — retrieval over-fetches `top_k * 5` candidates and filters
  client-side to the routed intent's `source_type`. Cheap at this corpus
  scale since the index is already exact brute-force search; avoids having
  to restructure Phase 1's index-building around Phase 2's routing.
- **Grounded prompts**: each intent's prompt template (`chains/prompts/`)
  is loaded as the *system* message (persona + "answer only from this
  context" instructions + the retrieved chunks), with the user's actual
  question as a separate *user* message — this is the standard
  chat-completion shape, and it keeps grounding rules and the question
  independently inspectable when debugging.
- **Load-once-at-startup in the API**: the FAISS index, chunk metadata,
  MiniLM weights, and Groq client are all loaded as module-level state in
  `api/app.py` when the process starts, not inside the `/query` handler.
  They're static for the process's lifetime, so reloading them per-request
  would turn a single-digit-millisecond FAISS search into a multi-second
  request for no benefit.
- **UI calls the API, not the chain**: `app/streamlit_app.py` only imports
  `requests` and `streamlit` — no FAISS, no sentence-transformers, no Groq
  client. It exercises the real deployed request path (Flask's parsing, the
  API's error-handling branches, the load-once state) rather than a
  shortcut around it, and `API_BASE_URL` being config (not a hardcoded
  import) is what lets it point at a Dockerized backend in Phase 4 with no
  code change.
- **Typed Groq exception handling in the API**: `/query` catches Groq's
  specific exception classes (`AuthenticationError`, `RateLimitError`,
  `APIConnectionError`/`APITimeoutError`, `APIStatusError`) and maps each to
  a clean JSON error + appropriate HTTP status, instead of a bare
  `except Exception` that would return a generic 500 and risk leaking a
  raw traceback to the client.
- **Router prompt fix via few-shot examples, verified with real numbers**:
  a reported misrouting bug turned out to be stochastic (~93% failure rate on
  repeated calls to the same question, not 100%) — anecdote alone couldn't
  have distinguished "fixed" from "got lucky." `chains/check_router_accuracy.py`
  exists specifically so before/after claims are backed by repeated,
  reproducible runs, not a single example.
- **FAISS index mounted as a Docker volume, not baked into the image**: the
  index is a generated artifact refreshed by re-running Phase 1's ingestion
  pipeline, independently of any code change — mounting it means a corpus
  refresh only needs a container restart, not an image rebuild.
- **Per-service requirements files for Docker, CPU-only PyTorch**: the API
  and UI containers install only what each one's code actually imports
  (`requirements-api.txt` / `requirements-app.txt`, not the top-level
  `requirements.txt`), and the API image installs PyTorch's CPU-only wheel
  explicitly — PyPI's default wheel bundles multi-gigabyte NVIDIA CUDA
  libraries this GPU-free service never uses. This cut the API image from
  ~3GB to ~440MB in practice.
- **Eval script separates measurement from estimation, explicitly**: the RAG
  pipeline's latency is really measured; the "manual lookup" comparison is a
  clearly labeled estimate, not dressed up as a measurement. Both the script
  and `eval/results.md` say so directly rather than letting a clean-looking
  percentage imply more rigor than a 9-question, single-baseline comparison
  can support.

## Repo structure

```
research-knowledge-navigator/
├── data/
│   ├── raw/                  # untouched pulls from arXiv / grants.gov / NSF / IRB PDFs
│   └── processed/            # chunks.jsonl + faiss_index/
├── ingestion/
│   ├── fetch_papers.py       # arXiv API client
│   ├── fetch_funding.py      # grants.gov + NSF API clients
│   ├── load_policy_pdfs.py   # PDF loader for IRB docs
│   └── chunk.py              # text splitting strategy
├── embeddings/
│   ├── build_index.py        # embed chunks, build FAISS index
│   └── query_index.py        # manual sanity-check queries (no LLM)
├── chains/
│   ├── router.py                 # intent classification (Groq function-calling)
│   ├── rag_chain.py              # retrieve + generate
│   ├── manual_smoke_test.py      # 3-question end-to-end smoke test
│   ├── check_router_accuracy.py  # 30-question routing accuracy check
│   └── prompts/                   # one grounded-answer template per intent
├── api/
│   └── app.py                # Flask REST API: POST /query, GET /health
├── app/
│   └── streamlit_app.py      # Streamlit UI — calls the Flask API, not the chain directly
├── eval/
│   ├── measure_latency.py    # real RAG latency vs. estimated manual-lookup time
│   └── results.md            # generated report — see its Limitations section
├── docker/
│   ├── Dockerfile.api        # Flask API image (CPU-only torch, volume-mounted index)
│   ├── Dockerfile.app        # Streamlit UI image (lightweight — no ML deps)
│   └── docker-compose.yml    # wires both together, service-name networking
├── requirements.txt           # full stack, for local host development
├── requirements-api.txt       # narrow: only what api/app.py's container needs
├── requirements-app.txt       # narrow: only what app/streamlit_app.py's container needs
└── README.md
```

## Phased build plan

- **Phase 1 — Data + retrieval core** *(done)*: fetch papers/funding/policy
  PDFs, chunk, embed with MiniLM, build FAISS index, manually sanity-check
  retrieval.
- **Phase 2 — Generation** *(done)*: intent router (`chains/router.py`), RAG
  chain (`chains/rag_chain.py`) calling Groq, 3-question smoke test
  (`chains/manual_smoke_test.py`), 30-question accuracy check
  (`chains/check_router_accuracy.py`).
- **Phase 3 — Serving** *(done)*: Flask API (`api/app.py`), Streamlit UI
  (`app/streamlit_app.py`) that talks to it over HTTP.
- **Phase 4 — Eval, packaging** *(done)*: latency benchmark (manual-lookup
  estimate vs. measured RAG) in `eval/measure_latency.py`, Docker packaging
  (`docker/`) with the full stack running via `docker compose`.
