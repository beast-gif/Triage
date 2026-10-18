# Triage

A confidence- and cost-aware RAG chatbot for Amrita Vishwa Vidyapeetham,
Bengaluru admissions.

Triage answers questions about fees, curriculum, eligibility, faculty,
placements, hostel and campus facilities from the university's own public
pages, plus any documents an administrator uploads. What makes it more than a
retrieval demo is that **it decides whether it knows the answer before it pays
to generate one** — a low-confidence question is refused for free, without an
LLM call.

Built without LangChain or LlamaIndex. Every stage — chunking, embedding,
reranking, scoring, generation — is explicit, because the contribution of the
project is the raw cross-encoder scores and what is done with them, and a
framework hides exactly those numbers.

---

## How it works

```
question
   │
   ├─ rewrite        a follow-up ("in ECE department") becomes a standalone question
   ├─ route          plain · department_heads · principal_<school> · faculty_<department>
   ├─ retrieve       two Chroma collections, in parallel
   │                   triage_admissions   scraped web pages
   │                   triage_uploads      admin-uploaded documents
   ├─ rerank         BAAI/bge-reranker-base cross-encoder, raw scores kept
   ├─ score          confidence, per collection, against its own profile
   │                   HIGH → generate
   │                   LOW  → refuse, no LLM call, no cost
   └─ generate       Velona gateway, 3 models tried in order
```

### Confidence, concretely

The reranker returns an unbounded relevance score per chunk. Two signals turn
that into a decision:

```
abs_signal  = sigmoid((top1 − abs_midpoint) / abs_temp)
sep_signal  = sigmoid((log10(top1 / noise_floor) − sep_midpoint) / sep_temp)
set_confidence = max(abs_signal, sep_signal)
```

`abs_signal` asks *is the best chunk good in absolute terms*. `sep_signal`
asks *does the best chunk stand clear of the junk* — the ratio between the top
hit and the noise floor, on a log scale. Either one being strong is enough.

Constants live in `confidence_v2.py` as `WEB_PROFILE` and `UPLOAD_PROFILE`.
Two profiles, not one, because the uploads collection is small and curated and
scores on a different scale from 9,900 scraped web chunks.

**The filtered-pool correction.** When a route filters the pool first — "which
teachers in ECE work on image processing" searches only chunks tagged
`department_canon = electronics and communication` — `sep_signal` becomes
meaningless, because the filter already removed the noise it measures against.
Measured on the same query:

```
                     top1    floor   ratio    sep     band
plain search        0.0708  0.0020   33.8×   0.8378   HIGH
department-filtered 0.5154  0.0500   10.3×   0.2813   LOW
```

The filtered pool is *better* by every absolute measure and scored worse.
So filtered routes pass `filtered=True`, which swaps `sep_signal` for
`rank_confidence = tanh((top1 − top2) / 0.05)`. The same pool then scores
0.9988 HIGH.

---

## Running it

Python 3.11. First start downloads ~500 MB of model weights.

```bash
python -m venv venv
venv\Scripts\activate          # Windows;  source venv/bin/activate on Linux
pip install -r requirements.txt

copy .env.example .env         # then fill it in — see below
uvicorn gradio_app:app --port 7860
```

`uvicorn gradio_app:app` serves the Gradio UI at `/` **and** the whole JSON
API. `uvicorn app:app` gives the API alone and 404s at `/`.

Models load once in the lifespan handler, before the server accepts traffic,
so no user ever pays the ~10s cold start.

### Environment

```dotenv
# --- LLM (Velona) ---------------------------------------------------------
LLM_URL=https://velona.in/gateway/v1/inference/run
LLM_API_KEY=sk_...
LLM_MODELS=openai/gpt-4o-mini,google/gemini-2.5-flash,meta-llama/llama-3.3-70b-instruct
LLM_TIMEOUT=60

# --- API ------------------------------------------------------------------
ALLOWED_ORIGINS=http://localhost:5173       # "*" by default; SET IT in deployment
ADMIN_SECRET=<64 hex chars>                 # or every restart signs admins out

# --- faculty desk (timetable MCP server) ----------------------------------
MCP_URL=http://127.0.0.1:9000/mcp
BOOKING_URL=http://127.0.0.1:8000           # tt_mcp booking service

# --- optional -------------------------------------------------------------
TORCH_NUM_THREADS=4                         # auto-detected from the cgroup quota
CONVERSATIONS_DB, EVENTS_DB, EVENTS_UPLOADS
WHATSAPP_APP_SECRET, WHATSAPP_TOKEN, WHATSAPP_PHONE_ID,
WHATSAPP_VERIFY_TOKEN, WHATSAPP_PHONE_SALT, WHATSAPP_RATE_LIMIT
```

`.env` is gitignored and must stay that way — it holds the LLM key.

Velona is **not** OpenAI-SDK compatible despite the wording on its site: the
path is `/gateway/v1/inference/run`, the field is `turns` rather than
`messages`, and the text comes back at `data.output`. `generator.py` posts
with httpx for that reason. Changing provider again is three `.env` values and
no code.

---

## Endpoints

| | |
|---|---|
| `GET /health` | models loaded, chunk count, startup time |
| `POST /chat` | answer + citations + confidence + faculty photos |
| `POST /chat/stream` | the same, as SSE, with stage events first |
| `POST /score` | retrieval and confidence only — never calls the LLM |
| `GET /conversations` | recent chats, for a sidebar |
| `GET /conversations/{id}` | full transcript, for resuming |
| `DELETE /conversations/{id}` | forget one |
| `GET /sync/status` | when data was last refreshed, coverage warnings |
| `POST /sync/run` | trigger a refresh now (minutes; 409 if one is running) |
| `GET /events`, `/admin/*` | events board, public feed and admin API |
| `GET POST DELETE /documents` | knowledge-base uploads, behind the admin login |
| `GET /desk/health` | is the timetable MCP server reachable |
| `POST /desk/chat` | timetable and faculty availability |
| `* /desk/appointments/*` | booking, forwarded to the tt_mcp service |
| `GET /docs` | Swagger UI |

`/score` exists so the cost-aware behaviour is inspectable: you can see *why* a
question was refused without paying to be refused.

`/chat/stream` reports four stages — `understanding`, `searching`, `scoring`,
`generating` — and then delivers the answer whole in a `done` event. The text
is deliberately not streamed token by token: the wait is 30–60s of retrieval
and reranking and only a few seconds of generation, so streaming tokens would
leave the long part of the wait exactly as silent as it already is.

---

## Keeping the data fresh

```bash
python sync.py
```

Scrapes every URL in `seed_urls.json`, then every faculty profile discovered
from the `.fc-item` card grids on those pages. Chunk IDs are
`{url}::{chunk_type}::{sha256[:16]}`, so identical content always produces the
same id and only genuinely changed chunks are re-embedded.

`sync.py` then runs both metadata backfills itself. It has to: `photo_url` and
`department_canon` come from the faculty **listing** page, not the profile
page, so they are invisible to a content hash. A chunk whose text changed gets
re-upserted with fresh metadata straight from the extractor — which has never
heard of either field — and the tag is silently dropped. Department filtering
would quietly stop matching that person, with nothing in any log.

APScheduler runs the same job every Sunday at 03:00 IST, in-process.

> This assumes a host that stays awake and keeps its disk. On ephemeral
> container storage the job still runs, scrapes several hundred pages, and
> loses the updated `chroma_db` at the next restart.

---

## Administration

```bash
python create_admin.py
```

Creates the first admin, which the HTTP API cannot do — `POST /admin/users`
requires an existing login, and that is the right rule. The password is read
with `getpass`, so it never reaches your shell history.

The React portal then handles events and knowledge-base documents behind that
one login.

---

## Faculty desk

`/desk/*` is a second assistant sharing this process but nothing else — no
models, no vector store, no conversation history. It answers from the class
timetable through an MCP server (`tt_mcp`) and returns a **list of renderable
messages** rather than one answer with sources and a confidence band. Same
word, different contract, hence the prefix.

It runs here rather than as its own service because two processes for one
feature means a second port, a second set of CORS origins, and a second thing
to start, and it bought nothing.

A timetable server that is down must never stop the admissions chatbot
booting, so `warm_bridge()` is wrapped in the lifespan handler and `/desk/chat`
reconnects on demand.

---

## Layout

```
app.py                   FastAPI app, lifespan, /chat, /score, SSE
gradio_app.py            mounts the Gradio UI at "/" over the same app
confidence.py            routing, retrieval, scoring
confidence_v2.py         the signal profiles and the scoring maths
generator.py             prompt assembly and the Velona call
rewrite.py               follow-up questions into standalone ones
ensemble.py              keyword + embedding + LLM intent classification
spell_fix.py             query_expand.py   designation.py
embedder.py              BAAI/bge-base-en-v1.5, loaded once
reranker.py              BAAI/bge-reranker-base, thread count tuned
store.py                 Chroma: triage_admissions + triage_uploads
upload_store.py          doc_parser.py     ingest_doc.py
Scrap_crawl4ai.py        extractor.py      manifest.py
sync.py                  scheduler.py
backfill_departments.py  backfill_photos.py
conversations.py         events_admin.py   documents_admin.py
whatsapp.py              desk_booking.py
desk/                    the faculty desk: routes, intent, messages, MCP bridge
create_admin.py          bench_rerank.py   diag_rewrite.py
```

---

## Known limitations

- **List questions are penalised.** `rank_confidence` asks "which one is
  right"; "which teachers work on X" has several right answers, so the gap
  between top1 and top2 is small by construction.
- **No third profile for filtered pools.** `rank_confidence` saturates — any
  gap at all reports ≈1.0. A fitted `DEPT_PROFILE` is the principled fix and
  needs calibration data.
- **Faculty photos are hotlinked.** They break silently if the university
  reorganises its media paths.
- **Latency varies about 2×** between identical runs — 32s and 62s both
  observed for the same question.
- **The MCP bridge leaks on reconnect.** The `AsyncExitStack` is closed from a
  different task than opened it, which anyio refuses; the error is swallowed,
  so each reconnect leaves an orphaned task group and httpx connection. Only
  bites when the timetable server restarts under a running Triage.

---

## Author

Sai Amrith Reddy — [github.com/beast-gif](https://github.com/beast-gif)
