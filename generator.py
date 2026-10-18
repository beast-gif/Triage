"""
generator.py — turns retrieved chunks into an answer with citations.

CONFIDENCE-AWARE, NOT JUST CONFIDENCE-REPORTING
-----------------------------------------------
The confidence score is not decoration. It changes what happens:

    band = low          -> NO LLM CALL AT ALL. Return a refusal.
    mode = assert       -> answer from the top chunk, cite one source
    mode = disambiguate -> synthesise across chunks, cite several

Skipping the LLM on low confidence is the "cost-aware" half of the project:
a query the retriever already failed on cannot be rescued by spending money on
generation, and calling anyway is how RAG systems produce fluent nonsense.

THE SEMANTIC GUARD
------------------
Two failures measured during calibration are invisible to the confidence score:

    "who is the vice chancellor"     -> a chunk MENTIONS the title but names
                                        nobody. Scored 0.998.
    "placement record for computing" -> returned a publications page at rank 1.

In both cases the retrieved text is lexically right and semantically wrong. No
formula over reranker scores can see that. The LLM can — it reads the chunk and
notices it does not contain an answer. So rule 3 gives it an explicit escape
hatch, and that escape hatch is the ONLY thing catching this class of error.
Do not remove it to make the bot sound more confident.

THE `declined` FLAG
-------------------
When rule 3 fires the model returns a refusal — but the result still carried
high confidence, a full chunk list and citations, because nothing downstream
knew a refusal had happened. That surfaced as a faculty photograph and a source
link rendered above "I don't have that information."

So the refusal is detected and reported. Callers check `declined` rather than
inferring from the band, which stays HIGH precisely because retrieval
succeeded — it was the CONTENT that failed to answer the question.

Usage:
    python generator.py "what is the fee for btech ECE"
"""

import os

from dotenv import load_dotenv

load_dotenv()

# --- which provider, and which models ------------------------------------
#
# Velona. A provider is three facts — where the POST goes, what key signs
# it, and what the model is called — and all three live in .env, so moving
# again is a config edit rather than a code edit.
#
#   LLM_URL        the provider's inference endpoint, in full
#   LLM_API_KEY    its key
#   LLM_MODELS     comma-separated model IDs, tried in order
#   LLM_TIMEOUT    seconds to wait for one generation, default 60
#
# NOT the OpenAI SDK any more. Velona calls itself OpenAI-compatible, and it
# is not, in three ways that each break the SDK:
#
#     path       /gateway/v1/inference/run   not  /v1/chat/completions
#     input      "turns"                     not  "messages"
#     output     data.output                 not  choices[0].message.content
#
# The SDK builds the path and parses `choices` itself, so no base_url makes
# it work. Hence a plain httpx POST below — fewer moving parts anyway, since
# this only ever sends one user turn.
#
# LLM_URL is a FULL url, not a base: there is no convention left to append.
LLM_URL = os.getenv(
    "LLM_URL", "https://velona.in/gateway/v1/inference/run"
)

# Generation takes seconds, and httpx defaults to a 5s timeout — which would
# turn every slow answer into a failure and silently fall through to the next
# model in the list.
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "60"))

LLM_API_KEY = os.getenv("LLM_API_KEY")

# Tried in order; the first that responds wins. Three, not one, because a
# provider taking a model offline should degrade the answer rather than
# remove it.
# Velona namespaces models as vendor/model. Confirmed against their own
# sample, which posts "openai/gpt-4o-mini".
MODELS = [
    m.strip()
    for m in os.getenv(
        "LLM_MODELS",
        "openai/gpt-4o-mini,google/gemini-2.5-flash,"
        "meta-llama/llama-3.3-70b-instruct",
    ).split(",")
    if m.strip()
]

MAX_CHUNK_CHARS = 1400   # caps cost; the longest observed chunk was ~935 words
MAX_TOKENS = 600

REFUSAL = (
    "I don't have information about that in the Amrita Bengaluru admissions "
    "pages I have access to. I can help with fees, curriculum, eligibility, "
    "faculty, placements, hostel and campus facilities for B.Tech programs at "
    "the Bengaluru campus."
)

# Phrasings rule 3 actually produces. Matching on text is brittle — a model
# that says "that is not something these pages establish" slips through — but
# it covers what the current prompt yields, and a miss costs a stray photo
# rather than a wrong answer.
DECLINE_MARKERS = (
    "don't have that information",
    "do not have that information",
    "don't have information",
    "do not have information",
    "doesn't have that information",
    "does not have that information",
    "does not state",
    "does not specify",
    "does not mention",
    "couldn't find",
    "could not find",
    "isn't in the",
    "is not in the",
    "no information about",
)

BASE_RULES = """You are an admissions assistant for Amrita Vishwa Vidyapeetham, Bengaluru campus.

Rules:
1. Answer ONLY from the numbered context below. Never use outside knowledge.
2. Cite the sources you used as [1], [2] etc., inline, right after the claim.
3. If the context mentions the topic but does NOT actually state the answer,
   say you don't have that information. Do not infer, guess, or fill gaps.
   Example: if asked who the Vice Chancellor is and the context only mentions
   the title without naming a person, say you don't have it.
4. If the context is about a different CAMPUS (Coimbatore, Amritapuri,
   Chennai) or a different PROGRAM than the one asked about, say so rather
   than substituting it. This does NOT apply to granularity: if the question
   asks about a hostel or department facility and the context describes it as
   a campus-wide facility, that IS the answer — give it, and note the scope.
5. Be concise. No preamble, no "based on the context".
6. Tables appear as pipe-separated text. Read them carefully and quote the
   specific figure asked for rather than dumping the whole table."""

ASSERT_MODE = """
7. One source clearly matches this question. Answer directly from it."""

DISAMBIGUATE_MODE = """
7. Several sources matched about equally well. Either synthesise them if they
   agree, or state the alternatives explicitly if they differ. Do not silently
   pick one."""


def _declined(answer: str) -> bool:
    lowered = (answer or "").lower()
    return any(marker in lowered for marker in DECLINE_MARKERS)


def _build_context(chunks):
    """Number the chunks so the model can cite them, and cap their length."""
    parts = []
    for i, c in enumerate(chunks, start=1):
        text = " ".join(c["content"].split())[:MAX_CHUNK_CHARS]
        parts.append(f"[{i}] Source: {c['source_url']}\n{text}")
    return "\n\n".join(parts)


def _extract(payload: dict) -> str:
    """Pull the generated text out of whatever shape came back.

    Velona documents data.output. The other two shapes are here because a
    gateway fronting 300+ models often passes an upstream body through
    unchanged, and discovering that at 2am via a TypeError on NoneType is
    worse than three lines of lookup.
    """
    data = payload.get("data")
    if isinstance(data, str):                              # data IS the text
        return data
    if not isinstance(data, dict):
        data = {}
    if isinstance(data.get("output"), str):                # documented shape
        return data["output"]
    if isinstance(payload.get("output"), str):             # unwrapped
        return payload["output"]
    choices = payload.get("choices") or data.get("choices") or []
    if choices:                                            # OpenAI passthrough
        return (choices[0].get("message") or {}).get("content") or ""
    return ""


def _call_llm(prompt):
    """Try each model in order. Returns (text, model_used) or (None, None)."""
    import time

    import httpx

    # Checked here rather than letting os.environ[...] raise: a KeyError
    # inside a request surfaces as a bare 500 with no hint of what is wrong,
    # and "the chatbot stopped answering" after a provider switch is exactly
    # the moment you want the message to say which variable is missing.
    if not LLM_API_KEY:
        raise RuntimeError("No LLM key. Set LLM_API_KEY in .env.")

    headers = {"Authorization": f"Bearer {LLM_API_KEY}"}

    for model in MODELS:
        started = time.time()
        try:
            # max_tokens is NOT in Velona's documented sample. It is sent
            # anyway because it is this project's only cap on generation
            # cost, and gateways normally ignore fields they don't know.
            # If every model starts returning 400, drop this line first —
            # and know that answers get longer and dearer when you do.
            response = httpx.post(
                LLM_URL,
                headers=headers,
                json={
                    "model": model,
                    "turns": [{"role": "user", "content": prompt}],
                    "max_tokens": MAX_TOKENS,
                },
                timeout=LLM_TIMEOUT,
            )
            response.raise_for_status()
            text = _extract(response.json()).strip()
            if not text:
                # A 200 with nothing usable in it. Falling through to the
                # next model is right, but it must not look like success.
                raise ValueError(
                    f"empty answer; keys were {sorted(response.json())}"
                )
            print(f"[timing] generation      = {time.time() - started:.2f}s  ({model})")
            return text, model
        except Exception as exc:
            print(f"[WARN] {model} failed after "
                  f"{time.time() - started:.2f}s: {exc}")
    return None, None


def generate_answer(query, result):
    """
    query  : the user's question
    result : the dict returned by confidence.score_query()

    Returns the same shape regardless of path, so callers never branch on
    whether the LLM ran.
    """
    band = result.get("band", "low")
    mode = result.get("generator_mode", "disambiguate")
    chunks = result.get("chunks", [])

    # --- cost-aware short circuit ---
    if band == "low" or not chunks:
        return {
            "answer": REFUSAL,
            "sources": [],
            "band": band,
            "generator_mode": mode,
            "llm_called": False,
            "model": None,
            "declined": True,
            "reason": "confidence below threshold — generation skipped",
        }

    prompt = (
        BASE_RULES
        + (ASSERT_MODE if mode == "assert" else DISAMBIGUATE_MODE)
        + f"\n\nContext:\n\n{_build_context(chunks)}"
        + f"\n\nQuestion: {query}\n\nAnswer:"
    )

    answer, model = _call_llm(prompt)
    if answer is None:
        return {
            "answer": "I couldn't reach the answer service just now. "
                      "Please try again in a moment.",
            "sources": [], "band": band, "generator_mode": mode,
            "llm_called": True, "model": None, "declined": True,
            "reason": "all generation models failed",
        }

    declined = _declined(answer)

    # Map [n] citations back to URLs, preserving the order the model used them.
    # Suppressed on a refusal: a model saying "the context does not state who
    # that is [1]" is naming the chunk it CHECKED, not a source for an answer
    # it did not give.
    used, seen = [], set()
    for i, c in enumerate(chunks, start=1):
        if f"[{i}]" in answer and c["source_url"] not in seen:
            seen.add(c["source_url"])
            used.append(c["source_url"])

    return {
        "answer": answer,
        "sources": [] if declined else used,
        "band": band,
        "generator_mode": mode,
        "llm_called": True,
        "model": model,
        "declined": declined,
        "reason": None,
    }


async def answer_query(query, history=None, on_stage=None):
    """
    Full pipeline: rewrite -> retrieve -> score -> generate.

    `history` makes a follow-up standalone. The REWRITTEN form is then used for
    both retrieval and generation.

    WHY GENERATION TOO — THIS USED TO PASS THE ORIGINAL
    ---------------------------------------------------
    The original wording reads better, so it was handed to the generator while
    only retrieval saw the rewrite. That works for a pronoun swap: "what is his
    email" is still a question, and with the right chunks the model answers it.

    It fails completely for an elliptical fragment. Measured:

        user  : "faculty working on image processing in cse department"  -> fine
        user  : "in ece department"
                rewrite -> "faculty working on image processing in ece department"
                retrieval: correct, three ECE image-processing faculty
                generator prompt: "Question: in ece department"
                answer: "I don't have that information."

    Retrieval had the right chunks. The generator was asked to answer a
    prepositional phrase, found no question in it, and rule 3 fired — which is
    rule 3 behaving correctly on a prompt that should never have been built.

    So the rewritten text is now used for both. It is only ever different when
    the query genuinely was not standalone, in which case the original was not
    answerable anyway.

    `on_stage(name)` reports phase transitions for the /chat/stream progress
    bar. Optional — omitted, the pipeline behaves exactly as before.
    """
    import asyncio

    from confidence import score_query

    result = await score_query(query, history=history, on_stage=on_stage)

    if on_stage:
        on_stage("generating")

    # to_thread, not a direct call: generate_answer blocks on an HTTP request
    # to the LLM provider for seconds. Called inline it freezes the event
    # loop, which means the "generating" event just queued never reaches the
    # SSE client until after the answer is already finished — the progress
    # bar would jump straight from "scoring" to done, skipping the stage it
    # is reporting.
    # Falls back to the original when score_query did not supply one, so an
    # older caller or a stubbed result still works.
    asked = result.get("query_used") or query

    generated = await asyncio.to_thread(generate_answer, asked, result)
    generated["confidence"] = result.get("final_confidence")
    generated["route"] = result.get("route")
    generated["retrieval"] = result.get("retrieval_details", {})
    # kept so callers (repl.py, /chat) can show what was retrieved without
    # re-running the whole pipeline
    generated["chunks"] = result.get("chunks", [])
    return generated


if __name__ == "__main__":
    import asyncio
    import sys

    query = " ".join(sys.argv[1:]) or "what is the fee for btech ECE"
    out = asyncio.run(answer_query(query))

    print(f'\nQ: {query}')
    print("=" * 68)
    print(out["answer"])
    print("=" * 68)

    if out["sources"]:
        print("\nSources:")
        for url in out["sources"]:
            print(f"  - {url}")

    print(f"\n  confidence : {out['confidence']}  ({out['band']})")
    print(f"  mode       : {out['generator_mode']}")
    print(f"  route      : {out['route'] or 'plain vector search'}")
    print(f"  declined   : {out.get('declined')}")
    print(f"  LLM called : {out['llm_called']}"
          + (f"  ({out['model']})" if out["model"] else ""))
    if out["reason"]:
        print(f"  reason     : {out['reason']}")