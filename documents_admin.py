"""
documents_admin.py — HTTP API for the knowledge-base half of the admin portal.

    app.include_router(documents_admin.router)

WHY THIS FILE EXISTS
--------------------
Uploading and deleting documents already worked, but only from inside
gradio_app.py, which calls ingest() and delete_document() directly as Python
functions. There was no HTTP route for either, so the React portal's Knowledge
base tab had nothing to call and every request came back 404.

This exposes the same three operations the Gradio tab performs, behind the
same admin login the events board uses. Nothing about the ingestion pipeline
changes — this is a wrapper, not a reimplementation.

AUTHENTICATION
--------------
Reuses events_admin.current_admin, so one login covers both tabs and there is
one place where tokens are verified. That matters more than tidiness: a
knowledge base that anyone can delete, sitting next to an events board that
requires a password, is the kind of inconsistency nobody notices until it is
used.
"""

from __future__ import annotations

import asyncio
import os
import tempfile

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from events_admin import current_admin

# Paths are /documents rather than /admin/documents: that is what the
# portal's Knowledge base tab requests. They still require a login — the
# URL prefix is not the access control, current_admin is.
router = APIRouter()

# Generous, but not unbounded. UploadFile spools to disk past a threshold so a
# large file will not exhaust memory, but ingestion time scales with pages and
# a 200MB PDF would occupy the embedder for a very long time.
MAX_UPLOAD_BYTES = 25 * 1024 * 1024


@router.get("/documents")
def list_docs(admin: str = Depends(current_admin)) -> dict:
    """Uploaded documents, newest first, with the total chunk count."""
    from upload_store import count, list_documents

    return {"documents": list_documents(), "total_chunks": count()}


# 200, not the more correct 201: the portal was built against a contract
# that said 200, and treats anything else as a failure — so a successful
# upload was reporting "the server returned 201 with no explanation"
# while the document sat happily in the store.
@router.post("/documents")
async def upload_doc(
    file: UploadFile = File(...),
    title: str = Form(""),
    admin: str = Depends(current_admin),
) -> dict:
    """
    Parse, chunk, embed and store one document.

    SLOW — tens of seconds for a multi-page PDF, because every chunk is
    embedded locally. The client needs to show that rather than appear frozen.
    """
    from doc_parser import SUPPORTED

    filename = os.path.basename(file.filename or "upload")
    ext = os.path.splitext(filename)[1].lower()

    # Checked before anything is written to disk. ingest() checks it again —
    # this is here so an unsupported file is rejected in milliseconds rather
    # than after a pointless save.
    if ext not in SUPPORTED:
        raise HTTPException(
            status_code=400,
            detail=f"unsupported type '{ext or 'none'}' — "
                   f"{', '.join(sorted(SUPPORTED))}",
        )

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="That file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"File is {len(data) / 1e6:.1f} MB — the limit is "
                   f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )

    # ingest() takes a PATH, not a file object, and infers the parser from the
    # extension — so the temp file has to keep it.
    handle, path = tempfile.mkstemp(suffix=ext)
    try:
        with os.fdopen(handle, "wb") as tmp:
            tmp.write(data)

        from ingest_doc import ingest

        # to_thread, not a direct call: ingest() blocks for the whole parse and
        # embed. Inline it would freeze the event loop, and every other request
        # — including a student's question — would queue behind this upload.
        record = await asyncio.to_thread(
            ingest, path, title.strip() or None
        )
    except ValueError as exc:
        # Raised by ingest() for an unsupported type and, more usefully, for a
        # document the parser found no text in — a scanned PDF. Passed through
        # verbatim because it tells the admin exactly what to do next.
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail="Could not read that file.") from exc
    finally:
        # Always, including on failure. Otherwise a rejected scanned PDF leaves
        # a copy in the system temp directory forever.
        try:
            os.unlink(path)
        except OSError:
            pass

    return record


@router.delete("/documents/{doc_id}")
def delete_doc(doc_id: str, admin: str = Depends(current_admin)) -> dict:
    """
    Remove a document and every chunk of it from the upload store.

    Irreversible: the chunks and their embeddings are deleted from Chroma, and
    restoring them means re-uploading the file. The portal asks for
    confirmation before calling this.
    """
    from upload_store import delete_document

    removed = delete_document(doc_id)
    if removed is None:
        raise HTTPException(status_code=404, detail="no document with that id")

    return {
        "deleted": removed["doc_id"],
        "title": removed["title"],
        "chunks": removed["chunks"],
    }