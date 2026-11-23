from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import crud
from app.db.models import UserRow
from app.db.session import get_db
from app.deps import get_current_user
from app.errors import RagError
from app.services.ingest import ingest_file, save_upload
from app.services.vectorstore import collection_count, delete_document_chunks

logger = logging.getLogger(__name__)

router = APIRouter()

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
ALLOWED_EXTENSIONS = (".pdf", ".txt", ".md")


@router.get("/documents")
def list_documents(
    user: UserRow = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    items = crud.list_documents(db, user.id)
    return {
        "items": items,
        "totalChunks": collection_count(),
    }


def _remove_saved_copies(doc_id: str) -> None:
    folder = Path(get_settings().upload_dir)
    if folder.exists():
        for f in folder.glob(f"{doc_id}_*"):
            try:
                f.unlink()
            except OSError:
                pass


@router.post("/documents")
async def upload_document(
    file: UploadFile = File(...),
    chat_id: Optional[str] = Form(default=None),
    user: UserRow = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Index a file. If `chat_id` is given the file is attached to that chat, so questions in
    the chat search it. Uploading a file with the same name again replaces the earlier copy."""
    filename = Path((file.filename or "upload.txt").replace("\\", "/")).name or "upload.txt"
    if not filename.lower().endswith(ALLOWED_EXTENSIONS):
        raise HTTPException(status_code=415, detail="Only .pdf, .txt and .md files are supported.")

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File is larger than 25 MB.")

    chat = None
    if chat_id:
        chat = crud.get_chat(db, user.id, chat_id)
        if not chat:
            raise HTTPException(status_code=404, detail="Chat not found")

    previous = crud.get_document_by_filename(db, user.id, filename)
    previous_id = previous.id if previous else None

    # The new copy is fully indexed before the old one is touched, so a failed upload
    # never destroys a document that already worked.
    new_doc = crud.record_document(db, user.id, filename, 0)
    new_id = new_doc.id
    try:
        save_upload(filename, data, new_id)
        result = await asyncio.to_thread(ingest_file, filename, data, new_id)
    except RagError as exc:
        logger.error("document ingest failed for %s: %s", filename, exc)
        await asyncio.to_thread(delete_document_chunks, new_id)
        crud.delete_document_row(db, new_doc)
        _remove_saved_copies(new_id)
        raise HTTPException(status_code=exc.status_code, detail=exc.public_message) from exc
    except Exception as exc:
        logger.exception("document ingest failed for %s", filename)
        await asyncio.to_thread(delete_document_chunks, new_id)
        crud.delete_document_row(db, new_doc)
        _remove_saved_copies(new_id)
        raise HTTPException(status_code=422, detail="This document could not be processed.") from exc

    chunk_count = int(result)
    crud.update_document(db, new_doc, chunk_count=chunk_count)

    if previous_id:
        crud.replace_document_links(db, previous_id, new_id)
        await asyncio.to_thread(delete_document_chunks, previous_id)
        old = crud.get_document(db, user.id, previous_id)
        if old:
            crud.delete_document_row(db, old)
        _remove_saved_copies(previous_id)

    attached = False
    if chat is not None:
        crud.attach_document(db, chat, new_doc, enabled=True)
        attached = True

    return {
        "id": new_id,
        "filename": filename,
        "chunkCount": chunk_count,
        "collectionSize": collection_count(),
        "parserUsed": result.get("parserUsed", "pymupdf"),
        "tablesCount": result.get("tablesCount", 0),
        "chartsCount": result.get("chartsCount", 0),
        "replacedPrevious": bool(previous_id),
        "attached": attached,
    }


@router.delete("/documents/{document_id}")
async def delete_document(
    document_id: str,
    user: UserRow = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Remove a file from the library: its chunks, its attachments in every chat, and the saved copy."""
    doc = crud.get_document(db, user.id, document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    await asyncio.to_thread(delete_document_chunks, document_id)
    crud.delete_document_row(db, doc)
    _remove_saved_copies(document_id)
    return {"ok": True}
