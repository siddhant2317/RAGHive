"""Document library helpers: retrieval scope keys and the one-time legacy back-fill."""
from __future__ import annotations

import hashlib
import logging
from typing import Optional

from sqlalchemy import delete, select

from app.db.models import ChatDocumentRow, DocumentRow
from app.db.session import SessionLocal

logger = logging.getLogger(__name__)


def scope_key(doc_ids: Optional[list[str]]) -> Optional[str]:
    """Stable short id for a set of documents (None = unrestricted). Used to key the answer cache."""
    if doc_ids is None:
        return None
    joined = "|".join(sorted({str(d) for d in doc_ids}))
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()[:16]


def backfill_legacy_chunks() -> dict[str, int]:
    """Tag chunks uploaded before per-chunk document ids existed.

    Idempotent and additive: only chunks without a `doc_id` are touched, and only a
    `doc_id` key is added to their metadata. When one user uploaded the same filename
    more than once, the newest upload wins and the older duplicate library entries are
    removed (their chunks were already identical and shared by the same ids).
    """
    from app.services.vectorstore import stamp_doc_id

    stats = {"documents": 0, "chunks_tagged": 0, "duplicates_removed": 0}
    db = SessionLocal()
    try:
        rows = list(db.scalars(select(DocumentRow).order_by(DocumentRow.created_at)).all())
        newest: dict[tuple[str, str], DocumentRow] = {}
        for r in rows:
            newest[(r.user_id, r.filename)] = r  # later rows overwrite earlier ones

        for (_, filename), row in newest.items():
            tagged = stamp_doc_id(filename, row.id)
            stats["documents"] += 1
            stats["chunks_tagged"] += tagged

        for r in rows:
            if newest[(r.user_id, r.filename)] is not r:
                db.execute(delete(ChatDocumentRow).where(ChatDocumentRow.document_id == r.id))
                db.delete(r)
                stats["duplicates_removed"] += 1
        db.commit()
    finally:
        db.close()

    if stats["chunks_tagged"] or stats["duplicates_removed"]:
        logger.info("[library] legacy back-fill: %s", stats)
    return stats
