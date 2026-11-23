from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.session import get_db
from app.deps import get_current_user
from app.db.models import UserRow
from app.models.schemas import AuthSessionBody, UserProfile
from app.db import crud
from app.services.docling_parser import is_docling_available
from app.services.embeddings import embedding_backend
from app.services.ingest import get_active_parser_name
from app.services.llm import llm_available, vlm_available
from app.services.reranker import reranker_backend
from app.services.vectorstore import collection_count

router = APIRouter()


@router.get("/health")
def health():
    settings = get_settings()
    try:
        llm_ok = llm_available()
    except Exception:
        llm_ok = False
    return {
        "status": "ok",
        "mode": settings.raghive_mode,
        "profile": settings.raghive_profile,
        "strict": {
            "embeddings": settings.require_embeddings,
            "reranker": settings.require_reranker,
            "llm": settings.require_llm,
        },
        "semanticCache": settings.semantic_cache_enabled,
        "llm": llm_ok,
        "vlm": vlm_available(),
        "documentParser": get_active_parser_name(),
        "doclingInstalled": is_docling_available(),
        "embeddings": embedding_backend(),
        "reranker": reranker_backend(),
        "chromaChunks": collection_count(),
        "genModel": settings.gen_model_name,
        "vlmModel": settings.vlm_model_name,
        "inferenceUrl": settings.local_inference_url,
    }


@router.post("/auth/session", response_model=UserProfile)
def auth_session(
    body: AuthSessionBody,
    user: UserRow = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    row = crud.ensure_user(
        db,
        user.id,
        email=body.email or user.email,
        display_name=body.displayName or user.display_name,
        avatar_url=body.avatarUrl or user.avatar_url,
    )
    return crud.user_to_profile(row)
