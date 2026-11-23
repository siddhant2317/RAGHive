from __future__ import annotations

import hashlib
import logging
import os
import re
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ["CHROMA_COLLECTION"] = "multihop_corpus"

from datasets import load_dataset
from app.config import get_settings
get_settings.cache_clear()

from app.services.vectorstore import get_collection, upsert_chunks
from app.services.hybrid_retriever import get_bm25_index

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval.ingest")


def chunk_article(title: str, source: str, url: str, body: str, max_chars: int = 1200, overlap_chars: int = 150) -> list[dict]:
    """
    Split a news article into high-quality semantic paragraph chunks with clear provenance.
    """
    header = f"Title: {title}\nSource: {source}\nURL: {url}\n\n"
    # Split on double newlines / paragraph boundaries
    raw_paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    if not raw_paras:
        raw_paras = [body.strip()]

    chunks: list[dict] = []
    current_block: list[str] = []
    current_len = 0
    p_counter = 0

    for para in raw_paras:
        if current_len + len(para) > max_chars and current_block:
            p_counter += 1
            chunk_body = "\n\n".join(current_block)
            full_text = header + chunk_body
            chk_id = f"mhop-{hashlib.sha1((url + str(p_counter) + chunk_body[:60]).encode('utf-8')).hexdigest()[:12]}"
            chunks.append({
                "id": chk_id,
                "source": url,
                "page": p_counter,
                "text": full_text,
                "parent_id": chk_id,
                "parent_text": full_text,
                "child_index": 0,
                "is_child": False,
                "metadata": {
                    "source": url,
                    "url": url,
                    "title": title,
                    "news_source": source,
                    "page": p_counter,
                    "parent_id": chk_id,
                    "parent_text": full_text,
                    "is_table": False,
                }
            })
            # Overlap: keep the last paragraph
            current_block = [current_block[-1]] if len(current_block) > 1 and len(current_block[-1]) < overlap_chars * 2 else []
            current_len = sum(len(p) for p in current_block)

        current_block.append(para)
        current_len += len(para)

    if current_block:
        p_counter += 1
        chunk_body = "\n\n".join(current_block)
        full_text = header + chunk_body
        chk_id = f"mhop-{hashlib.sha1((url + str(p_counter) + chunk_body[:60]).encode('utf-8')).hexdigest()[:12]}"
        chunks.append({
            "id": chk_id,
            "source": url,
            "page": p_counter,
            "text": full_text,
            "parent_id": chk_id,
            "parent_text": full_text,
            "child_index": 0,
            "is_child": False,
            "metadata": {
                "source": url,
                "url": url,
                "title": title,
                "news_source": source,
                "page": p_counter,
                "parent_id": chk_id,
                "parent_text": full_text,
                "is_table": False,
            }
        })

    return chunks


def ingest_multihop_corpus(num_queries: int = 100, num_distractors: int = 50, batch_size: int = 100) -> int:
    """
    Ingest all gold articles required by the top `num_queries` benchmark queries,
    plus `num_distractors` random news articles to maintain realistic retrieval challenge.
    """
    logger.info("Connecting to ChromaDB collection 'multihop_corpus'...")
    col = get_collection(force_reload=True, collection_name="multihop_corpus")

    # 1. Identify all gold URLs for the top queries
    logger.info("Extracting required gold URLs for the top queries...")
    queries_ds = load_dataset("yixuantt/MultiHopRAG", "MultiHopRAG")["train"]
    non_null_queries = [item for item in queries_ds if item.get("question_type") != "null_query"][:num_queries]

    required_urls: set[str] = set()
    for item in non_null_queries:
        for ev in item.get("evidence_list") or []:
            if isinstance(ev, dict) and ev.get("url"):
                required_urls.add(ev["url"])
            elif isinstance(ev, str):
                required_urls.add(ev)

    logger.info(f"Targeting {len(required_urls)} gold articles for {num_queries} queries.")

    # 2. Filter corpus to include all gold articles + distractors
    logger.info("Filtering corpus articles...")
    corpus_ds = load_dataset("yixuantt/MultiHopRAG", "corpus")["train"]

    selected_articles: list[dict] = []
    distractor_count = 0

    for item in corpus_ds:
        url = item.get("url") or ""
        if url in required_urls:
            selected_articles.append(item)
        elif distractor_count < num_distractors:
            selected_articles.append(item)
            distractor_count += 1

    logger.info(f"Selected {len(selected_articles)} total articles ({len(required_urls)} gold + {distractor_count} distractors).")

    # 3. Clean and reset collection
    try:
        import chromadb
        settings = get_settings()
        client = chromadb.PersistentClient(path=settings.chroma_path)
        client.delete_collection("multihop_corpus")
        logger.info("Reset collection 'multihop_corpus' for clean benchmarking.")
    except Exception:
        pass

    col = get_collection(force_reload=True, collection_name="multihop_corpus")

    # 4. Chunk and upsert
    all_chunks: list[dict] = []
    total_upserted = 0

    for idx, item in enumerate(selected_articles, 1):
        title = item.get("title") or "Untitled"
        body = item.get("body") or ""
        url = item.get("url") or f"doc_{idx}"
        source = item.get("source") or "News"

        chunks = chunk_article(title=title, source=source, url=url, body=body)
        all_chunks.extend(chunks)

        if len(all_chunks) >= batch_size:
            logger.info(f"Embedding and upserting batch of {len(all_chunks)} chunks (article {idx}/{len(selected_articles)})...")
            upsert_chunks(all_chunks, collection_name="multihop_corpus")
            total_upserted += len(all_chunks)
            all_chunks = []

    if all_chunks:
        logger.info(f"Upserting final batch of {len(all_chunks)} chunks...")
        upsert_chunks(all_chunks, collection_name="multihop_corpus")
        total_upserted += len(all_chunks)

    final_count = col.count()
    logger.info(f"Ingestion complete! Total indexed chunks in 'multihop_corpus': {final_count}")
    get_bm25_index().invalidate()
    return final_count


if __name__ == "__main__":
    ingest_multihop_corpus(num_queries=100, num_distractors=50)
