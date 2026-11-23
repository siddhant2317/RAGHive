from __future__ import annotations

import json
import logging
from pathlib import Path
from datasets import load_dataset

logger = logging.getLogger("eval.prepare")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

DATA_DIR = Path(__file__).resolve().parent / "data"


def prepare_benchmark_queries(limit: int = 100) -> list[dict]:
    """
    Extract the top `limit` answerable multi-hop instances from yixuantt/MultiHopRAG.
    Prepares ground-truth answers, supporting gold facts, and document references.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_file = DATA_DIR / f"benchmark_top{limit}.json"

    logger.info(f"Loading queries from 'yixuantt/MultiHopRAG'...")
    ds = load_dataset("yixuantt/MultiHopRAG", "MultiHopRAG")["train"]

    selected: list[dict] = []
    type_counts: dict[str, int] = {}

    for item in ds:
        q_type = item.get("question_type") or "unknown"
        # Skip null queries (unanswerable questions) for core RAG retrieval & generation benchmarking
        if q_type == "null_query":
            continue

        query = item.get("query") or ""
        answer = item.get("answer") or ""
        raw_evidence = item.get("evidence_list") or []

        gold_facts: list[str] = []
        gold_urls: list[str] = []
        gold_titles: list[str] = []

        for ev in raw_evidence:
            if isinstance(ev, dict):
                fact = ev.get("fact") or ""
                url = ev.get("url") or ""
                title = ev.get("title") or ""
                if fact:
                    gold_facts.append(fact)
                if url:
                    gold_urls.append(url)
                if title:
                    gold_titles.append(title)
            elif isinstance(ev, str):
                gold_urls.append(ev)

        record = {
            "id": len(selected) + 1,
            "query": query,
            "question_type": q_type,
            "ground_truth": answer,
            "gold_facts": gold_facts,
            "gold_urls": list(set(gold_urls)),
            "gold_titles": list(set(gold_titles)),
            "gold_contexts": gold_facts if gold_facts else [answer],
        }

        selected.append(record)
        type_counts[q_type] = type_counts.get(q_type, 0) + 1

        if len(selected) >= limit:
            break

    logger.info(f"Selected {len(selected)} benchmark queries. Breakdown: {type_counts}")

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(selected, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved benchmark dataset to: {out_file}")
    return selected


if __name__ == "__main__":
    prepare_benchmark_queries(100)
