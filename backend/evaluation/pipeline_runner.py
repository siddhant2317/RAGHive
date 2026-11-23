from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Target the multihop corpus
os.environ["CHROMA_COLLECTION"] = "multihop_corpus"

from app.config import get_settings
get_settings.cache_clear()

from app.services.pipeline import run_query_stream, resume_stream
from app.services.serialization import load_state

logger = logging.getLogger("eval.runner")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

DATA_DIR = Path(__file__).resolve().parent / "data"


async def execute_query(query: str, strictness: str = "standard") -> dict[str, Any]:
    """
    Execute a single query through the RAGHive streaming pipeline.
    If the Planner triggers HITL pause, auto-approves so batch evaluation proceeds smoothly.
    """
    retrieved_contexts: list[str] = []
    retrieved_sources: list[str] = []
    planner_sub_questions: list[str] = []
    answer_tokens: list[str] = []
    paused_state: dict | None = None
    extractor_metrics: dict = {}
    internal_faithfulness: float | None = None

    async for event in run_query_stream(query, strictness=strictness):
        etype = event.get("type")

        if etype == "planner_result":
            pdata = event.get("data") or {}
            steps = pdata.get("steps") or []
            planner_sub_questions = [s.get("text") or s.get("question") or str(s) for s in steps]

        elif etype == "paused":
            # HITL paused - grab state to auto-resume
            paused_state = event.get("state") or {}

        elif etype == "extractor_result":
            edata = event.get("data") or {}
            for sq in edata.get("subQueries") or []:
                for chk in sq.get("chunks") or []:
                    if chk.get("keptForReasoning"):
                        txt = chk.get("text") or chk.get("parent_text") or ""
                        src = chk.get("sourceDocument") or chk.get("source") or ""
                        if txt and txt not in retrieved_contexts:
                            retrieved_contexts.append(txt)
                            retrieved_sources.append(src)
            extractor_metrics = {
                "hitRate": edata.get("hitRate", 0.0),
                "mrr": edata.get("mrr", 0.0),
                "contextPrecision": edata.get("contextPrecision", 0.0),
            }

        elif etype == "token":
            answer_tokens.append(event.get("data") or "")

        elif etype == "qa_result":
            qdata = event.get("data") or {}
            internal_faithfulness = qdata.get("faithfulnessScore")

    # If paused for HITL, auto-approve and finish stream
    if paused_state:
        logger.info(f"Auto-approving HITL paused plan for query: {query[:45]}...")
        state_obj = load_state(paused_state)
        async for event in resume_stream(state_obj, {"approve": True}):
            etype = event.get("type")
            if etype == "extractor_result":
                edata = event.get("data") or {}
                for sq in edata.get("subQueries") or []:
                    for chk in sq.get("chunks") or []:
                        if chk.get("keptForReasoning"):
                            txt = chk.get("text") or chk.get("parent_text") or ""
                            src = chk.get("sourceDocument") or chk.get("source") or ""
                            if txt and txt not in retrieved_contexts:
                                retrieved_contexts.append(txt)
                                retrieved_sources.append(src)
                extractor_metrics = {
                    "hitRate": edata.get("hitRate", 0.0),
                    "mrr": edata.get("mrr", 0.0),
                    "contextPrecision": edata.get("contextPrecision", 0.0),
                }
            elif etype == "token":
                answer_tokens.append(event.get("data") or "")
            elif etype == "qa_result":
                qdata = event.get("data") or {}
                internal_faithfulness = qdata.get("faithfulnessScore")

    final_answer = "".join(answer_tokens).strip()

    return {
        "planner_sub_questions": planner_sub_questions,
        "retrieved_contexts": retrieved_contexts,
        "retrieved_sources": retrieved_sources,
        "generated_answer": final_answer,
        "internal_faithfulness": internal_faithfulness,
        "extractor_metrics": extractor_metrics,
    }


async def run_pipeline_benchmark(
    benchmark_file: Path | None = None,
    output_file: Path | None = None,
    limit: int = 100,
) -> list[dict]:
    """
    Run all benchmark queries through the RAGHive pipeline and record outputs.
    Supports incremental checkpointing.
    """
    if benchmark_file is None:
        benchmark_file = DATA_DIR / f"benchmark_top{limit}.json"
    if output_file is None:
        output_file = DATA_DIR / f"pipeline_run_output_top{limit}.json"

    with open(benchmark_file, "r", encoding="utf-8") as f:
        records: list[dict] = json.load(f)

    records = records[:limit]
    completed_results: list[dict] = []

    # Check for existing checkpoint
    if output_file.exists():
        try:
            with open(output_file, "r", encoding="utf-8") as f:
                completed_results = json.load(f)
            logger.info(f"Loaded existing checkpoint with {len(completed_results)} completed queries.")
        except Exception:
            completed_results = []

    done_ids = {r["id"] for r in completed_results}

    for idx, item in enumerate(records, 1):
        if item["id"] in done_ids:
            continue

        q_id = item["id"]
        query = item["query"]
        logger.info(f"[{idx}/{len(records)}] Running Query #{q_id} ({item.get('question_type')}): '{query[:60]}...'")

        try:
            pipeline_out = await execute_query(query, strictness="standard")
            record_res = {
                "id": q_id,
                "query": query,
                "question_type": item.get("question_type"),
                "ground_truth": item.get("ground_truth"),
                "gold_facts": item.get("gold_facts", []),
                "gold_urls": item.get("gold_urls", []),
                "planner_sub_questions": pipeline_out["planner_sub_questions"],
                "retrieved_contexts": pipeline_out["retrieved_contexts"],
                "retrieved_sources": pipeline_out["retrieved_sources"],
                "generated_answer": pipeline_out["generated_answer"],
                "internal_faithfulness": pipeline_out["internal_faithfulness"],
                "extractor_metrics": pipeline_out["extractor_metrics"],
            }
            completed_results.append(record_res)

            # Checkpoint save
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(completed_results, f, indent=2, ensure_ascii=False)

            # Prevent Groq RPM burst
            await asyncio.sleep(1.0)

        except Exception as exc:
            logger.error(f"Error on query #{q_id}: {exc}", exc_info=True)
            # Add partial entry so evaluation does not crash
            completed_results.append({
                "id": q_id,
                "query": query,
                "question_type": item.get("question_type"),
                "ground_truth": item.get("ground_truth"),
                "gold_facts": item.get("gold_facts", []),
                "gold_urls": item.get("gold_urls", []),
                "planner_sub_questions": [],
                "retrieved_contexts": [],
                "retrieved_sources": [],
                "generated_answer": f"ERROR: {exc}",
                "internal_faithfulness": 0.0,
                "extractor_metrics": {"hitRate": 0.0, "mrr": 0.0, "contextPrecision": 0.0},
            })

    logger.info(f"Pipeline run finished for {len(completed_results)} queries. Output saved to {output_file}")
    return completed_results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()
    asyncio.run(run_pipeline_benchmark(limit=args.limit))
