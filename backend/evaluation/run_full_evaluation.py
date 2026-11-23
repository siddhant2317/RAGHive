from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Target dedicated multihop corpus
os.environ["CHROMA_COLLECTION"] = "multihop_corpus"

from evaluation.ingest_multihop_corpus import ingest_multihop_corpus
from evaluation.prepare_dataset import prepare_benchmark_queries
from evaluation.pipeline_runner import run_pipeline_benchmark
from evaluation.evaluate_ragas import run_decoupled_evaluations

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval.master")


def main():
    parser = argparse.ArgumentParser(description="RAGHive MultiHop-RAG Evaluation Suite")
    parser.add_argument("--limit", type=int, default=100, help="Number of queries to evaluate (default: 100)")
    parser.add_argument("--skip-ingest", action="store_true", help="Skip corpus ingestion if already done")
    parser.add_argument("--skip-pipeline", action="store_true", help="Skip pipeline execution and evaluate existing output")
    args = parser.parse_args()

    limit = args.limit
    logger.info(f"=== Starting RAGHive MultiHopRAG Evaluation (Top {limit} Queries) ===")

    # Step 1: Ingest Corpus
    if not args.skip_ingest and not args.skip_pipeline:
        logger.info("\n--- [Step 1/5] Ingesting Corpus into ChromaDB collection 'multihop_corpus' ---")
        ingest_multihop_corpus(num_queries=limit, num_distractors=50, batch_size=100)
    else:
        logger.info("\n--- [Step 1/5] Skipping corpus ingestion ---")

    # Step 2: Prepare Top 100 Dataset
    logger.info(f"\n--- [Step 2/5] Preparing Top {limit} Benchmark Queries ---")
    prepare_benchmark_queries(limit=limit)

    # Step 3: Run RAGHive Pipeline Across Benchmark
    if not args.skip_pipeline:
        logger.info(f"\n--- [Step 3/5] Running RAGHive Pipeline across {limit} Queries ---")
        asyncio.run(run_pipeline_benchmark(limit=limit))
    else:
        logger.info("\n--- [Step 3/5] Skipping pipeline execution ---")

    # Step 4 & 5: Decoupled Ragas Evaluation & Reporting
    logger.info(f"\n--- [Step 4/5 & 5/5] Executing Decoupled Ragas Evaluation & Generating Reports ---")
    results = run_decoupled_evaluations(output_prefix=f"multihop_top{limit}")

    # Print summary report to terminal
    report_file = Path(__file__).resolve().parent / "reports" / f"multihop_top{limit}_REPORT.md"
    if report_file.exists():
        print("\n" + "=" * 70)
        print("EVALUATION COMPLETED SUCCESSFULLY")
        print("=" * 70 + "\n")
        with open(report_file, "r", encoding="utf-8") as f:
            print(f.read())
        print("=" * 70)


if __name__ == "__main__":
    main()
