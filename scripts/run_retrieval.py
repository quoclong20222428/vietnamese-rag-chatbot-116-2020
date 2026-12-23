"""Run the retrieval benchmark with the shared project configuration."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.config import (
    CANDIDATE_K,
    EMBEDDING_MODEL,
    EF_SEARCH,
    EVALUATION_CUTOFFS,
    MIN_GRADE,
    RERANK_ENABLED,
    RERANK_MODEL,
    RERANK_TOP_K,
    RRF_K,
    TOP_K,
    validate_evaluation_top_k,
)
from scripts.test_retrieval import main as run_existing_benchmark


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the HNSW, BM25, or Hybrid retrieval evaluation."
    )
    parser.add_argument(
        "--method",
        required=True,
        choices=("hnsw", "bm25", "hybrid"),
        help="Retrieval algorithm to benchmark.",
    )
    parser.add_argument("--embedding-model", default=None, metavar="MODEL")
    parser.add_argument("--candidate-k", type=int, default=CANDIDATE_K, metavar="N")
    parser.add_argument("--top-k", type=int, default=TOP_K, metavar="N")
    parser.add_argument("--rrf-k", type=int, default=RRF_K, metavar="N")
    parser.add_argument("--ef-search", type=int, default=EF_SEARCH, metavar="N")
    parser.add_argument("--min-grade", type=int, default=MIN_GRADE, metavar="G")
    rerank_group = parser.add_mutually_exclusive_group()
    rerank_group.add_argument("--rerank", dest="rerank", action="store_true")
    rerank_group.add_argument("--no-rerank", dest="rerank", action="store_false")
    parser.set_defaults(rerank=None)
    parser.add_argument("--rerank-model", default=RERANK_MODEL, metavar="MODEL")
    parser.add_argument(
        "--rerank-top-k", type=int, default=RERANK_TOP_K, metavar="N"
    )
    args = parser.parse_args(argv)
    try:
        validate_evaluation_top_k(args.top_k)
        if args.rerank_top_k is not None:
            validate_evaluation_top_k(args.rerank_top_k, name="rerank_top_k")
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    embedding_model = (
        args.embedding_model
        or os.environ.get("EMBEDDING_MODEL")
        or EMBEDDING_MODEL
    )
    rerank_enabled = RERANK_ENABLED if args.rerank is None else args.rerank
    active_rerank = args.method == "hybrid" and rerank_enabled
    final_top_k = args.rerank_top_k if active_rerank else args.top_k

    effective_config = {
        "method": args.method,
        "embedding_model": embedding_model if args.method != "bm25" else "not used",
        "candidate_k": args.candidate_k if args.method == "hybrid" else "not used",
        "top_k": args.top_k,
        "final_top_k": final_top_k,
        "rrf_k": args.rrf_k if args.method == "hybrid" else "not used",
        "ef_search": args.ef_search if args.method in ("hnsw", "hybrid") else "not used",
        "rerank_enabled": active_rerank,
        "rerank_model": args.rerank_model if active_rerank else "not used",
        "rerank_top_k": args.rerank_top_k if active_rerank else "not used",
        "min_grade": args.min_grade,
        "evaluation_cutoffs": EVALUATION_CUTOFFS,
    }
    print("Retrieval benchmark configuration:")
    for name, value in effective_config.items():
        print(f"  {name}: {value}")

    legacy_args = [
        "--method", args.method,
        "--embedding-model", embedding_model,
        "--top-k", str(args.top_k),
        "--ef-search", str(args.ef_search),
        "--candidate-k", str(args.candidate_k),
        "--rrf-k", str(args.rrf_k),
        "--rerank-model", args.rerank_model,
        "--rerank-top-k", str(args.rerank_top_k),
        "--min-grade", str(args.min_grade),
    ]
    if active_rerank:
        legacy_args.append("--rerank")
    return run_existing_benchmark(legacy_args)


if __name__ == "__main__":
    raise SystemExit(main())
