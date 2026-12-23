"""Run queries and compute benchmark aggregates.

Evaluation is based on EvalQueryV2 graded chunk-level ground truth. All metrics
are computed over answerable queries only; OOS / invalid queries are reported
separately.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

if __package__ and __package__.startswith("scripts."):
    from ..config import EVALUATION_CUTOFFS, validate_evaluation_top_k
else:
    from config import EVALUATION_CUTOFFS, validate_evaluation_top_k

from .eval_queries_v2 import EvalQueryV2
from .metrics import (
    _get_chunk_id,
    compute_hit_at_k_v2,
    compute_mrr_v2,
    compute_ndcg_at_k,
    compute_precision_at_k_v2,
    compute_recall_at_k_v2,
)


@dataclass
class QueryEvalRecordV2:
    """Per-query evaluation record for EvalQueryV2."""

    index: int
    total: int
    query: EvalQueryV2
    results: list[Any]
    error: str | None = None
    best_score: float | None = None
    diagnostics: dict[str, Any] | None = None
    hit3: float | None = None
    hit5: float | None = None
    hit10: float | None = None
    hit20: float | None = None
    recall3: float | None = None
    recall5: float | None = None
    recall10: float | None = None
    recall20: float | None = None
    precision3: float | None = None
    precision5: float | None = None
    precision10: float | None = None
    precision20: float | None = None
    mrr: float | None = None
    ndcg3: float | None = None
    ndcg5: float | None = None
    ndcg10: float | None = None
    ndcg20: float | None = None
    first_relevant_rank: int | None = None


def _metric_names() -> tuple[str, ...]:
    return (
        *(f"Hit@{cutoff}" for cutoff in EVALUATION_CUTOFFS),
        *(f"Recall@{cutoff}" for cutoff in EVALUATION_CUTOFFS),
        *(f"Precision@{cutoff}" for cutoff in EVALUATION_CUTOFFS),
        "MRR",
        *(f"nDCG@{cutoff}" for cutoff in EVALUATION_CUTOFFS),
    )


def _record_field(metric_name: str) -> str:
    if metric_name == "MRR":
        return "mrr"
    name, cutoff = metric_name.split("@")
    return f"{name.lower()}{cutoff}"


def evaluate_query_v2(
    query: EvalQueryV2,
    index: int,
    total: int,
    retriever: Any,
    top_k: int,
    min_grade: int = 2,
) -> QueryEvalRecordV2:
    """Run one EvalQueryV2 query and return a filled evaluation record."""
    validate_evaluation_top_k(top_k)
    error: str | None = None
    results: list[Any] = []
    try:
        results = retriever.retrieve(query.query, top_k=top_k)
    except Exception as exc:
        error = str(exc)
    diagnostics = getattr(retriever, "last_diagnostics", None)
    record = QueryEvalRecordV2(
        index=index,
        total=total,
        query=query,
        results=results,
        error=error,
        best_score=results[0].score if results else None,
        diagnostics=diagnostics if isinstance(diagnostics, dict) else None,
    )

    if not query.is_answerable or not query.relevant_chunks:
        return record

    qualified_ids = {
        chunk_id
        for chunk_id, grade in query.relevant_chunks.items()
        if grade >= min_grade
    }
    record.first_relevant_rank = next(
        (
            rank
            for rank, result in enumerate(results, start=1)
            if _get_chunk_id(result) in qualified_ids
        ),
        None,
    )

    for cutoff in EVALUATION_CUTOFFS:
        setattr(
            record,
            f"hit{cutoff}",
            compute_hit_at_k_v2(results, query.relevant_chunks, cutoff, min_grade),
        )
        setattr(
            record,
            f"recall{cutoff}",
            compute_recall_at_k_v2(results, query.relevant_chunks, cutoff, min_grade),
        )
        setattr(
            record,
            f"precision{cutoff}",
            compute_precision_at_k_v2(results, query.relevant_chunks, cutoff, min_grade),
        )
        setattr(
            record,
            f"ndcg{cutoff}",
            compute_ndcg_at_k(results, query.relevant_chunks, cutoff),
        )
    record.mrr = compute_mrr_v2(results, query.relevant_chunks, min_grade)
    return record


def run_evaluation_v2(
    queries: list[EvalQueryV2],
    retriever: Any,
    top_k: int,
    min_grade: int = 2,
) -> dict[str, Any]:
    """Run the V2 evaluation and return aggregate metrics."""
    validate_evaluation_top_k(top_k)

    records: list[QueryEvalRecordV2] = []
    total = len(queries)
    metric_names = _metric_names()
    global_metrics: dict[str, list[float]] = defaultdict(list)
    category_metrics: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    difficulty_metrics: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    unanswerable_by_category: dict[str, list[QueryEvalRecordV2]] = defaultdict(list)
    oos_invalid_records: list[QueryEvalRecordV2] = []
    evaluated_count = 0

    for index, query in enumerate(queries, start=1):
        record = evaluate_query_v2(query, index, total, retriever, top_k, min_grade)
        records.append(record)

        print("-" * 60)
        print(
            f"[{index:03d}/{total:03d}] "
            f"[{query.category.upper()}/{query.difficulty.upper()}] {query.description}"
        )
        print(f"  Q: {query.query}")

        if not query.is_answerable:
            oos_invalid_records.append(record)
            unanswerable_by_category[query.category].append(record)

        if record.error:
            print(f"  [ERROR] {record.error}")
            continue
        if not query.is_answerable:
            top1_id = _get_chunk_id(record.results[0]) if record.results else None
            print(f"  [UNANSWERABLE] top-1 chunk: {top1_id or 'N/A'}")
            continue
        if not query.relevant_chunks:
            continue

        evaluated_count += 1
        for metric_name in metric_names:
            value = getattr(record, _record_field(metric_name))
            if value is not None:
                global_metrics[metric_name].append(value)
                category_metrics[query.category][metric_name].append(value)
                difficulty_metrics[query.difficulty][metric_name].append(value)

        print(
            f"  nDCG@5={record.ndcg5:.3f}  Recall@5={record.recall5:.3f}  "
            f"MRR={record.mrr:.3f}  "
            f"First-relevant-rank={record.first_relevant_rank or 'NOT FOUND'}"
        )

    def average(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    per_category = {
        category: {
            "count": len(values.get("Hit@3", [])),
            **{name: average(values.get(name, [])) for name in metric_names},
        }
        for category, values in sorted(category_metrics.items())
    }
    per_difficulty = {
        difficulty: {
            "count": len(difficulty_metrics[difficulty].get("Hit@3", [])),
            **{
                name: average(values)
                for name, values in sorted(difficulty_metrics[difficulty].items())
            },
        }
        for difficulty in ("easy", "medium", "hard")
        if difficulty in difficulty_metrics
    }
    oos_invalid = {
        category: {
            "count": len(category_records),
            "retrieval_errors": sum(bool(record.error) for record in category_records),
            "queries_with_results": sum(bool(record.results) for record in category_records),
            "records": category_records,
        }
        for category, category_records in sorted(unanswerable_by_category.items())
    }

    valid_top1 = [record.best_score for record in records if record.best_score is not None]
    metrics: dict[str, Any] = {
        "evaluated_queries": evaluated_count,
        "total_queries": total,
        "unanswerable_queries": len(oos_invalid_records),
        "query_records": records,
        "oos_invalid_records": oos_invalid_records,
        "oos_invalid": oos_invalid,
        "per_category": per_category,
        "per_difficulty": per_difficulty,
        "Average_top1_similarity": average(valid_top1),
        "Average_top1_score": average(valid_top1),
        "errors": [
            (record.index, record.query.query, record.error)
            for record in records
            if record.error
        ],
        "min_grade": min_grade,
        "evaluation_cutoffs": EVALUATION_CUTOFFS,
    }
    if evaluated_count:
        metrics.update(
            {
                name: average(values)
                for name, values in global_metrics.items()
            }
        )
    return metrics
