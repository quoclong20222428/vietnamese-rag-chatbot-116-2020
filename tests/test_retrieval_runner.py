"""Tests for the simplified retrieval benchmark entrypoint."""

from __future__ import annotations

import contextlib
import io
import unittest
from unittest.mock import patch

from scripts import run_retrieval
from scripts.test_retrieval import (
    _build_retriever,
    parse_args as parse_legacy_args,
)


class TestRetrievalRunner(unittest.TestCase):
    def test_loads_shared_defaults_and_allows_candidate_k_over_20(self):
        args = run_retrieval.parse_args(["--method", "hybrid"])
        self.assertEqual(args.candidate_k, 40)
        self.assertEqual(args.top_k, 20)
        self.assertEqual(args.rerank_top_k, 10)

    def test_cli_overrides_are_forwarded_to_existing_benchmark(self):
        for method in ("hnsw", "bm25", "hybrid"):
            with self.subTest(method=method):
                output = io.StringIO()
                with patch.object(
                    run_retrieval, "run_existing_benchmark", return_value=0
                ) as benchmark:
                    with contextlib.redirect_stdout(output):
                        result = run_retrieval.main(
                            [
                                "--method", method,
                                "--candidate-k", "40",
                                "--top-k", "20",
                                "--embedding-model", "jina-v3",
                                "--min-grade", "3",
                            ]
                        )

                self.assertEqual(result, 0)
                forwarded = benchmark.call_args.args[0]
                self.assertIn(method, forwarded)
                self.assertIn("40", forwarded)
                self.assertIn("jina-v3", forwarded)
                self.assertIn("3", forwarded)
                self.assertIn("evaluation_cutoffs: (3, 5, 10, 20)", output.getvalue())
                if method == "hybrid":
                    self.assertIn("candidate_k: 40", output.getvalue())
                    self.assertIn("--rerank", forwarded)
                else:
                    self.assertIn("candidate_k: not used", output.getvalue())

    def test_method_builders_receive_the_applicable_shared_settings(self):
        with (
            patch("scripts.retrievers.hnsw.Retriever") as hnsw_cls,
            patch("scripts.retrievers.bm25.BM25Retriever") as bm25_cls,
        ):
            _build_retriever("hnsw", "db-url", 80, 40, 60, "jina-v3")
            hnsw_cls.assert_called_once_with(
                database_url="db-url", model_name="jina-v3", ef_search=80
            )

            _build_retriever("bm25", "db-url", 80, 40, 60, "jina-v3")
            bm25_cls.assert_called_once_with(database_url="db-url")

            hybrid, _, _ = _build_retriever(
                "hybrid", "db-url", 80, 40, 60, "jina-v3"
            )
            self.assertEqual(hybrid.candidate_k, 40)
            self.assertEqual(hybrid.rrf_k, 60)
            self.assertEqual(hnsw_cls.call_count, 2)
            self.assertEqual(bm25_cls.call_count, 2)

    def test_no_rerank_override_disables_configured_hybrid_reranking(self):
        output = io.StringIO()
        with patch.object(
            run_retrieval, "run_existing_benchmark", return_value=0
        ) as benchmark:
            with contextlib.redirect_stdout(output):
                result = run_retrieval.main(
                    ["--method", "hybrid", "--no-rerank"]
                )
        self.assertEqual(result, 0)
        forwarded = benchmark.call_args.args[0]
        self.assertNotIn("--rerank", forwarded)
        self.assertIn("final_top_k: 20", output.getvalue())

    def test_top_k_over_20_is_rejected_by_both_cli_entrypoints(self):
        with self.assertRaises(SystemExit):
            run_retrieval.parse_args(["--method", "hnsw", "--top-k", "21"])
        with self.assertRaises(SystemExit):
            parse_legacy_args(["--method", "bm25", "--top-k", "21"])
        with self.assertRaises(SystemExit):
            run_retrieval.parse_args(
                ["--method", "hybrid", "--rerank-top-k", "21"]
            )

    def test_legacy_cli_retains_existing_benchmark_options(self):
        args = parse_legacy_args(
            [
                "--method", "hybrid",
                "--candidate-k", "40",
                "--top-k", "20",
                "--rrf-k", "60",
                "--ef-search", "80",
                "--rerank",
                "--rerank-top-k", "10",
            ]
        )
        self.assertEqual(args.candidate_k, 40)
        self.assertEqual(args.top_k, 20)
        self.assertTrue(args.rerank)


if __name__ == "__main__":
    unittest.main()
