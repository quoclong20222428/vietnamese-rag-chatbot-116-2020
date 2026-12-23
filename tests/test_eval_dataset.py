"""Deterministic unit and integrity tests for EvalQueryV2.

Validates EvalQueryV2 against data/processed/legal_chunks.jsonl without any
LLM call, external API, database connection, or live retrieval execution.

Run from the repository root::

    python -m unittest tests/test_eval_dataset.py -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evaluation import eval_queries_v2 as eq  # noqa: E402
import test_retrieval  # noqa: E402

CHUNKS_PATH = REPO_ROOT / "data" / "processed" / "legal_chunks.jsonl"
EVAL_SOURCE_PATH = SCRIPTS_DIR / "evaluation" / "eval_queries_v2.py"


class TestEvalQueryV2Integrity(unittest.TestCase):
    """All 12 deterministic validation rules against the real corpus."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.corpus: dict[str, dict] = {}
        with CHUNKS_PATH.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    cls.corpus[row["chunk_id"]] = row
        cls.queries = eq.EVAL_QUERIES_V2

    def test_01_all_chunk_ids_exist_in_corpus(self) -> None:
        missing = []
        for q in self.queries:
            for cid in q.relevant_chunks:
                if cid not in self.corpus:
                    missing.append((q.query_id, cid))
        self.assertEqual(missing, [], f"Missing chunk IDs in corpus: {missing}")

    def test_02_unique_non_empty_query_ids(self) -> None:
        ids = [q.query_id for q in self.queries]
        self.assertTrue(all(isinstance(qid, str) and qid.strip() for qid in ids))
        self.assertEqual(len(ids), len(set(ids)), "Duplicate query_id detected")

    def test_03_no_duplicate_dict_keys_in_source_ast(self) -> None:
        errors = eq._check_duplicate_relevant_chunk_keys_ast(EVAL_SOURCE_PATH)
        self.assertEqual(errors, [], f"Duplicate relevant_chunks keys in AST: {errors}")

    def test_04_schema_and_types_valid(self) -> None:
        for q in self.queries:
            self.assertIsInstance(q.query, str)
            self.assertTrue(q.query.strip())
            self.assertIsInstance(q.description, str)
            self.assertIsInstance(q.is_answerable, bool)
            self.assertIsInstance(q.relevant_chunks, dict)
            self.assertIsInstance(q.relevant_documents, list)
            self.assertIsInstance(q.requires_multi_chunk, bool)
            self.assertIsInstance(q.requires_multi_document, bool)
            self.assertIsInstance(q.requires_verification, bool)
            self.assertIsInstance(q.notes, str)
            self.assertEqual(
                len(q.relevant_documents),
                len(set(q.relevant_documents)),
                f"Duplicate relevant_documents in {q.query_id}",
            )

    def test_05_grades_only_in_1_2_3(self) -> None:
        for q in self.queries:
            for cid, grade in q.relevant_chunks.items():
                self.assertNotIsInstance(grade, bool)
                self.assertIsInstance(grade, int)
                self.assertIn(grade, (1, 2, 3), f"{q.query_id}: bad grade {grade} for {cid}")

    def test_06_answerable_queries_have_grade_ge_2_evidence(self) -> None:
        for q in self.queries:
            if q.is_answerable:
                self.assertNotIn(q.category, eq.UNANSWERABLE_CATEGORIES)
                self.assertTrue(q.relevant_chunks, f"{q.query_id}: empty relevant_chunks")
                g23 = [cid for cid, g in q.relevant_chunks.items() if g >= 2]
                self.assertGreaterEqual(
                    len(g23), 1, f"{q.query_id}: no chunk with grade >= 2"
                )

    def test_07_unanswerable_queries_follow_empty_ground_truth_contract(self) -> None:
        unanswerable = [q for q in self.queries if not q.is_answerable]
        self.assertGreaterEqual(len(unanswerable), 5)
        for q in unanswerable:
            self.assertIn(q.category, eq.UNANSWERABLE_CATEGORIES)
            self.assertEqual(q.relevant_chunks, {}, f"{q.query_id} has chunks")
            self.assertEqual(q.relevant_documents, [], f"{q.query_id} has docs")
            self.assertFalse(q.requires_multi_chunk)
            self.assertFalse(q.requires_multi_document)
            self.assertEqual(q.legal_version_scope, "not_applicable")

    def test_08_relevant_documents_synchronized_with_corpus_sources(self) -> None:
        for q in self.queries:
            actual_docs = {
                self.corpus[cid]["document_title"] for cid in q.relevant_chunks
            }
            self.assertEqual(
                set(q.relevant_documents),
                actual_docs,
                f"{q.query_id}: relevant_documents mismatch",
            )

    def test_09_multi_document_and_multi_chunk_flags_consistent(self) -> None:
        for q in self.queries:
            official_g23 = {
                self.corpus[cid]["document_title"]
                for cid, g in q.relevant_chunks.items()
                if g >= 2 and self.corpus[cid]["document_title"] in eq.OFFICIAL_LEGAL_DOCUMENTS
            }
            self.assertEqual(
                q.requires_multi_document,
                len(official_g23) >= 2,
                f"{q.query_id}: requires_multi_document mismatch ({official_g23})",
            )
            if q.requires_multi_chunk:
                g23_count = sum(1 for g in q.relevant_chunks.values() if g >= 2)
                self.assertGreaterEqual(
                    g23_count, 2, f"{q.query_id}: requires_multi_chunk=True but <2 g>=2 chunks"
                )

    def test_10_no_obsolete_or_invalid_chunk_ids(self) -> None:
        offending = []
        for q in self.queries:
            for cid in q.relevant_chunks:
                if cid in eq.OBSOLETE_CHUNK_IDS:
                    offending.append((q.query_id, cid))
        self.assertEqual(offending, [], f"Obsolete chunk IDs present: {offending}")

    def test_11_corpus_validator_passes_and_reports_known_corpus_warnings(self) -> None:
        summary = eq.validate_dataset_against_corpus(
            self.queries,
            chunks_path=CHUNKS_PATH,
            eval_source_path=EVAL_SOURCE_PATH,
        )
        self.assertEqual(summary["total_queries"], len(self.queries))
        self.assertGreater(summary["total_judgments"], 400)
        self.assertIsInstance(summary["corpus_warnings"], list)
        # Known corpus-only bugs (reported, not modified) should still surface.
        warning_text = "\n".join(summary["corpus_warnings"])
        self.assertIn("116-2020-ND-CP-dieu-5-khoan-2-diem-a", warning_text)

    def test_12_metadata_enums_valid(self) -> None:
        for q in self.queries:
            self.assertIn(q.category, eq.CATEGORIES)
            self.assertIn(q.difficulty, eq.DIFFICULTIES)
            self.assertIn(q.legal_version_scope, eq.LEGAL_VERSION_SCOPES)
            self.assertIn(q.review_status, eq.REVIEW_STATUSES)

    def test_13_critical_fixed_queries_ground_truth(self) -> None:
        by_id = {q.query_id: q for q in self.queries}
        # Q071 / MC-11: renamed chunk IDs restored + qa-013 added
        mc11 = by_id["MC-11"].relevant_chunks
        for cid in (
            "116-2020-ND-CP-dieu-5-khoan-2-diem-a",
            "116-2020-ND-CP-dieu-5-khoan-2-diem-b",
            "116-2020-ND-CP-dieu-5-khoan-2-diem-c",
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-013",
        ):
            self.assertIn(cid, mc11)
        # Q094 / CQ-09: fabricated diem-c removed
        self.assertNotIn("116-2020-ND-CP-dieu-2-khoan-2-diem-c", by_id["CQ-09"].relevant_chunks)
        # Q046 / C-11: ND60 K7 right to sue replaces K6 KBNN deposit
        c11 = by_id["C-11"].relevant_chunks
        self.assertNotIn("60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-6", c11)
        self.assertEqual(c11["60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-7"], 3)
        # Q032 / S-17: ND60 K4 + ND116 K3 present
        s17 = by_id["S-17"].relevant_chunks
        self.assertEqual(s17["60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-4"], 3)
        self.assertEqual(s17["116-2020-ND-CP-dieu-9-khoan-3"], 2)
        # Q082 / MD-07: ND60/ND116 Dieu 6 K2 Diem c pair present
        md07 = by_id["MD-07"].relevant_chunks
        self.assertEqual(md07["60-2025-ND-CP-dieu-1-khoan-5-sua-doi-bo-sung-dieu-6-khoan-2-diem-c"], 3)
        self.assertEqual(md07["116-2020-ND-CP-dieu-6-khoan-2-diem-c"], 2)
        # Q034 / S-19: Dieu 2 K2 Diem a + LGD Dieu 47 K1 Diem c added; Dieu 6 K1 Diem c removed
        s19 = by_id["S-19"].relevant_chunks
        self.assertEqual(s19["116-2020-ND-CP-dieu-2-khoan-2-diem-a"], 3)
        self.assertEqual(s19["LUAT-GIAO-DUC-2019-dieu-47-khoan-1-diem-c"], 2)
        self.assertNotIn("116-2020-ND-CP-dieu-6-khoan-1-diem-c", s19)
        # Manual review items explicitly tagged and retained (never silently deleted)
        for qid in ("S-16", "C-18", "C-22", "MD-10", "CQ-05", "CQ-06"):
            self.assertEqual(by_id[qid].review_status, "MANUAL_REVIEW")


class TestValidatorFailureModes(unittest.TestCase):
    """Negative tests confirming deterministic validator catches violations."""

    def _sample_valid(self) -> eq.EvalQueryV2:
        return eq.EvalQueryV2(
            query_id="T-01",
            query="Thời hạn áp dụng là gì?",
            description="Sample query",
            category="exact",
            difficulty="easy",
            is_answerable=True,
            relevant_chunks={"116-2020-ND-CP-dieu-2-khoan-1": 3},
            relevant_documents=[eq._ND116],
            legal_version_scope="original_2020",
        )

    def test_detects_missing_chunk_id(self) -> None:
        bad = self._sample_valid()
        bad.relevant_chunks = {"does-not-exist-chunk": 3}
        with self.assertRaisesRegex(ValueError, "does-not-exist-chunk"):
            eq.validate_dataset_against_corpus([bad], chunks_path=CHUNKS_PATH)

    def test_detects_obsolete_chunk_id(self) -> None:
        bad = self._sample_valid()
        bad.relevant_chunks = {"116-2020-ND-CP-dieu-5-khoan-1-diem-c": 3}
        with self.assertRaisesRegex(ValueError, "Obsolete chunk_id"):
            eq.validate_dataset_against_corpus([bad], chunks_path=CHUNKS_PATH)

    def test_detects_duplicate_query_id(self) -> None:
        q1 = self._sample_valid()
        q2 = self._sample_valid()
        with self.assertRaisesRegex(ValueError, "Duplicate query_id"):
            eq.validate_dataset_against_corpus([q1, q2], chunks_path=CHUNKS_PATH)

    def test_detects_duplicate_dict_key_via_ast(self) -> None:
        bad_src = (
            'EVAL = [EvalQueryV2(\n'
            '    query_id="AST-1",\n'
            '    relevant_chunks={"chunk-a": 3, "chunk-a": 2},\n'
            ')]\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad_eval.py"
            p.write_text(bad_src, encoding="utf-8")
            errs = eq._check_duplicate_relevant_chunk_keys_ast(p)
            self.assertEqual(len(errs), 1)
            self.assertIn("AST-1", errs[0])
            self.assertIn("chunk-a", errs[0])

    def test_detects_grade_1_only_answerable_query(self) -> None:
        bad = self._sample_valid()
        bad.relevant_chunks = {"116-2020-ND-CP-dieu-2-khoan-1": 1}
        with self.assertRaisesRegex(ValueError, "grade >= 2"):
            eq.validate_dataset_against_corpus([bad], chunks_path=CHUNKS_PATH)

    def test_detects_invalid_grade_in_dataclass(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid grade"):
            eq.EvalQueryV2(
                query_id="BAD-G",
                query="Test?",
                description="Test",
                category="exact",
                difficulty="easy",
                is_answerable=True,
                relevant_chunks={"116-2020-ND-CP-dieu-2-khoan-1": 0},
                relevant_documents=[eq._ND116],
            )

    def test_detects_unanswerable_with_ground_truth(self) -> None:
        with self.assertRaisesRegex(ValueError, "relevant_chunks"):
            eq.EvalQueryV2(
                query_id="BAD-OOS",
                query="Out of scope?",
                description="Test",
                category="out_of_scope",
                difficulty="easy",
                is_answerable=False,
                relevant_chunks={"116-2020-ND-CP-dieu-2-khoan-1": 2},
                relevant_documents=[],
            )

    def test_detects_relevant_documents_mismatch(self) -> None:
        bad = self._sample_valid()
        bad.relevant_documents = [eq._ND116, eq._ND60]
        with self.assertRaisesRegex(ValueError, "relevant_documents mismatch"):
            eq.validate_dataset_against_corpus([bad], chunks_path=CHUNKS_PATH)

    def test_detects_requires_multi_document_mismatch(self) -> None:
        bad = self._sample_valid()
        bad.requires_multi_document = True
        with self.assertRaisesRegex(ValueError, "requires_multi_document"):
            eq.validate_dataset_against_corpus([bad], chunks_path=CHUNKS_PATH)

    def test_pre_benchmark_gate_fails_fast_before_db_access(self) -> None:
        with (
            patch.object(
                test_retrieval,
                "validate_dataset_against_corpus",
                side_effect=ValueError("[BAD-1] Missing chunk_id 'x'"),
            ),
            patch.object(test_retrieval, "_get_database_url") as mock_db,
            patch.object(sys, "argv", ["test_retrieval.py"]),
        ):
            rc = test_retrieval.main()
        self.assertEqual(rc, 1)
        mock_db.assert_not_called()


if __name__ == "__main__":
    unittest.main()
