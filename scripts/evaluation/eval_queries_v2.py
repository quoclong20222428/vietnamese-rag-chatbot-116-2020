"""Comprehensive retrieval evaluation dataset -- graded chunk-level ground truth.

Corpus: 618 chunks from 4 sources
  - Nghi dinh 116/2020/ND-CP          (72 chunks, legal_text)
  - Nghi dinh 60/2025/ND-CP           (54 chunks, legal_text)
  - Luat Giao duc 2019                 (461 chunks, legal_text)
  - Hoi dap Nghi dinh 116/2020/ND-CP  (31 chunks, qa)

Ground-truth relevance scale
  3 = Highly relevant -- directly provides essential evidence
  2 = Relevant -- provides important supporting evidence
  1 = Related -- useful context but insufficient to answer alone
  0 = Not relevant (omitted from relevant_chunks)

Category distribution (110 queries: 100 original + 10 added for balance)
  exact           17  (~15.5%)
  semantic        23  (~20.9%)
  contextual      27  (~24.5%)
  multi_chunk     16  (~14.5%)
  multi_document  10  ( ~9.1%)
  complex_qa      10  ( ~9.1%)
  out_of_scope     4  ( ~3.6%)
  invalid          3  ( ~2.7%)

Legal version scope convention
  - original_2020           : Explicitly asks about ND116/2020 as enacted.
  - amended_2025            : Explicitly asks about ND60/2025 provisions.
  - comparison_2020_vs_2025 : Compares original ND116/2020 with ND60/2025.
  - consolidated_current    : Unspecified year; current law (ND60/2025) takes
                              priority (grade 3) with original ND116/2020 as
                              supporting historical context (grade 2) where
                              amended provisions exist.
  - not_applicable          : Law on Education 2019 only, or OOS/invalid.

nDCG@K
  Unitless in [0,1]. DCG@K = sum_i (2^rel_i - 1) / log2(i+1).
  nDCG@K = DCG@K / IDCG@K.
"""

from __future__ import annotations
import ast
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Document title shorthands (exact strings stored in the vector database)
# ---------------------------------------------------------------------------
_ND116 = "Nghị định 116/2020/NĐ-CP"
_ND60  = "Nghị định 60/2025/NĐ-CP"
_LGD   = "Luật Giáo dục 2019"
_QA116 = "Hỏi đáp Nghị định 116/2020/NĐ-CP"

OFFICIAL_LEGAL_DOCUMENTS = frozenset([_ND116, _ND60, _LGD])
ALL_DOCUMENTS = frozenset([_ND116, _ND60, _LGD, _QA116])
UNANSWERABLE_CATEGORIES = frozenset(["out_of_scope", "invalid"])

CATEGORIES = frozenset([
    "exact", "semantic", "contextual", "multi_chunk",
    "multi_document", "complex_qa", "out_of_scope", "invalid",
])
DIFFICULTIES = frozenset(["easy", "medium", "hard"])
LEGAL_VERSION_SCOPES = frozenset([
    "original_2020",
    "amended_2025",
    "comparison_2020_vs_2025",
    "consolidated_current",
    "not_applicable",
])
REVIEW_STATUSES = frozenset([
    "reviewed",
    "MANUAL_REVIEW",
])

# Obsolete or invalid chunk IDs mapped to exact current replacement IDs
# (empty string means no replacement exists in the source law).
OBSOLETE_CHUNK_IDS: dict[str, str] = {
    "116-2020-ND-CP-dieu-5-khoan-1-diem-a-2": "116-2020-ND-CP-dieu-5-khoan-2-diem-a",
    "116-2020-ND-CP-dieu-5-khoan-1-diem-b-2": "116-2020-ND-CP-dieu-5-khoan-2-diem-b",
    "116-2020-ND-CP-dieu-5-khoan-1-diem-c":   "116-2020-ND-CP-dieu-5-khoan-2-diem-c",
    "60-2025-ND-CP-dieu-1-khoan-1":           "60-2025-ND-CP-dieu-1-khoan-1-sua-doi-bo-sung-dieu-1-khoan-1",
    "60-2025-ND-CP-dieu-1-khoan-2":           "60-2025-ND-CP-dieu-1-khoan-2-sua-doi-bo-sung-dieu-1-khoan-2-diem-b",
    "116-2020-ND-CP-dieu-2-khoan-2-diem-c":   "",
}

DEFAULT_CHUNKS_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "processed" / "legal_chunks.jsonl"
)

GRADE_HIGHLY_RELEVANT = 3
GRADE_RELEVANT        = 2
GRADE_RELATED         = 1
GRADE_NOT_RELEVANT    = 0


@dataclass
class EvalQueryV2:
    """One evaluation query with graded chunk-level ground truth.

    Attributes
    ----------
    query               : Vietnamese natural-language query string.
    description         : Brief English description of the information need.
    category            : exact | semantic | contextual | multi_chunk |
                          multi_document | complex_qa | out_of_scope | invalid.
    difficulty          : easy | medium | hard.
    is_answerable       : False for out_of_scope and invalid queries.
    relevant_chunks     : chunk_id -> relevance grade (1/2/3).
    relevant_documents  : document titles containing any chunk in relevant_chunks
                          (grades 1-3). Includes _QA116 when QA chunks are present.
    requires_multi_chunk: True when >=2 distinct chunks must be COMBINED to fully
                          answer all parts of the query (not merely when duplicate
                          QA or historical counterpart chunks are present).
    requires_multi_document: True when relevant evidence at grade >= 2 spans >=2
                              official legal documents (_ND116, _ND60, _LGD);
                              QA-reference chunks (_QA116) do not count.
    requires_verification: Legacy compatibility flag. Always False here.
    notes               : Hard negatives, boundary conditions, version notes, etc.
    query_id            : Explicit unique identifier (e.g. "E-01", "MC-11").
                          Optional default "" keeps unit-test fixtures compatible;
                          required non-empty and unique in validate_dataset*.
    legal_version_scope : original_2020 | amended_2025 | comparison_2020_vs_2025 |
                          consolidated_current | not_applicable.
    review_status       : "reviewed" or "MANUAL_REVIEW" (requires domain expert).
    """
    query:                   str
    description:             str
    category:                str
    difficulty:              str
    is_answerable:           bool
    relevant_chunks:         dict[str, int] = field(default_factory=dict)
    relevant_documents:      list[str]      = field(default_factory=list)
    requires_multi_chunk:    bool           = False
    requires_multi_document: bool           = False
    requires_verification:   bool           = False
    notes:                   str            = ""
    query_id:                str            = ""
    legal_version_scope:     str            = "not_applicable"
    review_status:           str            = "reviewed"

    def __post_init__(self) -> None:
        if not isinstance(self.query, str) or not self.query.strip():
            raise ValueError(f"query must be a non-empty string: {self.query!r}")
        if not isinstance(self.description, str):
            raise ValueError(f"description must be a string: {self.description!r}")
        if not isinstance(self.is_answerable, bool):
            raise ValueError(f"is_answerable must be a bool: {self.is_answerable!r}")
        if self.category not in CATEGORIES:
            raise ValueError(f"Invalid category: {self.category!r}")
        if self.difficulty not in DIFFICULTIES:
            raise ValueError(f"Invalid difficulty: {self.difficulty!r}")
        if not isinstance(self.query_id, str):
            raise ValueError(f"query_id must be a string: {self.query_id!r}")
        if self.legal_version_scope not in LEGAL_VERSION_SCOPES:
            raise ValueError(f"Invalid legal_version_scope: {self.legal_version_scope!r}")
        if self.review_status not in REVIEW_STATUSES:
            raise ValueError(f"Invalid review_status: {self.review_status!r}")
        if not isinstance(self.relevant_chunks, dict):
            raise ValueError(f"relevant_chunks must be a dict: {type(self.relevant_chunks)!r}")
        for cid, grade in self.relevant_chunks.items():
            if not isinstance(cid, str) or not cid.strip():
                raise ValueError(f"Invalid chunk_id: {cid!r}")
            if isinstance(grade, bool) or not isinstance(grade, int) or grade not in (1, 2, 3):
                raise ValueError(f"Invalid grade {grade!r} for chunk {cid!r}")
        if not isinstance(self.relevant_documents, list):
            raise ValueError(f"relevant_documents must be a list: {type(self.relevant_documents)!r}")
        for doc in self.relevant_documents:
            if not isinstance(doc, str) or not doc.strip():
                raise ValueError(f"Invalid document title: {doc!r}")
        if len(self.relevant_documents) != len(set(self.relevant_documents)):
            raise ValueError(f"Duplicate entries in relevant_documents: {self.relevant_documents!r}")
        for flag_name in ("requires_multi_chunk", "requires_multi_document", "requires_verification"):
            if not isinstance(getattr(self, flag_name), bool):
                raise ValueError(f"{flag_name} must be a bool")
        if not isinstance(self.notes, str):
            raise ValueError(f"notes must be a string: {self.notes!r}")
        if not self.is_answerable:
            if self.relevant_chunks:
                raise ValueError("Unanswerable query has relevant_chunks")
            if self.relevant_documents:
                raise ValueError("Unanswerable query has relevant_documents")
            if self.requires_multi_chunk or self.requires_multi_document:
                raise ValueError("Unanswerable query cannot require multi_chunk or multi_document")


# ===========================================================================
# EVALUATION DATASET  (110 queries: 100 original + 10 added for balance)
# ===========================================================================
EVAL_QUERIES_V2: list[EvalQueryV2] = [

    # -----------------------------------------------------------------------
    # EXACT  (E-01 .. E-15)
    # -----------------------------------------------------------------------
    EvalQueryV2(  # E-01 | easy
        query_id="E-01",
        query="Khoản 1 điều 2 Nghị định 116/2020/NĐ-CP quy định thế nào về cách xác định số tháng làm tròn khi tính thời gian làm việc?",
        description="Exact: ND116 Dieu 2 Khoan 1 -- rounding rule for working months",
        category="exact", difficulty="easy", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-2-khoan-1": 3,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-018": 3,
        },
        relevant_documents=[_ND116, _QA116],
        legal_version_scope="original_2020",
        notes="Hard negative: 116-2020-ND-CP-dieu-2-khoan-3 (authority to certify, same article). requires_multi_chunk=False because dieu-2-khoan-1 alone answers the question; qa-018 is a redundant QA copy.",
    ),
    EvalQueryV2(  # E-02 | easy
        query_id="E-02",
        query="Khoản 2 điều 2 Nghị định 116/2020/NĐ-CP xác định người được xem là công tác trong ngành giáo dục gồm những nhóm nào?",
        description="Exact: ND116 Dieu 2 Khoan 2 -- definition of education-sector employment",
        category="exact", difficulty="easy", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-2-khoan-2-diem-a": 3,
            "116-2020-ND-CP-dieu-2-khoan-2-diem-b": 3,
        },
        relevant_documents=[_ND116],
        requires_multi_chunk=True,
        legal_version_scope="original_2020",
    ),
    EvalQueryV2(  # E-03 | easy
        query_id="E-03",
        query="điều 4 Nghị định 116/2020/NĐ-CP quy định mức hỗ trợ chi phí sinh hoạt cho sinh viên sư phạm là bao nhiêu tiền mỗi tháng?",
        description="Exact: ND116 Dieu 4 Khoan 1 -- monthly living allowance amount",
        category="exact", difficulty="easy", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-4-khoan-1": 3,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-026": 3,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-001": 2,
        },
        relevant_documents=[_ND116, _QA116],
        legal_version_scope="original_2020",
        notes="requires_multi_chunk=False because 116-2020-ND-CP-dieu-4-khoan-1 alone answers 3.63M VND/month; QA chunks are redundant copies.",
    ),
    EvalQueryV2(  # E-04 | easy
        query_id="E-04",
        query="Khoản 4 điều 9 Nghị định 116/2020/NĐ-CP quy định gì đối với sinh viên thuộc đối tượng chính sách khó khăn khi bồi hoàn?",
        description="Exact: ND116 Dieu 9 Khoan 4 -- policy-target students and reimbursement hardship",
        category="exact", difficulty="easy", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-9-khoan-4": 3,
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-5": 2,
        },
        relevant_documents=[_ND116, _ND60],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="comparison_2020_vs_2025",
        notes="Targets original ND116 Dieu 9 Khoan 4 (grade 3); ND60/2025 amended counterpart Dieu 9 Khoan 5 is included at grade 2 for amendment traceability.",
    ),
    EvalQueryV2(  # E-05 | easy
        query_id="E-05",
        query="Khoản 6 điều 9 Nghị định 116/2020/NĐ-CP quy định hậu quả khi sinh viên hoặc gia đình không thực hiện nghĩa vụ bồi hoàn là gì?",
        description="Exact: ND116 Dieu 9 Khoan 6 -- consequences of non-compliance with reimbursement",
        category="exact", difficulty="easy", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-9-khoan-6": 3,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-021": 2,
        },
        relevant_documents=[_ND116, _QA116],
        legal_version_scope="original_2020",
        notes="Explicitly cites ND116/2020 Khoan 6 Dieu 9; note ND60/2025 renumbered this right-to-sue rule to Khoan 7 Dieu 9.",
    ),
    EvalQueryV2(  # E-06 | easy
        query_id="E-06",
        query="Điểm a Khoản 1 điều 6 Nghị định 116 áp dụng cho sinh viên sư phạm nào sau khi tốt nghiệp?",
        description="Exact: ND116 Dieu 6 Khoan 1 Diem a -- no education employment within 2 years",
        category="exact", difficulty="easy", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-6-khoan-1-diem-a": 3,
            "116-2020-ND-CP-dieu-6-khoan-2-diem-a": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-009": 1,
        },
        relevant_documents=[_ND116, _QA116],
        legal_version_scope="original_2020",
        notes="Diem a Khoan 2 is the exemption counterpart (grade 2).",
    ),
    EvalQueryV2(  # E-07 | easy
        query_id="E-07",
        query="Điểm b Khoản 1 điều 6 Nghị định 116 liên quan đến điều kiện thời gian công tác không đủ như thế nào?",
        description="Exact: ND116 Dieu 6 Khoan 1 Diem b -- insufficient service period",
        category="exact", difficulty="easy", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-6-khoan-1-diem-b": 3,
            "116-2020-ND-CP-dieu-6-khoan-2-diem-a": 2,
        },
        relevant_documents=[_ND116],
        legal_version_scope="original_2020",
    ),
    EvalQueryV2(  # E-08 | easy
        query_id="E-08",
        query="Điểm c Khoản 1 điều 6 Nghị định 116 quy định những trường hợp nào đang trong thời gian đào tạo phải bồi hoàn?",
        description="Exact: ND116 Dieu 6 Khoan 1 Diem c -- training interruption triggers reimbursement",
        category="exact", difficulty="easy", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-6-khoan-1-diem-c": 3,
            "116-2020-ND-CP-dieu-6-khoan-4": 1,
        },
        relevant_documents=[_ND116],
        legal_version_scope="original_2020",
        notes="Khoan 4 (illness permitted break) is a direct contrast boundary.",
    ),
    EvalQueryV2(  # E-09 | easy
        query_id="E-09",
        query="Nghị định 60/2025/NĐ-CP sửa đổi Khoản 1 điều 1 Nghị định 116 xác định đối tượng hỗ trợ như thế nào?",
        description="Exact: ND60 Dieu 1 Khoan 1 -- amended scope of support recipients",
        category="exact", difficulty="easy", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-1-khoan-1-sua-doi-bo-sung-dieu-1-khoan-1": 3,
            "116-2020-ND-CP-dieu-1-khoan-1": 2,
        },
        relevant_documents=[_ND60, _ND116],
        requires_multi_document=True,
        legal_version_scope="comparison_2020_vs_2025",
        notes="Corpus note: ND60/ND116 first chunks include full preamble/legal bases text.",
    ),
    EvalQueryV2(  # E-10 | easy
        query_id="E-10",
        query="điều 66 Luật Giáo dục 2019 phân biệt giáo viên và giảng viên ở điểm nào?",
        description="Exact: LGD Dieu 66 -- teacher vs lecturer definition",
        category="exact", difficulty="easy", is_answerable=True,
        relevant_chunks={
            "LUAT-GIAO-DUC-2019-dieu-66-khoan-1": 3,
        },
        relevant_documents=[_LGD],
    ),
    EvalQueryV2(  # E-11 | medium
        query_id="E-11",
        query="điều 8 Nghị định 116 quy định công thức tính số tiền phải hoàn trả khi sinh viên chưa đủ thời gian công tác như thế nào?",
        description="Exact: ND116 Dieu 8 Khoan 3 -- partial reimbursement calculation formula",
        category="exact", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-8-khoan-3": 3,
            "116-2020-ND-CP-dieu-8-khoan-1": 2,
            "116-2020-ND-CP-dieu-8-khoan-2": 1,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-016": 2,
        },
        relevant_documents=[_ND116, _QA116],
        legal_version_scope="original_2020",
    ),
    EvalQueryV2(  # E-12 | medium
        query_id="E-12",
        query="Khoản 3 điều 3 Nghị định 116/2020/NĐ-CP liệt kê các hình thức giao nhiệm vụ, đặt hàng hoặc đấu thầu đào tạo giáo viên gồm những hình thức nào?",
        description="Exact: ND116 Dieu 3 Khoan 3 -- training assignment modalities",
        category="exact", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-3-khoan-3-diem-a": 3,
            "116-2020-ND-CP-dieu-3-khoan-3-diem-b": 3,
            "116-2020-ND-CP-dieu-3-khoan-3-diem-c": 3,
            "116-2020-ND-CP-dieu-3-khoan-1": 1,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-010": 2,
        },
        relevant_documents=[_ND116, _QA116],
        requires_multi_chunk=True,
        legal_version_scope="original_2020",
    ),
    EvalQueryV2(  # E-13 | medium
        query_id="E-13",
        query="Cơ sở đào tạo giáo viên phải công khai những thông tin gì theo quy định tại Khoản 4 điều 12 Nghị định 116?",
        description="Exact: ND116 Dieu 12 Khoan 4 -- institution disclosure obligations",
        category="exact", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-12-khoan-4": 3,
        },
        relevant_documents=[_ND116],
        legal_version_scope="original_2020",
        notes="Note: ND60/2025 Dieu 2 Khoan 3 repealed 'hoac dau thau' in ND116 Dieu 12 Khoan 4.",
    ),
    EvalQueryV2(  # E-14 | medium
        query_id="E-14",
        query="điều 67 Luật Giáo dục 2019 quy định tiêu chuẩn của nhà giáo về phẩm chất đạo đức như thế nào?",
        description="Exact: LGD Dieu 67 Khoan 1 -- teacher ethics standard",
        category="exact", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "LUAT-GIAO-DUC-2019-dieu-67-khoan-1": 3,
        },
        relevant_documents=[_LGD],
    ),
    EvalQueryV2(  # E-15 | medium
        query_id="E-15",
        query="Khoản 2 điều 85 Luật Giáo dục 2019 quy định điều gì về trợ cấp và miễn, giảm học phí cho người học?",
        description="Exact: LGD Dieu 85 Khoan 2 -- student tuition fee provisions",
        category="exact", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "LUAT-GIAO-DUC-2019-dieu-85-khoan-2": 3,
            "LUAT-GIAO-DUC-2019-dieu-85-khoan-1": 1,
        },
        relevant_documents=[_LGD],
    ),

    # -----------------------------------------------------------------------
    # SEMANTIC  (S-01 .. S-20)
    # -----------------------------------------------------------------------
    EvalQueryV2(  # S-01 | medium
        query_id="S-01",
        query="Nhà nước có hỗ trợ tiền cho sinh viên học ngành sư phạm không?",
        description="Semantic: state support for pedagogy students",
        category="semantic", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-1-khoan-1": 3,
            "116-2020-ND-CP-dieu-4-khoan-1": 3,
            "116-2020-ND-CP-dieu-1-khoan-2-diem-a": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-026": 3,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-007": 2,
        },
        relevant_documents=[_ND116, _QA116],
        requires_multi_chunk=True,
        legal_version_scope="consolidated_current",
        notes="qa-007 calibrated 3->2 because it specifically answers poor/near-poor household living allowance.",
    ),
    EvalQueryV2(  # S-02 | medium
        query_id="S-02",
        query="Sau khi ra trường, sinh viên sư phạm cần làm gì để không phải trả lại tiền đã nhận?",
        description="Semantic: exemption from reimbursement -- post-graduation teaching commitment",
        category="semantic", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-6-khoan-2-diem-a": 3,
            "116-2020-ND-CP-dieu-6-khoan-2-diem-b": 3,
            "116-2020-ND-CP-dieu-6-khoan-2-diem-c": 2,
            "60-2025-ND-CP-dieu-1-khoan-5-sua-doi-bo-sung-dieu-6-khoan-2-diem-c": 3,
            "116-2020-ND-CP-dieu-6-khoan-1-diem-a": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-029": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-019": 2,
        },
        relevant_documents=[_ND116, _ND60, _QA116],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
        notes="Added ND60 amendment to Dieu 6 Khoan 2 Diem c (grade 3); original ND116 Diem c calibrated to grade 2.",
    ),
    EvalQueryV2(  # S-03 | medium
        query_id="S-03",
        query="Một người học sư phạm ra trường làm việc ở đâu thì được tính là công tác trong ngành giáo dục?",
        description="Semantic: which workplaces qualify as education-sector employment?",
        category="semantic", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-2-khoan-2-diem-a": 3,
            "116-2020-ND-CP-dieu-2-khoan-2-diem-b": 3,
            "116-2020-ND-CP-dieu-2-khoan-3": 1,
            "LUAT-GIAO-DUC-2019-dieu-65-khoan-1-diem-a": 2,
            "LUAT-GIAO-DUC-2019-dieu-65-khoan-1-diem-b": 2,
            "LUAT-GIAO-DUC-2019-dieu-65-khoan-1-diem-c": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-009": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-031": 2,
        },
        relevant_documents=[_ND116, _LGD, _QA116],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
        notes="Added LGD 2019 Dieu 65 Khoan 1 Diem a/b/c directly cited by qa-009 for 'co so giao duc khac'.",
    ),
    EvalQueryV2(  # S-04 | medium
        query_id="S-04",
        query="Học sư phạm mà giữa chừng bỏ học thì phải trả lại bao nhiêu tiền?",
        description="Semantic: voluntary withdrawal -- full reimbursement",
        category="semantic", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-6-khoan-1-diem-c": 3,
            "116-2020-ND-CP-dieu-8-khoan-2": 3,
            "116-2020-ND-CP-dieu-8-khoan-1": 2,
            "116-2020-ND-CP-dieu-14": 1,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-027": 1,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-028": 1,
        },
        relevant_documents=[_ND116, _QA116],
        requires_multi_chunk=True,
        legal_version_scope="consolidated_current",
        notes="dieu-14 and qa-027 (2020 transitional exception) and qa-028 (disciplinary expulsion) calibrated 2->1 as edge context.",
    ),
    EvalQueryV2(  # S-05 | medium
        query_id="S-05",
        query="Đang học bị đình chỉ tạm thời thì Khoản hỗ trợ có bị dừng trong thời gian đó không?",
        description="Semantic: temporary suspension and support cessation (ND116 Dieu 6 Khoan 3)",
        category="semantic", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-6-khoan-3": 3,
            "116-2020-ND-CP-dieu-6-khoan-4": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-012": 3,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-011": 2,
        },
        relevant_documents=[_ND116, _QA116],
        legal_version_scope="consolidated_current",
        notes="Khoan 4 (illness permitted break) is a hard negative at grade 2. requires_multi_chunk=False because dieu-6-khoan-3 alone answers the question.",
    ),
    EvalQueryV2(  # S-06 | medium
        query_id="S-06",
        query="Nếu sinh viên sư phạm ốm đau phải tạm dừng việc học, sau đó học lại thì có được tiếp tục nhận tiền hỗ trợ không?",
        description="Semantic: illness interruption and continued support (ND116 Dieu 6 Khoan 4)",
        category="semantic", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-6-khoan-4": 3,
            "116-2020-ND-CP-dieu-6-khoan-3": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-014": 3,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-012": 1,
        },
        relevant_documents=[_ND116, _QA116],
        legal_version_scope="consolidated_current",
        notes="qa-012 (suspension cessation under Khoan 3) calibrated 3->1 as boundary contrast. Corpus QA source note: qa-014 mislabels Khoan 4 as 'doi tuong khong phai boi hoan'. requires_multi_chunk=False because dieu-6-khoan-4 alone answers the question.",
    ),
    EvalQueryV2(  # S-07 | medium
        query_id="S-07",
        query="Tiền hỗ trợ đã nhận gồm những Khoản nào khi tính số tiền phải hoàn trả?",
        description="Semantic: components of reimbursement cost (ND116 Dieu 8 Khoan 1)",
        category="semantic", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-8-khoan-1": 3,
            "116-2020-ND-CP-dieu-8-khoan-2": 3,
            "116-2020-ND-CP-dieu-8-khoan-3": 3,
        },
        relevant_documents=[_ND116],
        requires_multi_chunk=True,
        legal_version_scope="consolidated_current",
    ),
    EvalQueryV2(  # S-08 | medium
        query_id="S-08",
        query="Sau khi tốt nghiệp người nhận hỗ trợ cần định kỳ cung cấp thông tin gì về thời gian công tác?",
        description="Semantic: post-graduation reporting obligation (ND116 Dieu 13 Khoan 2 / ND60 amended)",
        category="semantic", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-1-khoan-11-sua-doi-bo-sung-dieu-13-khoan-2": 3,
            "116-2020-ND-CP-dieu-13-khoan-2": 2,
            "116-2020-ND-CP-dieu-13-khoan-1": 2,
        },
        relevant_documents=[_ND60, _ND116],
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
        notes="Added ND60 amended Dieu 13 Khoan 2 (grade 3) specifying reporting recipients; original ND116 Khoan 2 kept at grade 2.",
    ),
    EvalQueryV2(  # S-09 | medium
        query_id="S-09",
        query="Tiền được thu hồi từ bồi hoàn học phí được đưa vào đâu?",
        description="Semantic: destination of recovered reimbursement funds (ND116 Dieu 9 Khoan 5 / ND60 Khoan 6)",
        category="semantic", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-6": 3,
            "116-2020-ND-CP-dieu-9-khoan-5": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-022": 2,
        },
        relevant_documents=[_ND60, _ND116, _QA116],
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
        notes="Added ND60 Dieu 9 Khoan 6 (grade 3, 5 working days KBNN deposit); original ND116 Khoan 5 kept at grade 2.",
    ),
    EvalQueryV2(  # S-10 | medium
        query_id="S-10",
        query="Địa phương phải gửi thông tin nhu cầu tuyển dụng giáo viên cho Bộ trước ngày nào?",
        description="Semantic: local demand submission deadline to MOET (ND116 Dieu 3 Khoan 1 / ND60 amended)",
        category="semantic", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-1-khoan-3-sua-doi-bo-sung-dieu-3-khoan-1-diem-a": 3,
            "116-2020-ND-CP-dieu-3-khoan-1": 2,
        },
        relevant_documents=[_ND116, _ND60],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
        notes="Current deadline under ND60 is before June 15 (grade 3); superseded ND116 deadline (January 31) is kept at grade 2 for historical traceability.",
    ),
    EvalQueryV2(  # S-11 | medium
        query_id="S-11",
        query="Nhà giáo cần đáp ứng những yêu cầu gì về trình độ được đào tạo?",
        description="Semantic: standard training qualifications for teachers (LGD Dieu 72)",
        category="semantic", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "LUAT-GIAO-DUC-2019-dieu-72-khoan-1-diem-a": 3,
            "LUAT-GIAO-DUC-2019-dieu-72-khoan-1-diem-b": 3,
            "LUAT-GIAO-DUC-2019-dieu-72-khoan-1-diem-c": 3,
            "LUAT-GIAO-DUC-2019-dieu-72-khoan-1-diem-d": 3,
            "LUAT-GIAO-DUC-2019-dieu-72-khoan-2": 1,
        },
        relevant_documents=[_LGD],
        requires_multi_chunk=True,
    ),
    EvalQueryV2(  # S-12 | medium
        query_id="S-12",
        query="Người học theo chế độ cử tuyển có trách nhiệm gì sau khi tốt nghiệp và việc bố trí việc làm được thực hiện thế nào?",
        description="Semantic: cử tuyển post-graduation obligation and job placement (LGD Dieu 87)",
        category="semantic", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "LUAT-GIAO-DUC-2019-dieu-87-khoan-2": 3,
            "LUAT-GIAO-DUC-2019-dieu-87-khoan-3": 3,
            "LUAT-GIAO-DUC-2019-dieu-87-khoan-4": 1,
        },
        relevant_documents=[_LGD],
        requires_multi_chunk=True,
        notes="Removed unrelated qa-009 (ND116 education-sector employment definition does not apply to cu tuyen under LGD 2019 Dieu 87).",
    ),
    EvalQueryV2(  # S-13 | medium
        query_id="S-13",
        query="Người học thuộc hộ nghèo và hộ cận nghèo có thể được hưởng chính sách gì về học phí?",
        description="Semantic: tuition support for poor and near-poor households (LGD Dieu 85 Khoan 2)",
        category="semantic", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "LUAT-GIAO-DUC-2019-dieu-85-khoan-2": 3,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-007": 1,
        },
        relevant_documents=[_LGD, _QA116],
        notes="qa-007 calibrated 2->1: clarifies ND116 living allowance does not increase for poor households, distinct from LGD tuition relief.",
    ),
    EvalQueryV2(  # S-14 | medium
        query_id="S-14",
        query="Theo Nghị định 60/2025, Bộ Giáo dục và Đào tạo phải thông báo chỉ tiêu tuyển sinh cho các cơ sở đào tạo giáo viên trước thời điểm nào?",
        description="Semantic: current MOET quota notification deadline (ND60 Dieu 3 Khoan 1 Diem b)",
        category="semantic", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-1-khoan-3-sua-doi-bo-sung-dieu-3-khoan-1-diem-b": 3,
        },
        relevant_documents=[_ND60],
        legal_version_scope="amended_2025",
    ),
    EvalQueryV2(  # S-15 | medium
        query_id="S-15",
        query="Cơ sở đào tạo chi trả tiền sinh hoạt cho sinh viên sư phạm như thế nào?",
        description="Semantic: payment channel for living allowance (ND116 Dieu 5 Khoan 2 Diem c / ND60 amended)",
        category="semantic", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-1-khoan-4-sua-doi-bo-sung-dieu-5-khoan-2-diem-b": 3,
            "116-2020-ND-CP-dieu-5-khoan-2-diem-c": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-013": 2,
        },
        relevant_documents=[_ND60, _ND116, _QA116],
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
        notes="Removed unrelated qa-004 (eligibility under Dieu 1 Khoan 1). Added ND60 Dieu 5 Khoan 2 Diem b (bank transfer before the 15th monthly, grade 3); original ND116 Dieu 5 Khoan 2 Diem c calibrated to grade 2 per consolidated_current convention. requires_multi_chunk=False because ND60 Dieu 5 K2 b alone answers.",
    ),
    EvalQueryV2(  # S-16 | medium
        query_id="S-16",
        query="Trường sư phạm có được phép giảm bớt số tháng hỗ trợ nếu đào tạo theo tín chỉ không?",
        description="Semantic: credit-based programme and support month cap (ND116 Dieu 4 Khoan 2)",
        category="semantic", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-4-khoan-2": 3,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-003": 2,
        },
        relevant_documents=[_ND116, _QA116],
        legal_version_scope="consolidated_current",
        review_status="MANUAL_REVIEW",
        notes="MANUAL_REVIEW: Question asks about 'giam bot so thang ho tro', whereas ND116 Dieu 4 Khoan 2 specifies a 10-month/year cap and credit conversion not exceeding annual-system total support.",
    ),
    EvalQueryV2(  # S-17 | hard
        query_id="S-17",
        query="Quy định năm 2025 có thay đổi gì về thời hạn sinh viên phải nộp tiền bồi hoàn kể từ khi có thông báo?",
        description="Semantic (temporal): ND60 amendment to reimbursement payment deadline",
        category="semantic", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-4": 3,
            "116-2020-ND-CP-dieu-9-khoan-3": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-020": 2,
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-6": 1,
        },
        relevant_documents=[_ND60, _ND116, _QA116],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="comparison_2020_vs_2025",
        notes="Fixed renumbering bug: replaced ND60 K2/K3/K5, ND116 K2/K4, and qa-027 with ND60 Dieu 9 K4 (grade 3) and ND116 Dieu 9 K3 (grade 2). Upgraded qa-020 1->2 (quotes ND116 K3 verbatim). Downgraded ND60 K6 3->1 (institution 5-day KBNN deposit deadline).",
    ),
    EvalQueryV2(  # S-18 | hard
        query_id="S-18",
        query="Sinh viên tốt nghiệp loại giỏi văn bằng thứ nhất học sư phạm có được hưởng hỗ trợ không?",
        description="Semantic: second-degree excellent students eligibility (ND116 Dieu 1 Khoan 2 Diem a)",
        category="semantic", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-1-khoan-2-diem-a": 3,
            "116-2020-ND-CP-dieu-1-khoan-1": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-004": 1,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-031": 1,
        },
        relevant_documents=[_ND116, _QA116],
        requires_multi_chunk=True,
        legal_version_scope="consolidated_current",
        notes="Hard negative: 116-2020-ND-CP-dieu-1-khoan-3 (exclusion for in-service upgrade training). qa-004 calibrated 3->1 (quotes Dieu 1 K1 only, omits second-degree rule).",
    ),
    EvalQueryV2(  # S-19 | hard
        query_id="S-19",
        query="Giáo viên trường tư thục dạy học theo chương trình nhà nước có phải trả lại tiền hỗ trợ sư phạm không?",
        description="Semantic: private-school employment and reimbursement obligation",
        category="semantic", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-2-khoan-2-diem-a": 3,
            "LUAT-GIAO-DUC-2019-dieu-47-khoan-1-diem-c": 2,
            "LUAT-GIAO-DUC-2019-dieu-85-khoan-4": 2,
            "116-2020-ND-CP-dieu-6-khoan-1-diem-a": 3,
            "116-2020-ND-CP-dieu-6-khoan-1-diem-b": 3,
            "116-2020-ND-CP-dieu-6-khoan-2-diem-a": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-019": 3,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-029": 3,
        },
        relevant_documents=[_ND116, _LGD, _QA116],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
        notes="Added ND116 Dieu 2 K2 Diem a (grade 3) and LGD 2019 Dieu 47 K1 Diem c (private school definition, grade 2). Removed unrelated ND116 Dieu 6 K1 Diem c (in-study dropout/expulsion). Synced _LGD and requires_multi_document=True.",
    ),
    EvalQueryV2(  # S-20 | hard
        query_id="S-20",
        query="Nghị định 116 có hiệu lực từ ngày nào và áp dụng từ khóa tuyển sinh nào?",
        description="Semantic: effective date and first applicable admission intake (ND116 Dieu 15 Khoan 1)",
        category="semantic", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-15-khoan-1": 3,
        },
        relevant_documents=[_ND116],
        legal_version_scope="original_2020",
    ),
    EvalQueryV2(  # C-01 | medium
        query_id="C-01",
        query="Sinh viên ngành sư phạm có bị ràng buộc gì sau khi ra trường không?",
        description="Contextual: implicit -- post-graduation obligations/commitments",
        category="contextual", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-6-khoan-1-diem-a": 2,
            "116-2020-ND-CP-dieu-6-khoan-1-diem-b": 2,
            "116-2020-ND-CP-dieu-6-khoan-2-diem-a": 3,
            "116-2020-ND-CP-dieu-8-khoan-2": 2,
            "116-2020-ND-CP-dieu-8-khoan-3": 2,
            "116-2020-ND-CP-dieu-13-khoan-1": 2,
            "116-2020-ND-CP-dieu-13-khoan-2": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-017": 2,
        },
        relevant_documents=[_ND116, _QA116],
        requires_multi_chunk=True,
        legal_version_scope="consolidated_current",
        notes="Added dieu-8-khoan-3 (partial reimbursement formula). qa-017 calibrated 3->2 (covers only no-employment branch).",
    ),
    EvalQueryV2(  # C-02 | medium
        query_id="C-02",
        query="Nếu tôi học sư phạm mà muốn chuyển sang ngành khác thì sao?",
        description="Contextual: implicit -- switching majors triggers reimbursement",
        category="contextual", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-6-khoan-1-diem-c": 3,
            "116-2020-ND-CP-dieu-8-khoan-2": 3,
            "116-2020-ND-CP-dieu-8-khoan-1": 2,
        },
        relevant_documents=[_ND116],
        requires_multi_chunk=True,
        legal_version_scope="consolidated_current",
    ),
    EvalQueryV2(  # C-03 | medium
        query_id="C-03",
        query="Trách nhiệm của Bộ Giáo dục và Đào tạo trong việc xác định và thông báo chỉ tiêu đào tạo giáo viên là gì?",
        description="Contextual: MOET responsibilities for determining and notifying teacher-training quotas",
        category="contextual", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-10-khoan-1-diem-b": 3,
            "116-2020-ND-CP-dieu-10-khoan-1-diem-a": 2,
            "116-2020-ND-CP-dieu-10-khoan-1-diem-c": 1,
        },
        relevant_documents=[_ND116],
        legal_version_scope="consolidated_current",
    ),
    EvalQueryV2(  # C-04 | medium
        query_id="C-04",
        query="Trường đại học sư phạm có phải công khai chỉ tiêu tuyển sinh trên cổng thông tin điện tử không?",
        description="Contextual: public disclosure of teacher-training admission quotas on e-portals",
        category="contextual", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-1-khoan-3-sua-doi-bo-sung-dieu-3-khoan-1-diem-c": 3,
            "116-2020-ND-CP-dieu-3-khoan-2": 2,
        },
        relevant_documents=[_ND60, _ND116],
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
    ),
    EvalQueryV2(  # C-05 | medium
        query_id="C-05",
        query="Khi nào một sinh viên sư phạm bị xem là vi phạm cam kết và bị thu hồi tiền?",
        description="Contextual: implicit -- conditions triggering reimbursement demand",
        category="contextual", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-6-khoan-1-diem-a": 3,
            "116-2020-ND-CP-dieu-6-khoan-1-diem-b": 3,
            "116-2020-ND-CP-dieu-6-khoan-1-diem-c": 3,
            "116-2020-ND-CP-dieu-9-khoan-1": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-022": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-021": 1,
        },
        relevant_documents=[_ND116, _QA116],
        requires_multi_chunk=True,
        legal_version_scope="consolidated_current",
    ),
    EvalQueryV2(  # C-06 | medium
        query_id="C-06",
        query="Theo Nghị định 60/2025, cơ quan nào ra thông báo thu hồi tiền bồi hoàn tùy theo hình thức hỗ trợ?",
        description="Contextual: recovery-notice authority under allocated-budget versus commissioned support",
        category="contextual", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-2": 3,
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-3": 3,
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-1": 1,
            "116-2020-ND-CP-dieu-9-khoan-1": 2,
            "116-2020-ND-CP-dieu-9-khoan-2": 2,
        },
        relevant_documents=[_ND116, _ND60],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="amended_2025",
        notes="Replaced unrelated 116-2020-ND-CP-dieu-9-khoan-3 (30d/4y repayment deadline) with dieu-9-khoan-1 (original notice flow for diem c Khoan 1 Dieu 6).",
    ),
    EvalQueryV2(  # C-07 | medium
        query_id="C-07",
        query="Có quy định nào về việc giáo viên tiếp tục được cử đi học lên cao hơn sau khi tốt nghiệp không?",
        description="Contextual: higher teacher training continuation as exemption from reimbursement",
        category="contextual", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-1-khoan-5-sua-doi-bo-sung-dieu-6-khoan-2-diem-c": 3,
            "116-2020-ND-CP-dieu-6-khoan-2-diem-c": 2,
            "116-2020-ND-CP-dieu-6-khoan-2-diem-a": 2,
        },
        relevant_documents=[_ND116, _ND60],
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
    ),
    EvalQueryV2(  # C-08 | medium
        query_id="C-08",
        query="Nghị định 116 có áp dụng đối với các tổ chức, cá nhân có nhu cầu đào tạo giáo viên không?",
        description="Contextual: applicability to organisations and individuals with teacher-training needs",
        category="contextual", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-1-khoan-2-diem-b": 3,
        },
        relevant_documents=[_ND116],
        legal_version_scope="original_2020",
        notes="Note: ND60/2025 Dieu 1 Khoan 2 rephrased diem b Khoan 2 Dieu 1 to 'cac co quan, to chuc, ca nhan co lien quan'.",
    ),
    EvalQueryV2(  # C-09 | medium
        query_id="C-09",
        query="Danh sách sinh viên sư phạm hưởng hỗ trợ có phải công khai không và được công khai ở đâu?",
        description="Contextual: transparency of beneficiary lists and disclosure locations",
        category="contextual", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-1-khoan-6-sua-doi-bo-sung-dieu-7-khoan-6": 3,
            "116-2020-ND-CP-dieu-7-khoan-6": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-008": 2,
        },
        relevant_documents=[_ND116, _ND60, _QA116],
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
    ),
    EvalQueryV2(  # C-10 | medium
        query_id="C-10",
        query="điều kiện để đăng ký hưởng hỗ trợ tiền học phí và sinh hoạt phí là gì?",
        description="Contextual: registration conditions for support (process/eligibility)",
        category="contextual", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-1-khoan-2-diem-a": 3,
            "60-2025-ND-CP-dieu-1-khoan-6-sua-doi-bo-sung-dieu-7-khoan-1": 3,
            "116-2020-ND-CP-dieu-7-khoan-1": 2,
            "116-2020-ND-CP-dieu-7-khoan-2": 3,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-005": 3,
        },
        relevant_documents=[_ND116, _ND60, _QA116],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
    ),
    EvalQueryV2(  # C-11 | medium
        query_id="C-11",
        query="Nếu sinh viên sư phạm không hoàn trả kinh phí hỗ trợ theo quy định thì cơ quan có trách nhiệm thu hồi có thể làm gì?",
        description="Semantic: consequences of failing to reimburse teacher-training support costs and the competent recovery agency's right to sue",
        category="contextual",
        difficulty="medium",
        is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-7": 3,
            "116-2020-ND-CP-dieu-9-khoan-6": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-021": 3,
        },
        relevant_documents=[_ND116, _ND60, _QA116],
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
        notes=(
            "Fixed renumbering bug: replaced ND60 Dieu 9 Khoan 6 (5-day KBNN deposit) with ND60 Dieu 9 Khoan 7 (right to sue). Original ND116 Dieu 9 Khoan 6 kept at grade 2; qa-021 reflects pre-2025 clause numbering. requires_multi_chunk=False because ND60 Khoan 7 alone answers the question."
        ),
    ),
    EvalQueryV2(  # C-12 | medium
        query_id="C-12",
        query="Khi chuyển công tác ra ngoài ngành giáo dục theo quyết định nhà nước thì có bị bồi hoàn không?",
        description="Contextual: state-ordered reassignment outside education -- exemption from reimbursement",
        category="contextual", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-6-khoan-2-diem-b": 3,
            "116-2020-ND-CP-dieu-6-khoan-1-diem-b": 2,
        },
        relevant_documents=[_ND116],
        legal_version_scope="consolidated_current",
    ),
    EvalQueryV2(  # C-13 | hard
        query_id="C-13",
        query="Chính sách hỗ trợ học phí và sinh hoạt phí cho sinh viên sư phạm được hình thành từ cơ sở pháp lý nào?",
        description="Contextual: legal authority basis for the support policy (LGD -> ND116)",
        category="contextual", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "LUAT-GIAO-DUC-2019-dieu-85-khoan-4": 3,
            "60-2025-ND-CP-dieu-1-khoan-1-sua-doi-bo-sung-dieu-1-khoan-1": 3,
            "116-2020-ND-CP-dieu-1-khoan-1": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-004": 2,
        },
        relevant_documents=[_LGD, _ND116, _ND60, _QA116],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
        notes="Removed unrelated qa-013 (NSNN disbursement procedure under Dieu 5 Khoan 2, not legal authority basis).",
    ),
    EvalQueryV2(  # C-14 | hard
        query_id="C-14",
        query="Sinh viên sư phạm dừng học do ốm đau hoặc tai nạn thì có tiếp tục được hưởng chính sách hỗ trợ không?",
        description="Contextual: temporary study interruption for illness or accident and continued support (ND116 Dieu 6 Khoan 4)",
        category="contextual", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-6-khoan-4": 3,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-014": 3,
        },
        relevant_documents=[_ND116, _QA116],
        legal_version_scope="consolidated_current",
        notes="requires_multi_chunk=False because dieu-6-khoan-4 alone answers the question; qa-014 is a redundant QA copy (with source title typo).",
    ),
    EvalQueryV2(  # C-15 | hard
        query_id="C-15",
        query="UBND cấp tỉnh có thể đặt hàng đào tạo giáo viên với cơ sở đào tạo không?",
        description="Contextual: provincial ordering authority for teacher training",
        category="contextual", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-1-khoan-2-sua-doi-bo-sung-dieu-1-khoan-2-diem-b": 3,
            "116-2020-ND-CP-dieu-1-khoan-2-diem-b": 2,
            "116-2020-ND-CP-dieu-3-khoan-3-diem-b": 3,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-010": 2,
        },
        relevant_documents=[_ND116, _ND60, _QA116],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
    ),
    EvalQueryV2(  # C-16 | hard
        query_id="C-16",
        query="Sinh viên học chương trình liên thông chính quy có được hưởng chính sách hỗ trợ giống sinh viên chính quy thông thường không?",
        description="Contextual: articulation programme student eligibility",
        category="contextual", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-1-khoan-2-diem-a": 3,
            "60-2025-ND-CP-dieu-1-khoan-1-sua-doi-bo-sung-dieu-1-khoan-1": 2,
            "116-2020-ND-CP-dieu-1-khoan-1": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-004": 1,
        },
        relevant_documents=[_ND116, _ND60, _QA116],
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
        notes="Dieu 1 Khoan 2 Diem a explicitly mentions 'lien thong chinh quy' as eligible. qa-004 calibrated 2->1 (quotes Dieu 1 K1 only).",
    ),
    EvalQueryV2(  # C-17 | hard
        query_id="C-17",
        query="Quy định sửa đổi năm 2025 có xóa bỏ hình thức đấu thầu đào tạo giáo viên không?",
        description="Contextual: ND60 removes the old tender reference while preserving existing signed contracts",
        category="contextual", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-2-khoan-3": 3,
            "60-2025-ND-CP-dieu-2-khoan-2": 2,
            "116-2020-ND-CP-dieu-3-khoan-3-diem-c": 1,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-010": 1,
        },
        relevant_documents=[_ND60, _ND116, _QA116],
        legal_version_scope="amended_2025",
        notes="requires_multi_document=False per grade>=2 convention (only ND60 has grade>=2 chunks; ND116 and pre-2025 qa-010 are grade 1 historical context).",
    ),
    EvalQueryV2(  # C-18 | hard
        query_id="C-18",
        query="Có trường hợp nào mà sinh viên sư phạm bị buộc thôi học mà vẫn không phải hoàn trả tiền không?",
        description="Contextual: forced withdrawal (discipline) and whether any exemption applies",
        category="contextual", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-6-khoan-1-diem-c": 3,
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-5": 2,
            "116-2020-ND-CP-dieu-6-khoan-2-diem-a": 1,
            "116-2020-ND-CP-dieu-6-khoan-2-diem-b": 1,
            "60-2025-ND-CP-dieu-1-khoan-5-sua-doi-bo-sung-dieu-6-khoan-2-diem-c": 1,
            "116-2020-ND-CP-dieu-6-khoan-2-diem-c": 1,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-028": 3,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-025": 3,
        },
        relevant_documents=[_ND116, _ND60, _QA116],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
        review_status="MANUAL_REVIEW",
        notes="MANUAL_REVIEW: Khoan 2 exemptions do NOT cover disciplinary expulsion (grade 1 hard negatives). However, ND60 Dieu 9 Khoan 5 mentions debt cancellation ('xoa kinh phi boi hoan') for >=61% disability or death applying to Khoan 1 Dieu 6 -- added at grade 2 pending legal expert confirmation.",
    ),
    EvalQueryV2(  # C-19 | hard
        query_id="C-19",
        query="Theo Luật Giáo dục 2019, Hội đồng nhân dân cấp tỉnh có thẩm quyền gì trong việc quyết định mức học phí của cơ sở giáo dục công lập?",
        description="Contextual: provincial People's Council authority over tuition for public institutions",
        category="contextual", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "LUAT-GIAO-DUC-2019-dieu-99-khoan-6-diem-b": 3,
            "LUAT-GIAO-DUC-2019-dieu-99-khoan-6-diem-a": 2,
        },
        relevant_documents=[_LGD],
    ),
    EvalQueryV2(  # C-20 | hard
        query_id="C-20",
        query="Nếu sinh viên sư phạm bị kỷ luật buộc thôi học thì chính sách hỗ trợ có bị ảnh hưởng không?",
        description="Contextual: disciplinary expulsion and reimbursement obligation",
        category="contextual", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-6-khoan-1-diem-c": 3,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-012": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-025": 3,
        },
        relevant_documents=[_ND116, _QA116],
        legal_version_scope="consolidated_current",
        notes="requires_multi_chunk=False because dieu-6-khoan-1-diem-c alone answers; qa-025 duplicates it and qa-012 covers temporary suspension contrast.",
    ),
    EvalQueryV2(  # C-21 | hard
        query_id="C-21",
        query="Trường hợp suy giảm khả năng lao động từ 61% trở lên, sinh viên sư phạm có phải hoàn trả tiền không?",
        description="Contextual: disability threshold >=61% and reimbursement waiver (ND60)",
        category="contextual", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-5": 3,
            "116-2020-ND-CP-dieu-9-khoan-4": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-023": 1,
        },
        relevant_documents=[_ND60, _ND116, _QA116],
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
        notes="Removed unrelated ND60 Dieu 9 K4 (30d/4y deadline) and qa-028 (expulsion). Downgraded qa-023 2->1 (general repayment cases background).",
    ),
    EvalQueryV2(  # C-22 | hard
        query_id="C-22",
        query="Giáo viên được phép dạy thêm ngoài giờ không và quy định nào điều chỉnh việc này?",
        description="Contextual: extra tutoring -- LGD prohibited coercive tutoring vs out-of-corpus voluntary tutoring circulars",
        category="contextual", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "LUAT-GIAO-DUC-2019-dieu-22-khoan-5": 2,
            "LUAT-GIAO-DUC-2019-dieu-69-khoan-2": 1,
            "LUAT-GIAO-DUC-2019-dieu-70-khoan-1": 1,
        },
        relevant_documents=[_LGD],
        review_status="MANUAL_REVIEW",
        notes="MANUAL_REVIEW: Corpus only contains LGD 2019 Dieu 22 Khoan 5 ('ep buoc hoc sinh hoc them de thu tien', prohibited act). Voluntary extra tutoring rules are in implementing circulars outside the corpus. Downgraded dieu-69-khoan-2 (3->1) and dieu-70-khoan-1 (2->1); added dieu-22-khoan-5 at grade 2 (partial evidence only, not full answer). Recommend domain owner either narrow query to prohibited coercive tutoring or reclassify as partial/OOS.",
    ),
    EvalQueryV2(  # C-23 | hard
        query_id="C-23",
        query="Ai có thẩm quyền xác nhận rằng một sinh viên sư phạm đã làm đủ thời gian công tác trong ngành giáo dục?",
        description="Contextual: authority to certify qualifying service period",
        category="contextual", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-2-khoan-3": 3,
        },
        relevant_documents=[_ND116],
        legal_version_scope="consolidated_current",
        notes="Removed unrelated qa-018 (15-day month rounding rule under Dieu 2 Khoan 1).",
    ),
    EvalQueryV2(  # C-24 | hard
        query_id="C-24",
        query="Khi kinh phí hỗ trợ được cấp theo dạng giao dự toán, trường sư phạm phải chuyển tiền sinh hoạt cho sinh viên muộn nhất vào ngày nào?",
        description="Contextual: payment deadline after budget support is received (ND60 Dieu 5 Khoan 2 Diem b)",
        category="contextual", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-1-khoan-4-sua-doi-bo-sung-dieu-5-khoan-2-diem-b": 3,
            "60-2025-ND-CP-dieu-1-khoan-4-sua-doi-bo-sung-dieu-5-khoan-2-diem-a": 2,
        },
        relevant_documents=[_ND60],
        legal_version_scope="amended_2025",
        notes="Note: the 'before the 15th monthly' deadline in ND60 Dieu 5 Khoan 2 Diem b applies generally after funds are received, not solely to allocated-budget funding.",
    ),
    EvalQueryV2(  # C-25 | hard
        query_id="C-25",
        query="Nhà giáo có những quyền gì liên quan đến giảng dạy theo chuyên môn và bồi dưỡng nâng cao trình độ?",
        description="Contextual: teacher rights to teach in trained specialism and receive professional development",
        category="contextual", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "LUAT-GIAO-DUC-2019-dieu-70-khoan-1": 3,
            "LUAT-GIAO-DUC-2019-dieu-70-khoan-2": 3,
        },
        relevant_documents=[_LGD],
        requires_multi_chunk=True,
    ),
    EvalQueryV2(  # MC-01 | medium
        query_id="MC-01",
        query="Tôi có phải hoàn trả tiền hỗ trợ không, và những trường hợp nào được miễn?",
        description="Multi-chunk: obligation (Khoan 1) + exemption (Khoan 2) -- ND116 Dieu 6",
        category="multi_chunk", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-6-khoan-1-diem-a": 3,
            "116-2020-ND-CP-dieu-6-khoan-1-diem-b": 3,
            "116-2020-ND-CP-dieu-6-khoan-1-diem-c": 3,
            "116-2020-ND-CP-dieu-6-khoan-2-diem-a": 3,
            "116-2020-ND-CP-dieu-6-khoan-2-diem-b": 3,
            "60-2025-ND-CP-dieu-1-khoan-5-sua-doi-bo-sung-dieu-6-khoan-2-diem-c": 3,
            "116-2020-ND-CP-dieu-6-khoan-2-diem-c": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-024": 3,
        },
        relevant_documents=[_ND116, _ND60, _QA116],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
        notes="Upgraded dieu-6-khoan-2-diem-b 2->3 so all three core exemption clauses share grade 3.",
    ),
    EvalQueryV2(  # MC-02 | medium
        query_id="MC-02",
        query="Khoản nào quy định chi phí phải bồi hoàn và cách tính số tiền phải trả lại, toàn bộ hoặc một phần?",
        description="Multi-chunk: cost base (Khoan 1) + full amount (Khoan 2) + partial formula (Khoan 3) -- ND116 Dieu 8",
        category="multi_chunk", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-8-khoan-1": 3,
            "116-2020-ND-CP-dieu-8-khoan-2": 3,
            "116-2020-ND-CP-dieu-8-khoan-3": 3,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-016": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-022": 1,
        },
        relevant_documents=[_ND116, _QA116],
        requires_multi_chunk=True,
        legal_version_scope="consolidated_current",
        notes="qa-022 calibrated 2->1 (summarizes Dieu 9 recovery procedure, not Dieu 8 calculation).",
    ),
    EvalQueryV2(  # MC-03 | medium
        query_id="MC-03",
        query="Nếu nhận thông báo bồi hoàn theo điều 9 Nghị định 116, sinh viên phải nộp tiền theo quy trình nào?",
        description="Multi-chunk: full reimbursement workflow across ND116 Dieu 9 clauses",
        category="multi_chunk", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-1": 3,
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-2": 3,
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-3": 3,
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-4": 3,
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-5": 2,
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-6": 2,
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-7": 2,
            "116-2020-ND-CP-dieu-9-khoan-1": 2,
            "116-2020-ND-CP-dieu-9-khoan-2": 2,
            "116-2020-ND-CP-dieu-9-khoan-3": 2,
            "116-2020-ND-CP-dieu-9-khoan-4": 2,
            "116-2020-ND-CP-dieu-9-khoan-5": 2,
            "116-2020-ND-CP-dieu-9-khoan-6": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-022": 2,
        },
        relevant_documents=[_ND116, _ND60, _QA116],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
        notes="Recall@10 ceiling: 14 chunks have grade>=2 (> top_k=10). Do not trim valid GT chunks.",
    ),
    EvalQueryV2(  # MC-04 | medium
        query_id="MC-04",
        query="Địa phương xác định nhu cầu tuyển giáo viên rồi chuyển thành chỉ tiêu tuyển sinh theo quy trình nào tại điều 3 Nghị định 116?",
        description="Multi-chunk: demand-to-quota workflow across Dieu 3 clauses",
        category="multi_chunk", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-1-khoan-3-sua-doi-bo-sung-dieu-3-khoan-1-diem-a": 3,
            "60-2025-ND-CP-dieu-1-khoan-3-sua-doi-bo-sung-dieu-3-khoan-1-diem-b": 3,
            "60-2025-ND-CP-dieu-1-khoan-3-sua-doi-bo-sung-dieu-3-khoan-1-diem-c": 3,
            "60-2025-ND-CP-dieu-1-khoan-3-sua-doi-bo-sung-dieu-3-khoan-2-diem-a": 2,
            "60-2025-ND-CP-dieu-1-khoan-3-sua-doi-bo-sung-dieu-3-khoan-2-diem-b": 2,
            "60-2025-ND-CP-dieu-1-khoan-3-sua-doi-bo-sung-dieu-3-khoan-2-diem-c": 2,
            "60-2025-ND-CP-dieu-1-khoan-3-sua-doi-bo-sung-dieu-3-khoan-2-diem-d": 2,
            "116-2020-ND-CP-dieu-3-khoan-1": 2,
            "116-2020-ND-CP-dieu-3-khoan-2": 2,
            "116-2020-ND-CP-dieu-3-khoan-3-diem-a": 2,
            "116-2020-ND-CP-dieu-3-khoan-3-diem-b": 2,
            "116-2020-ND-CP-dieu-3-khoan-3-diem-c": 2,
            "116-2020-ND-CP-dieu-3-khoan-4": 1,
        },
        relevant_documents=[_ND116, _ND60],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
        notes="Recall@10 ceiling: 12 chunks have grade>=2 (> top_k=10). Do not trim valid GT chunks.",
    ),
    EvalQueryV2(  # MC-05 | medium
        query_id="MC-05",
        query="UBND cấp tỉnh có những trách nhiệm gì khi triển khai chính sách hỗ trợ sinh viên sư phạm?",
        description="Multi-chunk: full provincial responsibilities across ND116 Dieu 11",
        category="multi_chunk", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-1-khoan-9-sua-doi-bo-sung-dieu-11-khoan-1": 3,
            "60-2025-ND-CP-dieu-1-khoan-9-sua-doi-bo-sung-dieu-11-khoan-2": 3,
            "60-2025-ND-CP-dieu-1-khoan-9-sua-doi-bo-sung-dieu-11-khoan-3": 3,
            "60-2025-ND-CP-dieu-1-khoan-9-sua-doi-bo-sung-dieu-11-khoan-4": 3,
            "60-2025-ND-CP-dieu-1-khoan-9-sua-doi-bo-sung-dieu-11-khoan-5": 3,
            "60-2025-ND-CP-dieu-1-khoan-9-sua-doi-bo-sung-dieu-11-khoan-6": 3,
            "60-2025-ND-CP-dieu-1-khoan-9-sua-doi-bo-sung-dieu-11-khoan-7": 3,
            "60-2025-ND-CP-dieu-1-khoan-9-sua-doi-bo-sung-dieu-11-khoan-8": 3,
            "60-2025-ND-CP-dieu-1-khoan-9-sua-doi-bo-sung-dieu-11-khoan-9": 3,
            "116-2020-ND-CP-dieu-11-khoan-1": 2,
            "116-2020-ND-CP-dieu-11-khoan-2": 2,
            "116-2020-ND-CP-dieu-11-khoan-3": 2,
            "116-2020-ND-CP-dieu-11-khoan-4": 2,
            "116-2020-ND-CP-dieu-11-khoan-5": 2,
            "116-2020-ND-CP-dieu-11-khoan-6": 2,
            "116-2020-ND-CP-dieu-11-khoan-7": 2,
        },
        relevant_documents=[_ND116, _ND60],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
        notes="Recall@10 ceiling: 16 chunks have grade>=2 (> top_k=10). Do not trim valid GT chunks.",
    ),
    EvalQueryV2(  # MC-06 | medium
        query_id="MC-06",
        query="Theo quy định hiện hành sau khi Nghị định 60/2025 sửa đổi, Điều 12 Nghị định 116 giao cho cơ sở đào tạo giáo viên bao nhiêu trách nhiệm, gồm những việc gì?",
        description="Multi-chunk: all institutional responsibilities across ND116 Dieu 12 (8 clauses after ND60/2025)",
        category="multi_chunk", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-12-khoan-1": 3,
            "116-2020-ND-CP-dieu-12-khoan-2": 3,
            "60-2025-ND-CP-dieu-1-khoan-10-sua-doi-bo-sung-dieu-12-khoan-3": 3,
            "116-2020-ND-CP-dieu-12-khoan-3": 2,
            "116-2020-ND-CP-dieu-12-khoan-4": 3,
            "116-2020-ND-CP-dieu-12-khoan-5": 3,
            "116-2020-ND-CP-dieu-12-khoan-6": 3,
            "116-2020-ND-CP-dieu-12-khoan-7": 3,
            "60-2025-ND-CP-dieu-1-khoan-10-bo-sung-dieu-12-khoan-8": 3,
        },
        relevant_documents=[_ND116, _ND60],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
        notes="Clarified wording to remove 7-vs-8 clause ambiguity: original ND116/2020 had 7 clauses; amended by ND60/2025 (clause 3 amended, clause 8 added) to 8 clauses.",
    ),
    EvalQueryV2(  # MC-07 | medium
        query_id="MC-07",
        query="Theo Nghị định 60/2025, những điểm nào của khoản 1 Điều 3 tạo thành quy trình từ xác định nhu cầu đến công khai chỉ tiêu tuyển sinh?",
        description="Multi-chunk: ND60 Dieu 3 Khoan 1 workflow from local demand to public quota disclosure",
        category="multi_chunk", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-1-khoan-3-sua-doi-bo-sung-dieu-3-khoan-1-diem-a": 3,
            "60-2025-ND-CP-dieu-1-khoan-3-sua-doi-bo-sung-dieu-3-khoan-1-diem-b": 3,
            "60-2025-ND-CP-dieu-1-khoan-3-sua-doi-bo-sung-dieu-3-khoan-1-diem-c": 3,
        },
        relevant_documents=[_ND60],
        requires_multi_chunk=True,
        legal_version_scope="amended_2025",
    ),
    EvalQueryV2(  # MC-08 | medium
        query_id="MC-08",
        query="Sau sửa đổi năm 2025, Điều 5 quy định việc lập dự toán, cấp kinh phí và chi trả hỗ trợ cho sinh viên sư phạm như thế nào?",
        description="Multi-chunk: ND60 amended Dieu 5 budget planning, funding source, payment and settlement",
        category="multi_chunk", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-1-khoan-4-sua-doi-bo-sung-dieu-5-khoan-1-diem-a": 2,
            "60-2025-ND-CP-dieu-1-khoan-4-sua-doi-bo-sung-dieu-5-khoan-1-diem-b": 2,
            "60-2025-ND-CP-dieu-1-khoan-4-sua-doi-bo-sung-dieu-5-khoan-1-diem-c": 2,
            "60-2025-ND-CP-dieu-1-khoan-4-sua-doi-bo-sung-dieu-5-khoan-2-diem-a": 3,
            "60-2025-ND-CP-dieu-1-khoan-4-sua-doi-bo-sung-dieu-5-khoan-2-diem-b": 3,
            "60-2025-ND-CP-dieu-1-khoan-4-sua-doi-bo-sung-dieu-5-khoan-3": 2,
            "60-2025-ND-CP-dieu-1-khoan-4-sua-doi-bo-sung-dieu-5-khoan-4": 2,
        },
        relevant_documents=[_ND60],
        requires_multi_chunk=True,
        legal_version_scope="amended_2025",
    ),
    EvalQueryV2(  # MC-09 | hard
        query_id="MC-09",
        query="Muốn biết mình đã làm đủ thời gian để được miễn hoàn trả chưa, cần căn cứ vào cách tính thời gian, điều kiện miễn và cơ quan xác nhận nào?",
        description="Multi-chunk: full exemption verification chain -- Dieu 6 Khoan 2 + Dieu 2 + Khoan 3",
        category="multi_chunk", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-6-khoan-2-diem-a": 3,
            "116-2020-ND-CP-dieu-2-khoan-1": 3,
            "116-2020-ND-CP-dieu-2-khoan-3": 2,
        },
        relevant_documents=[_ND116],
        requires_multi_chunk=True,
        legal_version_scope="consolidated_current",
    ),
    EvalQueryV2(  # MC-10 | hard
        query_id="MC-10",
        query="Theo Luật Giáo dục 2019, nhà giáo có những quyền gì về chuyên môn, bồi dưỡng và đời sống?",
        description="Multi-chunk: full teacher rights across LGD Dieu 70 clauses",
        category="multi_chunk", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "LUAT-GIAO-DUC-2019-dieu-70-khoan-1": 3,
            "LUAT-GIAO-DUC-2019-dieu-70-khoan-2": 3,
            "LUAT-GIAO-DUC-2019-dieu-70-khoan-3": 3,
            "LUAT-GIAO-DUC-2019-dieu-70-khoan-4": 2,
            "LUAT-GIAO-DUC-2019-dieu-70-khoan-5": 2,
        },
        relevant_documents=[_LGD],
        requires_multi_chunk=True,
        notes="Note: wording 'doi song' maps loosely to dignity/protection (khoan-4) and leave (khoan-5); salary is separately in LGD Dieu 76.",
    ),
    EvalQueryV2(  # MC-11 | hard
        query_id="MC-11",
        query="Trước khi được sửa đổi, điều 5 Nghị định 116 quy định việc lập dự toán và chi trả kinh phí hỗ trợ ra sao?",
        description="Multi-chunk: ND116 Dieu 5 original budget planning and payment provisions",
        category="multi_chunk", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-5-khoan-1-diem-a": 3,
            "116-2020-ND-CP-dieu-5-khoan-1-diem-b": 3,
            "116-2020-ND-CP-dieu-5-khoan-2-diem-a": 3,
            "116-2020-ND-CP-dieu-5-khoan-2-diem-b": 3,
            "116-2020-ND-CP-dieu-5-khoan-2-diem-c": 3,
            "116-2020-ND-CP-dieu-5-khoan-3": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-002": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-013": 2,
        },
        relevant_documents=[_ND116, _QA116],
        requires_multi_chunk=True,
        legal_version_scope="original_2020",
        notes="Updated renamed IDs to dieu-5-khoan-2-diem-a/b/c (corpus metadata bug: JSON clause field still reads 'Khoan 1'). Added qa-013 covering Khoan 2 payment alongside qa-002 (Khoan 1 budgeting).",
    ),
    EvalQueryV2(  # MC-12 | hard
        query_id="MC-12",
        query="Theo Nghị định 60/2025, quy trình thu hồi tiền bồi hoàn khác nhau thế nào giữa sinh viên được giao nhiệm vụ và sinh viên được giao dự toán?",
        description="Multi-chunk: ND60 Dieu 9 recovery workflow for commissioned vs allocated-budget students",
        category="multi_chunk", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-1": 2,
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-2": 3,
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-3": 3,
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-4": 3,
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-6": 2,
            "60-2025-ND-CP-dieu-1-khoan-9-sua-doi-bo-sung-dieu-11-khoan-9": 2,
            "60-2025-ND-CP-dieu-1-khoan-10-bo-sung-dieu-12-khoan-8": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-022": 1,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-016": 1,
        },
        relevant_documents=[_ND60, _QA116],
        requires_multi_chunk=True,
        legal_version_scope="amended_2025",
        notes="Removed unrelated ND60 Dieu 9 K5 (disability waiver). Added ND60 Dieu 9 K1/K6, Dieu 11 K9, and Dieu 12 K8 detailing the two distinct recovery and KBNN deposit channels. Downgraded pre-2025 qa-022 2->1.",
    ),
    EvalQueryV2(  # MC-13 | hard
        query_id="MC-13",
        query="Theo Luật Giáo dục 2019, người học có thể được hưởng những hình thức học bổng, trợ cấp, miễn giảm học phí và hỗ trợ nào?",
        description="Multi-chunk: LGD Dieu 85 provisions on scholarships, social assistance, tuition relief and pedagogy support",
        category="multi_chunk", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "LUAT-GIAO-DUC-2019-dieu-85-khoan-1": 3,
            "LUAT-GIAO-DUC-2019-dieu-85-khoan-2": 3,
            "LUAT-GIAO-DUC-2019-dieu-85-khoan-3": 2,
            "LUAT-GIAO-DUC-2019-dieu-85-khoan-4": 3,
            "LUAT-GIAO-DUC-2019-dieu-85-khoan-5": 2,
        },
        relevant_documents=[_LGD],
        requires_multi_chunk=True,
    ),
    EvalQueryV2(  # MC-14 | hard
        query_id="MC-14",
        query="Sau khi Nghị định 60/2025 sửa đổi, trách nhiệm của cơ sở đào tạo giáo viên tại Điều 12 thay đổi hoặc được bổ sung những gì so với Nghị định 116?",
        description="Multi-chunk: ND116 Dieu 12 versus ND60 amendments to Dieu 12 Khoan 3 and new Khoan 8",
        category="multi_chunk", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-12-khoan-3": 2,
            "60-2025-ND-CP-dieu-1-khoan-10-sua-doi-bo-sung-dieu-12-khoan-3": 3,
            "60-2025-ND-CP-dieu-1-khoan-10-bo-sung-dieu-12-khoan-8": 3,
        },
        relevant_documents=[_ND60, _ND116],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="comparison_2020_vs_2025",
    ),
    EvalQueryV2(  # MC-15 | hard
        query_id="MC-15",
        query="Nghị định 60/2025 thay điều 13 cũ bằng quy định nào về nghĩa vụ của sinh viên sau khi tốt nghiệp?",
        description="Multi-chunk: ND60 Dieu 13 full beneficiary post-graduation obligations",
        category="multi_chunk", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-1-khoan-11-sua-doi-bo-sung-dieu-13-khoan-1": 3,
            "60-2025-ND-CP-dieu-1-khoan-11-sua-doi-bo-sung-dieu-13-khoan-2": 3,
            "60-2025-ND-CP-dieu-1-khoan-11-sua-doi-bo-sung-dieu-13-khoan-3": 3,
            "60-2025-ND-CP-dieu-1-khoan-11-sua-doi-bo-sung-dieu-13-khoan-4": 1,
            "60-2025-ND-CP-dieu-1-khoan-11-sua-doi-bo-sung-dieu-13-khoan-5": 2,
            "116-2020-ND-CP-dieu-13-khoan-1": 1,
            "116-2020-ND-CP-dieu-13-khoan-2": 1,
            "116-2020-ND-CP-dieu-13-khoan-3": 1,
        },
        relevant_documents=[_ND60, _ND116],
        requires_multi_chunk=True,
        legal_version_scope="comparison_2020_vs_2025",
        notes="ND60 Dieu 13 K4 calibrated 2->1 (initial pre-study application form, not post-graduation duty). requires_multi_document=False per grade>=2 convention (original ND116 clauses are grade 1 historical context).",
    ),

    # -----------------------------------------------------------------------
    # MULTI_DOCUMENT  (MD-01 .. MD-10)
    # -----------------------------------------------------------------------
    EvalQueryV2(  # MD-01 | hard
        query_id="MD-01",
        query="Luật Giáo dục 2019 ghi nhận chính sách hỗ trợ học sinh, sinh viên sư phạm như thế nào; Nghị định 116 triển khai chính sách đó ra sao và Nghị định 60/2025 sửa phạm vi đối tượng thế nào?",
        description="Multi-doc: LGD policy basis -> ND116 implementation -> ND60 scope amendment",
        category="multi_document", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "LUAT-GIAO-DUC-2019-dieu-85-khoan-4": 3,
            "116-2020-ND-CP-dieu-1-khoan-1": 2,
            "60-2025-ND-CP-dieu-1-khoan-1-sua-doi-bo-sung-dieu-1-khoan-1": 3,
            "60-2025-ND-CP-dieu-1-khoan-2-sua-doi-bo-sung-dieu-1-khoan-2-diem-b": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-001": 1,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-030": 1,
        },
        relevant_documents=[_LGD, _ND116, _ND60, _QA116],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="comparison_2020_vs_2025",
    ),
    EvalQueryV2(  # MD-02 | hard
        query_id="MD-02",
        query="Luật Giáo dục 2019 có quy định nào liên quan đến việc sinh viên sư phạm phải hoàn trả tiền hỗ trợ sau khi tốt nghiệp?",
        description="Multi-doc: LGD authority for support + ND116 repayment obligation",
        category="multi_document", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "LUAT-GIAO-DUC-2019-dieu-85-khoan-4": 3,
            "116-2020-ND-CP-dieu-6-khoan-1-diem-a": 3,
            "116-2020-ND-CP-dieu-6-khoan-1-diem-b": 3,
            "116-2020-ND-CP-dieu-6-khoan-1-diem-c": 3,
            "116-2020-ND-CP-dieu-8-khoan-1": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-019": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-023": 2,
        },
        relevant_documents=[_LGD, _ND116, _QA116],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
    ),
    EvalQueryV2(  # MD-03 | hard
        query_id="MD-03",
        query="Nghị định 60/2025 đã thay đổi trách nhiệm của cơ sở đào tạo giáo viên tại Điều 12 như thế nào so với Nghị định 116?",
        description="Multi-doc: ND116 Dieu 12 versus ND60 amendments to Dieu 12 Khoan 3 and new Khoan 8",
        category="multi_document", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-12-khoan-3": 3,
            "60-2025-ND-CP-dieu-1-khoan-10-sua-doi-bo-sung-dieu-12-khoan-3": 3,
            "60-2025-ND-CP-dieu-1-khoan-10-bo-sung-dieu-12-khoan-8": 3,
        },
        relevant_documents=[_ND116, _ND60],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="comparison_2020_vs_2025",
    ),
    EvalQueryV2(  # MD-04 | hard
        query_id="MD-04",
        query="Theo Luật Giáo dục 2019, nhà giáo được xác định về vị trí, tiêu chuẩn nhà giáo như thế nào, và các quy định đó liên quan thế nào đến phạm vi đào tạo giáo viên của Nghị định 116?",
        description="Multi-doc: LGD teacher role and standards mapped to ND116 teacher-training policy scope",
        category="multi_document", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "LUAT-GIAO-DUC-2019-dieu-66-khoan-1": 3,
            "LUAT-GIAO-DUC-2019-dieu-66-khoan-2": 3,
            "LUAT-GIAO-DUC-2019-dieu-67-khoan-1": 3,
            "LUAT-GIAO-DUC-2019-dieu-67-khoan-2": 3,
            "LUAT-GIAO-DUC-2019-dieu-67-khoan-3": 3,
            "LUAT-GIAO-DUC-2019-dieu-67-khoan-4": 3,
            "LUAT-GIAO-DUC-2019-dieu-85-khoan-4": 3,
            "116-2020-ND-CP-dieu-1-khoan-1": 2,
        },
        relevant_documents=[_LGD, _ND116],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
    ),
    EvalQueryV2(  # MD-05 | hard
        query_id="MD-05",
        query="Cần đối chiếu những quy định nào trong Luật Giáo dục 2019, Nghị định 116 và Nghị định 60/2025 để xác định chính sách hỗ trợ, trường hợp phải bồi hoàn và trách nhiệm của người nhận hỗ trợ?",
        description="Multi-doc: cross-corpus synthesis -- support, repayment and beneficiary duties",
        category="multi_document", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "LUAT-GIAO-DUC-2019-dieu-85-khoan-4": 3,
            "116-2020-ND-CP-dieu-4-khoan-1": 3,
            "116-2020-ND-CP-dieu-4-khoan-2": 3,
            "116-2020-ND-CP-dieu-6-khoan-1-diem-a": 3,
            "116-2020-ND-CP-dieu-6-khoan-1-diem-b": 3,
            "116-2020-ND-CP-dieu-6-khoan-1-diem-c": 3,
            "116-2020-ND-CP-dieu-8-khoan-1": 2,
            "116-2020-ND-CP-dieu-8-khoan-2": 3,
            "116-2020-ND-CP-dieu-8-khoan-3": 3,
            "60-2025-ND-CP-dieu-1-khoan-11-sua-doi-bo-sung-dieu-13-khoan-1": 3,
            "60-2025-ND-CP-dieu-1-khoan-11-sua-doi-bo-sung-dieu-13-khoan-2": 3,
            "60-2025-ND-CP-dieu-1-khoan-11-sua-doi-bo-sung-dieu-13-khoan-3": 3,
            "60-2025-ND-CP-dieu-1-khoan-11-sua-doi-bo-sung-dieu-13-khoan-4": 2,
            "60-2025-ND-CP-dieu-1-khoan-11-sua-doi-bo-sung-dieu-13-khoan-5": 2,
        },
        relevant_documents=[_LGD, _ND116, _ND60],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
        notes="Upgraded dieu-8-khoan-1 1->2 (reimbursement cost base definition). Recall@10 ceiling: 14 chunks have grade>=2 (> top_k=10). Do not trim valid GT chunks.",
    ),
    EvalQueryV2(  # MD-06 | hard
        query_id="MD-06",
        query="Luật Giáo dục 2019 quy định nhà giáo phải thực hiện những nhiệm vụ gì, và Nghị định 116 yêu cầu cơ sở đào tạo giáo viên bảo đảm chất lượng, đào tạo ra sao?",
        description="Multi-doc: teacher duties under LGD mapped to training and quality responsibilities under ND116",
        category="multi_document", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "LUAT-GIAO-DUC-2019-dieu-69-khoan-1": 3,
            "LUAT-GIAO-DUC-2019-dieu-69-khoan-2": 3,
            "LUAT-GIAO-DUC-2019-dieu-69-khoan-3": 3,
            "LUAT-GIAO-DUC-2019-dieu-69-khoan-4": 3,
            "116-2020-ND-CP-dieu-12-khoan-1": 3,
            "116-2020-ND-CP-dieu-12-khoan-6": 3,
        },
        relevant_documents=[_LGD, _ND116],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
    ),
    EvalQueryV2(  # MD-07 | hard
        query_id="MD-07",
        query="Nghị định 60/2025 có thay đổi điều kiện hưởng hỗ trợ hoặc được miễn bồi hoàn so với Nghị định 116 ban đầu không? Cụ thể là gì?",
        description="Multi-doc: ND116 eligibility/exemption vs ND60 amendments",
        category="multi_document", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-1-khoan-5-sua-doi-bo-sung-dieu-6-khoan-2-diem-c": 3,
            "116-2020-ND-CP-dieu-6-khoan-2-diem-c": 2,
            "116-2020-ND-CP-dieu-6-khoan-2-diem-a": 3,
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-5": 3,
            "116-2020-ND-CP-dieu-9-khoan-4": 2,
            "60-2025-ND-CP-dieu-1-khoan-1-sua-doi-bo-sung-dieu-1-khoan-1": 2,
            "116-2020-ND-CP-dieu-1-khoan-2-diem-a": 1,
        },
        relevant_documents=[_ND116, _ND60],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="comparison_2020_vs_2025",
        notes="Added ND60 amendment to Dieu 6 Khoan 2 Diem c (grade 3) paired with original ND116 Diem c (grade 2).",
    ),
    EvalQueryV2(  # MD-08 | hard
        query_id="MD-08",
        query="Luật Giáo dục 2019 quy định chính sách miễn, giảm học phí và hỗ trợ đối với sinh viên sư phạm ra sao, và Nghị định 116 cụ thể hóa hỗ trợ này như thế nào?",
        description="Multi-doc: LGD fee relief and pedagogy support versus ND116 implementation",
        category="multi_document", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "LUAT-GIAO-DUC-2019-dieu-85-khoan-2": 3,
            "LUAT-GIAO-DUC-2019-dieu-85-khoan-4": 3,
            "116-2020-ND-CP-dieu-4-khoan-1": 3,
            "116-2020-ND-CP-dieu-1-khoan-1": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-001": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-004": 2,
        },
        relevant_documents=[_LGD, _ND116, _QA116],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
    ),
    EvalQueryV2(  # MD-09 | hard
        query_id="MD-09",
        query="Nghị định 116 quy định các hình thức giao nhiệm vụ, đặt hàng và đấu thầu đào tạo giáo viên như thế nào, và Nghị định 60/2025 thay đổi cơ chế này ra sao?",
        description="Multi-doc: teacher-training procurement/commissioning forms before and after ND60",
        category="multi_document", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-3-khoan-3-diem-a": 3,
            "116-2020-ND-CP-dieu-3-khoan-3-diem-b": 3,
            "116-2020-ND-CP-dieu-3-khoan-3-diem-c": 3,
            "60-2025-ND-CP-dieu-1-khoan-3-sua-doi-bo-sung-dieu-3-khoan-2-diem-a": 3,
            "60-2025-ND-CP-dieu-1-khoan-3-sua-doi-bo-sung-dieu-3-khoan-2-diem-b": 3,
            "60-2025-ND-CP-dieu-1-khoan-3-sua-doi-bo-sung-dieu-3-khoan-2-diem-c": 2,
            "60-2025-ND-CP-dieu-1-khoan-3-sua-doi-bo-sung-dieu-3-khoan-2-diem-d": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-010": 2,
        },
        relevant_documents=[_ND116, _ND60, _QA116],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="comparison_2020_vs_2025",
    ),
    EvalQueryV2(  # MD-10 | hard
        query_id="MD-10",
        query="Quy định về chức danh giáo sư, phó giáo sư trong Luật Giáo dục 2019 liên quan gì đến chính sách đào tạo giáo viên trong các Nghị định?",
        description="Multi-doc: LGD Dieu 68 professor titles vs ND116 pedagogy training policy",
        category="multi_document", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "LUAT-GIAO-DUC-2019-dieu-68-khoan-1": 3,
            "LUAT-GIAO-DUC-2019-dieu-68-khoan-2": 2,
            "116-2020-ND-CP-dieu-1-khoan-1": 1,
        },
        relevant_documents=[_LGD, _ND116],
        legal_version_scope="consolidated_current",
        review_status="MANUAL_REVIEW",
        notes="MANUAL_REVIEW: The connection between GS/PGS titles (LGD Dieu 68) and ND116 pedagogy training support is weak/indirect. requires_multi_document=False per grade>=2 convention (only LGD has grade>=2 chunks). Pending decision whether to retain as cross-document hard negative or rephrase.",
    ),

    # -----------------------------------------------------------------------
    # COMPLEX_QA  (CQ-01 .. CQ-10)
    # -----------------------------------------------------------------------
    EvalQueryV2(  # CQ-01 | hard
        query_id="CQ-01",
        query="Một sinh viên sư phạm đã nhận hỗ trợ nhưng sau khi tốt nghiệp quá 2 năm vẫn không làm trong ngành giáo dục; quy định nào áp dụng và số tiền phải trả là bao nhiêu?",
        description="Complex Q&A: no education employment 2 years post-graduation -> full reimbursement",
        category="complex_qa", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-6-khoan-1-diem-a": 3,
            "116-2020-ND-CP-dieu-8-khoan-1": 3,
            "116-2020-ND-CP-dieu-8-khoan-2": 3,
            "116-2020-ND-CP-dieu-6-khoan-2-diem-a": 2,
            "116-2020-ND-CP-dieu-9-khoan-2": 2,
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-2": 2,
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-3": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-017": 3,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-019": 1,
        },
        relevant_documents=[_ND116, _ND60, _QA116],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
        notes="Synced _ND60 and requires_multi_document=True. qa-019 calibrated 2->1 (private-school Q&A is indirect context).",
    ),
    EvalQueryV2(  # CQ-02 | hard
        query_id="CQ-02",
        query="Sinh viên vẫn đang học, tự thôi học giữa chừng và đã nhận học phí cùng sinh hoạt phí; phải tra quy định nào để tính số tiền phải trả lại?",
        description="Complex Q&A: voluntary withdrawal during study -- obligation and calculation",
        category="complex_qa", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-6-khoan-1-diem-c": 3,
            "116-2020-ND-CP-dieu-8-khoan-1": 3,
            "116-2020-ND-CP-dieu-8-khoan-2": 3,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-028": 1,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-027": 2,
        },
        relevant_documents=[_ND116, _QA116],
        requires_multi_chunk=True,
        legal_version_scope="consolidated_current",
        notes="qa-028 calibrated 2->1 (disciplinary expulsion vs voluntary withdrawal).",
    ),
    EvalQueryV2(  # CQ-03 | hard
        query_id="CQ-03",
        query="Sinh viên đã làm trong ngành giáo dục nhưng chưa đủ thời gian bắt buộc; muốn biết có phải trả toàn bộ hay một phần và theo công thức nào thì cần xem những điều Khoản nào?",
        description="Complex Q&A: insufficient service + partial vs full reimbursement formula",
        category="complex_qa", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-6-khoan-1-diem-b": 3,
            "116-2020-ND-CP-dieu-8-khoan-1": 3,
            "116-2020-ND-CP-dieu-8-khoan-2": 2,
            "116-2020-ND-CP-dieu-8-khoan-3": 3,
            "116-2020-ND-CP-dieu-2-khoan-1": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-018": 1,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-016": 2,
        },
        relevant_documents=[_ND116, _QA116],
        requires_multi_chunk=True,
        legal_version_scope="consolidated_current",
        notes="Added dieu-8-khoan-2 (grade 2) to contrast full vs partial reimbursement as asked.",
    ),
    EvalQueryV2(  # CQ-04 | hard
        query_id="CQ-04",
        query="Một sinh viên thuộc diện giao nhiệm vụ đã bị xác định phải bồi hoàn; cơ quan nào thu hồi và sinh viên phải nộp trả theo quy trình nào sau sửa đổi năm 2025?",
        description="Complex Q&A: commissioned student, recovery authority and process under ND60",
        category="complex_qa", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-3": 3,
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-4": 3,
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-6": 2,
            "60-2025-ND-CP-dieu-1-khoan-11-sua-doi-bo-sung-dieu-13-khoan-3": 3,
            "60-2025-ND-CP-dieu-1-khoan-11-sua-doi-bo-sung-dieu-13-khoan-5": 2,
            "116-2020-ND-CP-dieu-9-khoan-3": 1,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-022": 1,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-016": 1,
        },
        relevant_documents=[_ND60, _ND116, _QA116],
        requires_multi_chunk=True,
        legal_version_scope="amended_2025",
        notes="Removed unrelated ND60 Dieu 9 K5 (disability waiver). Added ND60 Dieu 9 K6 (5-day KBNN deposit) and Dieu 13 K5 (receipt copy submission). requires_multi_document=False per grade>=2 convention (only ND60 has grade>=2 chunks).",
    ),
    EvalQueryV2(  # CQ-05 | hard
        query_id="CQ-05",
        query="Một sinh viên được hưởng hỗ trợ nhưng thuộc trường hợp suy giảm khả năng lao động từ 61% trở lên; theo quy định sửa đổi, có được miễn bồi hoàn không và điều kiện là gì?",
        description="Complex Q&A: disability >=61% and reimbursement waiver",
        category="complex_qa", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-1-khoan-7-sua-doi-bo-sung-dieu-9-khoan-5": 3,
            "116-2020-ND-CP-dieu-9-khoan-4": 2,
        },
        relevant_documents=[_ND60, _ND116],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
        review_status="MANUAL_REVIEW",
        notes="MANUAL_REVIEW: Terminology nuance -- question asks 'mien boi hoan', whereas ND60 Dieu 9 Khoan 5 uses 'xoa kinh phi boi hoan' for >=61% disability / death vs 'mien, giam' for tuition-relief policy beneficiaries.",
    ),
    EvalQueryV2(  # CQ-06 | hard
        query_id="CQ-06",
        query="Muốn xác định rõ thời gian công tác tối thiểu để không phải hoàn trả tiền, cần kết hợp quy định về cách tính tháng và quy định về thời gian đủ điều kiện miễn trừ như thế nào?",
        description="Complex Q&A: minimum service calculation -- rounding rule + exemption duration",
        category="complex_qa", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-2-khoan-1": 3,
            "116-2020-ND-CP-dieu-6-khoan-2-diem-a": 3,
            "116-2020-ND-CP-dieu-4-khoan-2": 2,
            "116-2020-ND-CP-dieu-2-khoan-2-diem-a": 2,
        },
        relevant_documents=[_ND116],
        requires_multi_chunk=True,
        legal_version_scope="consolidated_current",
        review_status="MANUAL_REVIEW",
        notes="MANUAL_REVIEW: Pending domain confirmation whether 116-2020-ND-CP-dieu-4-khoan-2 (10-month/year support cap & credit conversion) should remain grade 2 supporting context or be downgraded to grade 1.",
    ),
    EvalQueryV2(  # CQ-07 | hard
        query_id="CQ-07",
        query="Một sinh viên thuộc hộ nghèo học sư phạm; ngoài hỗ trợ theo Nghị định 116, họ còn được hưởng thêm chính sách gì từ Nhà nước?",
        description="Complex Q&A: poor-household student -- ND116 support plus LGD tuition-relief policy",
        category="complex_qa", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-4-khoan-1": 2,
            "LUAT-GIAO-DUC-2019-dieu-85-khoan-1": 2,
            "LUAT-GIAO-DUC-2019-dieu-85-khoan-2": 3,
            "LUAT-GIAO-DUC-2019-dieu-85-khoan-4": 3,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-007": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-001": 1,
        },
        relevant_documents=[_ND116, _LGD, _QA116],
        requires_multi_document=True,
        requires_multi_chunk=True,
        legal_version_scope="consolidated_current",
        notes="Added LGD 2019 Dieu 85 Khoan 1 (grade 2, cross-referenced in Khoan 4). qa-001 calibrated 2->1 (duplicates dieu-4-khoan-1).",
    ),
    EvalQueryV2(  # CQ-08 | hard
        query_id="CQ-08",
        query="Khi so sánh trách nhiệm của UBND cấp tỉnh theo Nghị định 116 và theo Nghị định 60/2025, các điểm mới bổ sung là gì?",
        description="Complex Q&A: provincial responsibilities comparison ND116 Dieu 11 vs ND60 amended Dieu 11",
        category="complex_qa", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-11-khoan-1": 2,
            "116-2020-ND-CP-dieu-11-khoan-2": 2,
            "116-2020-ND-CP-dieu-11-khoan-3": 2,
            "116-2020-ND-CP-dieu-11-khoan-4": 2,
            "116-2020-ND-CP-dieu-11-khoan-5": 2,
            "116-2020-ND-CP-dieu-11-khoan-6": 2,
            "116-2020-ND-CP-dieu-11-khoan-7": 2,
            "60-2025-ND-CP-dieu-1-khoan-9-sua-doi-bo-sung-dieu-11-khoan-1": 3,
            "60-2025-ND-CP-dieu-1-khoan-9-sua-doi-bo-sung-dieu-11-khoan-2": 3,
            "60-2025-ND-CP-dieu-1-khoan-9-sua-doi-bo-sung-dieu-11-khoan-3": 3,
            "60-2025-ND-CP-dieu-1-khoan-9-sua-doi-bo-sung-dieu-11-khoan-4": 3,
            "60-2025-ND-CP-dieu-1-khoan-9-sua-doi-bo-sung-dieu-11-khoan-5": 3,
            "60-2025-ND-CP-dieu-1-khoan-9-sua-doi-bo-sung-dieu-11-khoan-6": 3,
            "60-2025-ND-CP-dieu-1-khoan-9-sua-doi-bo-sung-dieu-11-khoan-7": 3,
            "60-2025-ND-CP-dieu-1-khoan-9-sua-doi-bo-sung-dieu-11-khoan-8": 3,
            "60-2025-ND-CP-dieu-1-khoan-9-sua-doi-bo-sung-dieu-11-khoan-9": 3,
        },
        relevant_documents=[_ND116, _ND60],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="comparison_2020_vs_2025",
        notes="Recall@10 ceiling: 16 chunks have grade>=2 (> top_k=10). Do not trim valid GT chunks.",
    ),
    EvalQueryV2(  # CQ-09 | hard
        query_id="CQ-09",
        query="Giả sử một sinh viên sư phạm tốt nghiệp, được điều động sang làm việc tại cơ quan quản lý nhà nước về giáo dục cấp huyện; điều đó có được tính là công tác trong ngành giáo dục không và có phải hoàn trả tiền không?",
        description="Complex Q&A: civil servant at district education management body -- education sector definition + exemption",
        category="complex_qa", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-6-khoan-2-diem-a": 3,
            "116-2020-ND-CP-dieu-2-khoan-2-diem-b": 3,
            "116-2020-ND-CP-dieu-2-khoan-3": 1,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-019": 1,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-009": 2,
        },
        relevant_documents=[_ND116, _QA116],
        requires_multi_chunk=True,
        legal_version_scope="consolidated_current",
        notes="Removed non-existent 116-2020-ND-CP-dieu-2-khoan-2-diem-c (ND116 Dieu 2 Khoan 2 has only Diem a and Diem b). Calibrated qa-019 2->1 (mainly covers private schools).",
    ),
    EvalQueryV2(  # CQ-10 | hard
        query_id="CQ-10",
        query="Một trường đại học sư phạm đào tạo theo tín chỉ muốn tính tổng kinh phí hỗ trợ cả khóa; mức hỗ trợ học phí và giới hạn tối đa theo Nghị định 116 được xác định như thế nào?",
        description="Complex Q&A: credit-based tuition support and whole-course support cap (ND116 Dieu 4)",
        category="complex_qa", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-4-khoan-1": 3,
            "116-2020-ND-CP-dieu-4-khoan-2": 3,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-001": 2,
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-003": 2,
        },
        relevant_documents=[_ND116, _QA116],
        requires_multi_chunk=True,
        legal_version_scope="original_2020",
    ),
    EvalQueryV2(  # OOS-01 | easy
        query_id="OOS-01",
        query="Luật Lao động 2019 quy định về sa thải người lao động trái pháp luật như thế nào?",
        description="OOS: Labour Law 2019 -- unfair dismissal (not in corpus)",
        category="out_of_scope", difficulty="easy", is_answerable=False,
        relevant_chunks={}, relevant_documents=[],
        notes="Corpus contains no Labour Law provisions.",
    ),
    EvalQueryV2(  # OOS-02 | medium
        query_id="OOS-02",
        query="Nghị định 71/2020/NĐ-CP quy định lộ trình nâng chuẩn trình độ giáo viên mầm non như thế nào?",
        description="OOS: ND71/2020 teacher upskilling roadmap -- referenced but not in corpus",
        category="out_of_scope", difficulty="medium", is_answerable=False,
        relevant_chunks={}, relevant_documents=[],
        notes="ND116 Dieu 1 Khoan 3 excludes this group and references ND71/2020, but its content is absent.",
    ),
    EvalQueryV2(  # OOS-03 | easy
        query_id="OOS-03",
        query="Theo Bộ luật Hình sự, hành vi gian lận trong thi cử đại học bị xử lý như thế nào?",
        description="OOS: Criminal Code on examination fraud (entirely outside corpus)",
        category="out_of_scope", difficulty="easy", is_answerable=False,
        relevant_chunks={}, relevant_documents=[],
    ),

    # -----------------------------------------------------------------------
    # INVALID  (INV-01 .. INV-02)
    # -----------------------------------------------------------------------
    EvalQueryV2(  # INV-01 | easy
        query_id="INV-01",
        query="asdfghjkl qwerty 12345 nghi dinh su pham ???",
        description="Invalid: keyboard noise + random legal keywords -- nonsensical query",
        category="invalid", difficulty="easy", is_answerable=False,
        relevant_chunks={}, relevant_documents=[],
        notes="Intentional noise query with no coherent information need.",
    ),
    EvalQueryV2(  # INV-02 | easy
        query_id="INV-02",
        query="Giá vàng hôm nay là bao nhiêu? Tỷ giá đô la Mỹ?",
        description="Invalid: commodity/forex price query -- completely unrelated to legal domain",
        category="invalid", difficulty="easy", is_answerable=False,
        relevant_chunks={}, relevant_documents=[],
        notes="Real-world consumer question with zero overlap with the legal corpus.",
    ),

    # -----------------------------------------------------------------------
    # SUPPLEMENTARY REPRESENTATIVE QUERIES (Q101 .. Q110)
    # Added to cover uncovered corpus provisions, short keyword queries,
    # non-'?' queries, exact/hard, semantic/easy, missing-circular OOS,
    # and underspecified/ambiguous queries.
    # -----------------------------------------------------------------------
    EvalQueryV2(  # E-16 | easy
        query_id="E-16",
        query="hiệu lực Nghị định 60/2025 năm học áp dụng",
        description="Exact (short, no '?'): ND60 Dieu 3 Khoan 1 -- effective date and first applicable school year",
        category="exact", difficulty="easy", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-3-khoan-1": 3,
        },
        relevant_documents=[_ND60],
        legal_version_scope="amended_2025",
        notes="Added to cover uncovered ND60 Dieu 3 Khoan 1 and introduce concise non-interrogative keyword queries.",
    ),
    EvalQueryV2(  # E-17 | hard
        query_id="E-17",
        query="đối chiếu bãi bỏ cụm từ hoặc đấu thầu tại Điều 7 Nghị định 116",
        description="Exact (hard, no '?'): cross-reference ND60 Dieu 2 Khoan 3 repealing 'hoac dau thau' across ND116 Dieu 7 K3-K5",
        category="exact", difficulty="hard", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-2-khoan-3": 3,
            "116-2020-ND-CP-dieu-7-khoan-3": 2,
            "116-2020-ND-CP-dieu-7-khoan-4": 2,
            "116-2020-ND-CP-dieu-7-khoan-5": 2,
        },
        relevant_documents=[_ND60, _ND116],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="comparison_2020_vs_2025",
        notes="Fills exact/hard gap and covers previously uncovered ND116 Dieu 7 Khoan 3, 4, and 5.",
    ),
    EvalQueryV2(  # S-21 | easy
        query_id="S-21",
        query="trách nhiệm Bộ Tài chính 60/2025",
        description="Semantic (short keyword, easy): Ministry of Finance budget duty added by ND60",
        category="semantic", difficulty="easy", is_answerable=True,
        relevant_chunks={
            "60-2025-ND-CP-dieu-1-khoan-8-bo-sung-dieu-10-khoan-3": 3,
        },
        relevant_documents=[_ND60],
        legal_version_scope="amended_2025",
        notes="Fills semantic/easy and short keyword (3-8 words) gaps; covers uncovered ND60 Dieu 10 Khoan 3.",
    ),
    EvalQueryV2(  # S-22 | easy
        query_id="S-22",
        query="giáo viên nâng chuẩn Nghị định 71/2020",
        description="Semantic (short keyword, easy): exclusion of ND71/2020 upgrade training from ND116",
        category="semantic", difficulty="easy", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-1-khoan-3": 3,
        },
        relevant_documents=[_ND116],
        legal_version_scope="original_2020",
        notes="Fills semantic/easy and short keyword (3-8 words) gaps; covers uncovered ND116 Dieu 1 Khoan 3.",
    ),
    EvalQueryV2(  # S-23 | easy
        query_id="S-23",
        query="tiền lương phụ cấp đặc thù nhà giáo",
        description="Semantic (short keyword, easy): teacher salary and special professional allowance under LGD 2019",
        category="semantic", difficulty="easy", is_answerable=True,
        relevant_chunks={
            "LUAT-GIAO-DUC-2019-dieu-76": 3,
            "LUAT-GIAO-DUC-2019-dieu-77-khoan-2": 2,
            "LUAT-GIAO-DUC-2019-dieu-77-khoan-3": 1,
        },
        relevant_documents=[_LGD],
        legal_version_scope="not_applicable",
        notes="Fills semantic/easy, short keyword (<=8 words), and expands LGD 2019 teacher-policy coverage.",
    ),
    EvalQueryV2(  # C-26 | medium
        query_id="C-26",
        query="thời hạn xét duyệt đơn đăng ký hỗ trợ",
        description="Contextual (short, no '?'): 15-day confirmation and approval deadline after registration closes",
        category="contextual", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-7-khoan-5": 3,
            "116-2020-ND-CP-dieu-7-khoan-2": 2,
        },
        relevant_documents=[_ND116],
        legal_version_scope="consolidated_current",
        notes="Covers uncovered ND116 Dieu 7 Khoan 5 (15-day approval deadline). Note ND60 Dieu 2 Khoan 3 repealed 'hoac dau thau' in K5.",
    ),
    EvalQueryV2(  # C-27 | medium
        query_id="C-27",
        query="ý kiến gia đình trong đơn cam kết bồi hoàn cũ",
        description="Contextual (no '?'): family-opinion section in original ND116 Mau 01 application form",
        category="contextual", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "hoi-dap-nghi-dinh-116-2020-nd-cp-qa-006": 3,
            "116-2020-ND-CP-dieu-7-khoan-2": 2,
        },
        relevant_documents=[_QA116, _ND116],
        legal_version_scope="original_2020",
        notes="Covers previously uncovered qa-006 referencing original ND116 Mau 01 (note ND60 amended Mau 01).",
    ),
    EvalQueryV2(  # MC-16 | medium
        query_id="MC-16",
        query="phân công trách nhiệm của Bộ Giáo dục, các bộ ngành khác và Bộ Tài chính trong Điều 10",
        description="Multi-chunk (no '?'): consolidated Dieu 10 ministerial responsibilities across ND116 and ND60",
        category="multi_chunk", difficulty="medium", is_answerable=True,
        relevant_chunks={
            "116-2020-ND-CP-dieu-10-khoan-1-diem-a": 2,
            "116-2020-ND-CP-dieu-10-khoan-1-diem-b": 2,
            "116-2020-ND-CP-dieu-10-khoan-1-diem-c": 2,
            "116-2020-ND-CP-dieu-10-khoan-1-diem-d": 2,
            "116-2020-ND-CP-dieu-10-khoan-2": 3,
            "60-2025-ND-CP-dieu-1-khoan-8-bo-sung-dieu-10-khoan-3": 3,
        },
        relevant_documents=[_ND116, _ND60],
        requires_multi_chunk=True,
        requires_multi_document=True,
        legal_version_scope="consolidated_current",
        notes="Covers uncovered ND116 Dieu 10 Khoan 1 Diem d and Khoan 2 together with ND60 Khoan 3.",
    ),
    EvalQueryV2(  # OOS-04 | hard
        query_id="OOS-04",
        query="Thông tư hướng dẫn mức trần dạy thêm, học thêm tự nguyện và thu tiền dạy thêm ngoài nhà trường quy định như thế nào?",
        description="OOS (in-domain missing document): voluntary extra-tutoring circular absent from corpus",
        category="out_of_scope", difficulty="hard", is_answerable=False,
        relevant_chunks={}, relevant_documents=[],
        legal_version_scope="not_applicable",
        notes="Education-domain topic related to teaching, but implementing circulars on voluntary extra tutoring are not in the corpus (unlike LGD 2019 Dieu 22 Khoan 5).",
    ),
    EvalQueryV2(  # INV-03 | medium
        query_id="INV-03",
        query="mức tiền hỗ trợ theo điều đó là bao nhiêu?",
        description="Invalid (underspecified): ambiguous reference lacking document, article, and beneficiary context",
        category="invalid", difficulty="medium", is_answerable=False,
        relevant_chunks={}, relevant_documents=[],
        legal_version_scope="not_applicable",
        notes="Tests handling of underspecified user queries missing essential legal referent.",
    ),
]


# ===========================================================================
# Dataset validation
# ===========================================================================

def _check_duplicate_relevant_chunk_keys_ast(source_path: Path) -> list[str]:
    """Inspect Python source AST for duplicate string keys inside relevant_chunks dicts."""
    source = source_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(source_path))
    errors: list[str] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        func_name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
        if func_name != "EvalQueryV2":
            continue

        qid = f"line {node.lineno}"
        rc_node: ast.Dict | None = None
        for kw in node.keywords:
            if kw.arg == "query_id" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                qid = kw.value.value
            elif kw.arg == "relevant_chunks" and isinstance(kw.value, ast.Dict):
                rc_node = kw.value

        if rc_node is None:
            continue

        seen: dict[str, int] = {}
        for key in rc_node.keys:
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                if key.value in seen:
                    errors.append(
                        f"[{qid}] Duplicate dict key in relevant_chunks: {key.value!r} "
                        f"(lines {seen[key.value]} and {key.lineno})"
                    )
                else:
                    seen[key.value] = key.lineno

    return errors


def _load_corpus_chunks(chunks_path: Path) -> dict[str, dict[str, Any]]:
    """Load legal_chunks.jsonl into a dict keyed by exact chunk_id."""
    if not chunks_path.exists():
        raise FileNotFoundError(f"Corpus chunks file not found: {chunks_path}")

    corpus: dict[str, dict[str, Any]] = {}
    with chunks_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            cid = row.get("chunk_id")
            if not isinstance(cid, str) or not cid.strip():
                raise ValueError(f"Invalid chunk_id at {chunks_path}:{line_no}")
            if cid in corpus:
                raise ValueError(f"Duplicate chunk_id {cid!r} in corpus {chunks_path}:{line_no}")
            corpus[cid] = row
    return corpus


def _validate_queries_internal(
    queries: list[EvalQueryV2],
    eval_source_path: Path | None = None,
) -> tuple[list[str], Counter, Counter, list[EvalQueryV2], list[EvalQueryV2]]:
    """Run corpus-independent schema, ID, metadata, and optional AST checks."""
    errors: list[str] = []

    if eval_source_path is not None:
        errors.extend(_check_duplicate_relevant_chunk_keys_ast(eval_source_path))

    seen_ids: dict[str, int] = {}
    for idx, q in enumerate(queries, start=1):
        label = q.query_id.strip() if isinstance(q.query_id, str) else ""
        if not label:
            errors.append(f"[index {idx}] Missing explicit query_id for query: {q.query[:60]!r}")
            label = f"index-{idx}"
        elif label in seen_ids:
            errors.append(f"[{label}] Duplicate query_id (first seen at index {seen_ids[label]}, again at {idx})")
        else:
            seen_ids[label] = idx

        if not isinstance(q.query, str) or not q.query.strip():
            errors.append(f"[{label}] Empty or invalid query text")
        if q.category not in CATEGORIES:
            errors.append(f"[{label}] Invalid category: {q.category!r}")
        if q.difficulty not in DIFFICULTIES:
            errors.append(f"[{label}] Invalid difficulty: {q.difficulty!r}")
        if q.legal_version_scope not in LEGAL_VERSION_SCOPES:
            errors.append(f"[{label}] Invalid legal_version_scope: {q.legal_version_scope!r}")
        if q.review_status not in REVIEW_STATUSES:
            errors.append(f"[{label}] Invalid review_status: {q.review_status!r}")

        if len(q.relevant_documents) != len(set(q.relevant_documents)):
            errors.append(f"[{label}] Duplicate titles in relevant_documents: {q.relevant_documents!r}")

        if q.is_answerable:
            if q.category in UNANSWERABLE_CATEGORIES:
                errors.append(f"[{label}] Answerable query has unanswerable category: {q.category!r}")
            if not q.relevant_chunks:
                errors.append(f"[{label}] Answerable query has empty relevant_chunks")
            else:
                for cid, grade in q.relevant_chunks.items():
                    if isinstance(grade, bool) or not isinstance(grade, int) or grade not in (1, 2, 3):
                        errors.append(f"[{label}] Invalid grade {grade!r} for chunk {cid!r}")
                n_g23 = sum(1 for g in q.relevant_chunks.values() if isinstance(g, int) and not isinstance(g, bool) and g >= 2)
                if n_g23 == 0:
                    errors.append(f"[{label}] Answerable query has no chunk with grade >= 2")
                if q.requires_multi_chunk and n_g23 < 2:
                    errors.append(
                        f"[{label}] requires_multi_chunk=True but only {n_g23} chunk(s) have grade >= 2"
                    )
        else:
            if q.category not in UNANSWERABLE_CATEGORIES:
                errors.append(f"[{label}] Unanswerable query has answerable category: {q.category!r}")
            if q.relevant_chunks:
                errors.append(f"[{label}] Unanswerable query has relevant_chunks: {list(q.relevant_chunks)!r}")
            if q.relevant_documents:
                errors.append(f"[{label}] Unanswerable query has relevant_documents: {q.relevant_documents!r}")
            if q.requires_multi_chunk or q.requires_multi_document:
                errors.append(f"[{label}] Unanswerable query cannot set requires_multi_chunk or requires_multi_document")
            if q.legal_version_scope != "not_applicable":
                errors.append(
                    f"[{label}] Unanswerable query should have legal_version_scope='not_applicable', "
                    f"got {q.legal_version_scope!r}"
                )

    cats = Counter(q.category for q in queries)
    diffs = Counter(q.difficulty for q in queries)
    answerable = [q for q in queries if q.is_answerable]
    unanswerable = [q for q in queries if not q.is_answerable]
    return errors, cats, diffs, answerable, unanswerable


def validate_dataset(
    queries: list[EvalQueryV2] | None = None,
    eval_source_path: Path | None = None,
) -> dict[str, Any]:
    """Validate queries for internal schema, uniqueness, grade, and AST consistency.

    Raises ValueError listing all errors found. Prints a summary on success.
    """
    using_default = queries is None
    if queries is None:
        queries = EVAL_QUERIES_V2
    if eval_source_path is None and using_default:
        eval_source_path = Path(__file__).resolve()

    errors, cats, diffs, answerable, unanswerable = _validate_queries_internal(
        queries, eval_source_path=eval_source_path
    )
    if errors:
        raise ValueError(
            f"EvalQueryV2 internal validation FAILED ({len(errors)} error(s)):\n  - "
            + "\n  - ".join(errors)
        )

    manual_review = [q.query_id for q in queries if q.review_status == "MANUAL_REVIEW"]
    print(f"Dataset validation PASSED -- {len(queries)} queries.")
    print(f"  Category      : {dict(cats)}")
    print(f"  Difficulty    : {dict(diffs)}")
    print(f"  Answerable    : {len(answerable)} | Unanswerable: {len(unanswerable)}")
    print(f"  Manual review : {len(manual_review)} {manual_review}")
    return {
        "total_queries": len(queries),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "categories": dict(cats),
        "difficulties": dict(diffs),
        "manual_review_ids": manual_review,
    }


def validate_dataset_against_corpus(
    queries: list[EvalQueryV2] | None = None,
    chunks_path: Path | str | None = None,
    eval_source_path: Path | str | None = None,
) -> dict[str, Any]:
    """Deterministically validate EvalQueryV2 against legal_chunks.jsonl.

    Raises FileNotFoundError if chunks_path does not exist, and ValueError with
    all offending query IDs and chunk IDs if any mandatory check fails.
    Corpus-only metadata anomalies are returned as warnings without mutating
    the corpus.
    """
    using_default = queries is None
    if queries is None:
        queries = EVAL_QUERIES_V2
    resolved_chunks_path = Path(chunks_path) if chunks_path is not None else DEFAULT_CHUNKS_PATH
    resolved_source_path = (
        Path(eval_source_path)
        if eval_source_path is not None
        else (Path(__file__).resolve() if using_default else None)
    )

    corpus = _load_corpus_chunks(resolved_chunks_path)
    errors, cats, diffs, answerable, unanswerable = _validate_queries_internal(
        queries, eval_source_path=resolved_source_path
    )
    corpus_warnings: list[str] = []
    warned_chunks: set[str] = set()
    total_judgments = 0

    for idx, q in enumerate(queries, start=1):
        label = q.query_id.strip() or f"index-{idx}"
        actual_docs: set[str] = set()
        official_g23_docs: set[str] = set()

        for cid, grade in q.relevant_chunks.items():
            total_judgments += 1
            if cid in OBSOLETE_CHUNK_IDS:
                replacement = OBSOLETE_CHUNK_IDS[cid]
                hint = f" (use {replacement!r})" if replacement else " (non-existent in source law; remove)"
                errors.append(f"[{label}] Obsolete chunk_id {cid!r}{hint}")
            if cid not in corpus:
                errors.append(f"[{label}] Missing chunk_id {cid!r} not found in {resolved_chunks_path.name}")
                continue

            row = corpus[cid]
            doc_title = row.get("document_title", "")
            if doc_title:
                actual_docs.add(doc_title)
                if grade >= 2 and doc_title in OFFICIAL_LEGAL_DOCUMENTS:
                    official_g23_docs.add(doc_title)

            # Non-blocking corpus alignment diagnostics (corpus must not be modified here)
            if cid not in warned_chunks:
                text = row.get("text") or ""
                clause = row.get("clause")
                article = row.get("article")
                if "khoan-2" in cid and clause == "Khoản 1":
                    corpus_warnings.append(
                        f"CORPUS_METADATA: {cid} has clause={clause!r} despite 'khoan-2' in chunk_id"
                    )
                    warned_chunks.add(cid)
                elif row.get("content_type") == "legal_text" and not article:
                    corpus_warnings.append(
                        f"CORPUS_METADATA: {cid} is legal_text with missing article metadata"
                    )
                    warned_chunks.add(cid)
                elif "Căn cứ Luật Giáo dục ngày 14 tháng 6 năm 2019" in text:
                    corpus_warnings.append(
                        f"CORPUS_NOISE: {cid} contains full decree preamble/legal bases"
                    )
                    warned_chunks.add(cid)

        declared_docs = set(q.relevant_documents)
        if actual_docs != declared_docs:
            missing = sorted(actual_docs - declared_docs)
            extra = sorted(declared_docs - actual_docs)
            parts = []
            if missing:
                parts.append(f"missing={missing}")
            if extra:
                parts.append(f"extra={extra}")
            errors.append(f"[{label}] relevant_documents mismatch ({', '.join(parts)})")

        expected_multi_doc = len(official_g23_docs) >= 2
        if q.requires_multi_document != expected_multi_doc:
            errors.append(
                f"[{label}] requires_multi_document={q.requires_multi_document} "
                f"but official legal docs at grade>=2 is {len(official_g23_docs)} "
                f"({sorted(official_g23_docs)})"
            )

    if errors:
        raise ValueError(
            f"EvalQueryV2 corpus validation FAILED ({len(errors)} error(s)):\n  - "
            + "\n  - ".join(errors)
        )

    manual_review = [q.query_id for q in queries if q.review_status == "MANUAL_REVIEW"]
    return {
        "total_queries": len(queries),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "total_judgments": total_judgments,
        "categories": dict(cats),
        "difficulties": dict(diffs),
        "manual_review_ids": manual_review,
        "corpus_warnings": corpus_warnings,
    }


if __name__ == "__main__":
    summary = validate_dataset_against_corpus()
    print(
        f"Dataset validation vs corpus PASSED -- "
        f"{summary['total_queries']} queries, {summary['total_judgments']} judgments."
    )
    print(f"  Category        : {summary['categories']}")
    print(f"  Difficulty      : {summary['difficulties']}")
    print(f"  Answerable      : {summary['answerable']} | Unanswerable: {summary['unanswerable']}")
    print(f"  Manual review   : {len(summary['manual_review_ids'])} {summary['manual_review_ids']}")
    print(f"  Corpus warnings : {len(summary['corpus_warnings'])}")
    for w in summary["corpus_warnings"]:
        print(f"    - {w}")
