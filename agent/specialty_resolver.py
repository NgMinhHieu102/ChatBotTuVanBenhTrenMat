"""
Module gợi ý chuyên khoa thăm khám.

Lấy chuyên khoa trực tiếp từ trường `recommended_specialty` của top-K
tài liệu RAG. Đây là cách deterministic, không phụ thuộc LLM bịa ra
chuyên khoa không có trong cơ sở dữ liệu.

Chuyên đề 2: Agent phân tích triệu chứng ban đầu
              và gợi ý chuyên khoa thăm khám.
"""

from collections import Counter
from dataclasses import dataclass
from typing import List, Dict, Optional


@dataclass
class SpecialtyRecommendation:
    """Khuyến nghị chuyên khoa cho user."""
    primary: str                  # Chuyên khoa chính
    alternatives: List[str]       # Các chuyên khoa khác cũng phù hợp
    confidence: str               # "cao" / "trung bình" / "thấp"
    based_on_diseases: List[str]  # Bệnh nào dẫn đến gợi ý này


# Bản đồ "kết hợp" chuyên khoa - khi text chứa "kết hợp" thì tách ra
# để vừa hiện chuyên khoa chính vừa gợi ý phối hợp
COMPOUND_SEPARATOR = "kết hợp"


def _split_compound(specialty: str) -> List[str]:
    """
    Tách 'Da liễu kết hợp Nội tiết' thành ['Da liễu', 'Nội tiết'].
    """
    if COMPOUND_SEPARATOR not in specialty.lower():
        return [specialty.strip()]
    parts = specialty.split()
    out, cur = [], []
    for w in parts:
        if w.lower() in (COMPOUND_SEPARATOR, "và"):
            if cur:
                out.append(" ".join(cur))
                cur = []
        else:
            cur.append(w)
    if cur:
        out.append(" ".join(cur))
    return [p.strip() for p in out if p.strip()]


def resolve_specialty(
    rag_results: List[Dict],
    triage_flags: Optional[List[str]] = None,
) -> SpecialtyRecommendation:
    """
    Chọn chuyên khoa từ top-K kết quả RAG.

    Cách tính:
      1. Tách compound specialty thành các chuyên khoa thành phần
      2. Đếm số lần xuất hiện (vote) có trọng số = score RAG
      3. Chuyên khoa được vote cao nhất là primary
      4. Confidence dựa trên độ chênh score giữa #1 và #2

    Args:
        rag_results: list dict từ RAGSystem.search() với keys
                     'document', 'score', 'doc_index'
        triage_flags: flags từ triage để điều chỉnh (vd: 'pregnancy'
                      → ưu tiên Sản phụ khoa)

    Returns:
        SpecialtyRecommendation
    """
    if not rag_results:
        return SpecialtyRecommendation(
            primary="Da liễu",
            alternatives=[],
            confidence="thấp",
            based_on_diseases=[],
        )

    # Cộng score theo từng chuyên khoa thành phần
    weighted: Counter = Counter()
    diseases_per_spec: Dict[str, List[str]] = {}
    raw_specialties: Counter = Counter()

    for r in rag_results:
        doc = r["document"]
        score = max(r["score"], 0.01)  # tránh score âm hủy vote
        spec_text = doc.get("recommended_specialty", "Da liễu")
        raw_specialties[spec_text] += 1
        for sub in _split_compound(spec_text):
            weighted[sub] += score
            diseases_per_spec.setdefault(sub, []).append(doc["disease"])

    # Boost theo triage flags (an toàn)
    flags = set(triage_flags or [])
    if "pregnancy" in flags:
        weighted["Sản phụ khoa"] = weighted.get("Sản phụ khoa", 0) + 1.0
    if "infant" in flags:
        weighted["Nhi khoa"] = weighted.get("Nhi khoa", 0) + 1.0

    # Sắp xếp giảm dần theo điểm
    ranked = weighted.most_common()
    primary = ranked[0][0]
    primary_score = ranked[0][1]

    alternatives = []
    for spec, sc in ranked[1:]:
        # Chỉ giữ chuyên khoa có score >= 60% so với primary
        if sc >= primary_score * 0.6:
            alternatives.append(spec)

    # Confidence: dựa trên score của top-1 RAG + sự đồng thuận
    top1_score = rag_results[0]["score"]
    if top1_score >= 0.65:
        confidence = "cao"
    elif top1_score >= 0.5:
        confidence = "trung bình"
    else:
        confidence = "thấp"

    # Nếu top-1 đã là compound chứa primary, dùng full text gốc cho đẹp
    # (vd: "Da liễu kết hợp Nội tiết" thay vì "Da liễu")
    if rag_results:
        top_spec_full = rag_results[0]["document"].get("recommended_specialty", primary)
        if primary.lower() in top_spec_full.lower() and len(top_spec_full) > len(primary):
            primary = top_spec_full
            # Loại bỏ các phần đã có trong primary khỏi alternatives
            alternatives = [a for a in alternatives if a.lower() not in primary.lower()]

    based_on = list(dict.fromkeys(diseases_per_spec.get(ranked[0][0], [])))[:3]

    return SpecialtyRecommendation(
        primary=primary,
        alternatives=alternatives,
        confidence=confidence,
        based_on_diseases=based_on,
    )
