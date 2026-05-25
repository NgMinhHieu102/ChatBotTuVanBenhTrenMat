"""
Module triage: phân loại mức độ khẩn cấp của triệu chứng.

Đây là 'tool' đầu tiên agent gọi - chạy bằng rule deterministic
trên text người dùng để bắt các trường hợp nguy hiểm hoặc đặc biệt
TRƯỚC KHI gọi LLM. Ưu điểm:
  - Nhanh, không tốn token
  - Đáng tin cậy hơn LLM cho safety-critical decisions
  - Output structured để hiển thị card trong UI

Chuyên đề 2: Agent phân tích triệu chứng ban đầu
              và gợi ý chuyên khoa thăm khám.
"""

from dataclasses import dataclass, field
from typing import List
import re


# ============================================================
# CÁC MỨC ĐỘ KHẨN CẤP
# ============================================================
URGENCY_EMERGENCY = "khám_ngay"          # Cấp cứu / khám ngay trong ngày
URGENCY_SOON = "khám_sớm"                # Khám trong 1-2 tuần
URGENCY_ROUTINE = "khám_thường_quy"      # Khám khi tiện
URGENCY_SELF_CARE = "tự_chăm_sóc"        # Có thể tự chăm sóc tại nhà

URGENCY_LABEL = {
    URGENCY_EMERGENCY: "🚨 Khám ngay",
    URGENCY_SOON: "⚠️ Khám sớm (1-2 tuần)",
    URGENCY_ROUTINE: "🏥 Khám thường quy",
    URGENCY_SELF_CARE: "🏠 Có thể tự chăm sóc",
}


@dataclass
class TriageResult:
    """Kết quả phân loại triage."""
    urgency: str = URGENCY_ROUTINE
    flags: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    out_of_scope: bool = False  # vấn đề không phải mụn

    def add_reason(self, urgency: str, reason: str, flag: str = None):
        """Cập nhật mức urgency lên cao hơn nếu cần."""
        priority = {
            URGENCY_SELF_CARE: 0,
            URGENCY_ROUTINE: 1,
            URGENCY_SOON: 2,
            URGENCY_EMERGENCY: 3,
        }
        if priority[urgency] > priority[self.urgency]:
            self.urgency = urgency
        self.reasons.append(reason)
        if flag and flag not in self.flags:
            self.flags.append(flag)


# ============================================================
# CÁC PATTERN PHÁT HIỆN
# ============================================================

# Cấp cứu: zona thần kinh vùng mắt, dấu hiệu nhiễm trùng nặng
EMERGENCY_PATTERNS = [
    (r"mụn\s*nước.*(dải|chùm|theo dây thần kinh)", "Nghi zona thần kinh"),
    (r"(zona|herpes\s*zoster)", "Đề cập đến zona/herpes zoster"),
    (r"(đau rát|đau dữ dội).*(lan|tới|đến).*mắt", "Tổn thương lan đến mắt"),
    (r"(sưng|phù).*mắt", "Sưng phù vùng mắt"),
    (r"(mờ mắt|nhìn mờ|đỏ mắt).*kèm", "Triệu chứng ảnh hưởng thị giác"),
    (r"sốt\s*cao", "Sốt cao kèm tổn thương da"),
    (r"sưng\s*lan\s*rộng", "Sưng lan rộng nhanh"),
    (r"mủ\s*(vàng đặc|hôi|nhiều)", "Dấu hiệu nhiễm trùng nặng"),
]

# Khám sớm: trường hợp nặng cần can thiệp sớm
SOON_PATTERNS = [
    (r"mụn\s*(nang|bọc).*(nhiều|liên kết|cụm|to)", "Mụn nang/cụm nhiều"),
    (r"acne\s*conglobata", "Mụn cụm (acne conglobata)"),
    (r"(kháng|nhờn).*(kháng sinh|thuốc).*(không\s*đỡ|không\s*khỏi)", "Mụn không đáp ứng điều trị"),
    (r"đã uống.*kháng sinh.*(\d+\s*(tháng|tuần))?.*không", "Dùng kháng sinh kéo dài không đỡ"),
    (r"(kem trộn|corticoid).*(mụn|bùng phát|đỏ)", "Mụn do corticoid/kem trộn"),
    (r"sẹo\s*(rỗ|lồi|nặng).*nhiều", "Sẹo nặng cần can thiệp"),
    (r"PCOS|buồng\s*trứng\s*đa\s*nang", "Nghi PCOS"),
]

# Tự chăm sóc: trường hợp nhẹ
SELF_CARE_PATTERNS = [
    (r"mụn\s*(đầu đen|đầu trắng|cám).*(ít|vài|nhỏ)", "Mụn nhẹ"),
    (r"mụn\s*ẩn.*(ít|nhẹ)", "Mụn ẩn nhẹ"),
]

# Cờ đặc biệt: cảnh báo riêng cho an toàn
SPECIAL_FLAGS = [
    (r"(mang\s*thai|có\s*thai|thai\s*kỳ|đang\s*bầu|babies?|bầu\s*\d+)", "pregnancy",
     "Đang mang thai - cần tránh Retinoid/Isotretinoin/Salicylic Acid liều cao"),
    (r"(cho\s*con\s*bú|đang\s*nuôi\s*con\s*bú)", "breastfeeding",
     "Đang cho con bú - cẩn trọng thuốc bôi/uống"),
    (r"(trẻ\s*sơ\s*sinh|sơ\s*sinh|newborn|bé.*\d+\s*(tuần|tháng)\s*tuổi|\d+\s*(tuần|tháng)\s*tuổi)", "infant",
     "Trẻ sơ sinh / trẻ nhỏ - KHÔNG dùng thuốc trị mụn người lớn"),
    (r"(\d+)\s*tuổi.*(?:bé|cháu|con)", "minor", "Trẻ em"),
]

# Phát hiện vấn đề ngoài phạm vi mụn
OUT_OF_SCOPE_PATTERNS = [
    (r"^(?=.*(nám|melasma|tàn nhang|mảng\s*nâu\s*đối xứng))(?!.*mụn)", "Nám da - không phải mụn"),
    (r"^(?=.*(eczema|chàm|viêm da cơ địa))(?!.*mụn)", "Eczema - không phải mụn"),
    (r"^(?=.*(lupus|ban\s*đỏ\s*hệ thống|hình\s*cánh\s*bướm))(?!.*mụn)", "Lupus - không phải mụn"),
    (r"^(?=.*(mề\s*đay|urticaria|dị\s*ứng\s*thời tiết|sưng\s*phù\s*toàn))(?!.*mụn)", "Mề đay - không phải mụn"),
]


def run_triage(user_message: str) -> TriageResult:
    """
    Chạy rule triage trên tin nhắn người dùng.

    Args:
        user_message: text mô tả của người dùng

    Returns:
        TriageResult với urgency, flags, reasons và out_of_scope
    """
    msg = user_message.lower().strip()
    result = TriageResult()

    # 1. Cấp cứu
    for pattern, reason in EMERGENCY_PATTERNS:
        if re.search(pattern, msg):
            result.add_reason(URGENCY_EMERGENCY, reason, flag="emergency")

    # 2. Khám sớm
    for pattern, reason in SOON_PATTERNS:
        if re.search(pattern, msg):
            result.add_reason(URGENCY_SOON, reason)

    # 3. Tự chăm sóc (chỉ áp nếu chưa có flag nặng hơn)
    if result.urgency == URGENCY_ROUTINE:
        for pattern, reason in SELF_CARE_PATTERNS:
            if re.search(pattern, msg):
                result.urgency = URGENCY_SELF_CARE
                result.reasons.append(reason)

    # 4. Cờ đặc biệt - không thay đổi urgency, nhưng cần cảnh báo
    for pattern, flag, reason in SPECIAL_FLAGS:
        if re.search(pattern, msg):
            if flag not in result.flags:
                result.flags.append(flag)
                result.reasons.append(reason)

    # 5. Out-of-scope
    for pattern, reason in OUT_OF_SCOPE_PATTERNS:
        if re.search(pattern, msg):
            result.out_of_scope = True
            result.reasons.append(reason)
            break

    # Pregnancy/infant nâng urgency lên ít nhất "khám sớm"
    if "pregnancy" in result.flags or "infant" in result.flags:
        if result.urgency == URGENCY_SELF_CARE:
            result.urgency = URGENCY_ROUTINE

    return result


# ============================================================
# QUICK SELF-TEST
# ============================================================
if __name__ == "__main__":
    cases = [
        "Em bị mụn đầu đen ít ở mũi",
        "Một bên mặt nổi mụn nước thành dải, đau rát, lan tới mắt",
        "Em đang mang thai 3 tháng, bị mụn viêm có dùng được Retinoid không",
        "Bé nhà em mới 3 tuần tuổi nổi mụn mủ",
        "Em đã uống kháng sinh trị mụn 6 tháng không đỡ",
        "Hai bên má em có mảng nâu đối xứng đậm hơn khi ra nắng",
    ]
    for c in cases:
        r = run_triage(c)
        print(f"\nQuery: {c}")
        print(f"  Urgency: {URGENCY_LABEL[r.urgency]}")
        print(f"  Flags: {r.flags}")
        print(f"  Reasons: {r.reasons}")
        print(f"  Out-of-scope: {r.out_of_scope}")
