"""
Agent phân tích triệu chứng mụn và gợi ý chuyên khoa thăm khám.

Đề tài (Chuyên đề 2): Agent phân tích triệu chứng ban đầu
                       và gợi ý chuyên khoa thăm khám.

Pipeline agent (kết hợp với Chuyên đề 1 - RAG + PhoBERT):

  user message
       │
       ▼
  ┌─────────────────────┐
  │ 1. TRIAGE TOOL      │  rule-based, deterministic
  │  - urgency level    │  → bắt cấp cứu, thai kỳ, sơ sinh, out-of-scope
  │  - safety flags     │
  └──────────┬──────────┘
             │
             ▼
  ┌─────────────────────┐
  │ 2. RAG TOOL         │  PhoBERT + FAISS (Chuyên đề 1)
  │  - top-K diseases   │  → tri thức y khoa
  └──────────┬──────────┘
             │
             ▼
  ┌─────────────────────┐
  │ 3. SPECIALTY TOOL   │  vote từ RAG + triage flags
  │  - primary          │  → gợi ý chuyên khoa deterministic
  │  - alternatives     │
  └──────────┬──────────┘
             │
             ▼
  ┌─────────────────────┐
  │ 4. LLM (Groq/Gemini)│  sinh câu trả lời tự nhiên
  │  - dùng RAG context │  → ghép triage + specialty vào prompt
  │  - tuân triage rules│
  └──────────┬──────────┘
             │
             ▼
   AgentResponse {
     answer, urgency, specialty,
     predicted_diseases, follow_up
   }
"""

from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import MAX_HISTORY_MESSAGES
from data.rag_system import get_rag_system
from agent.llm_client import LLMClient, get_llm_client
from agent.triage import (
    TriageResult, run_triage,
    URGENCY_EMERGENCY, URGENCY_LABEL,
)
from agent.specialty_resolver import (
    SpecialtyRecommendation, resolve_specialty,
)
from agent.prompts import (
    SYSTEM_PROMPT,
    QUERY_WITH_CONTEXT_TEMPLATE,
    QUERY_WITHOUT_CONTEXT_TEMPLATE,
    GREETING_RESPONSE,
)


@dataclass
class AgentResponse:
    """Output có cấu trúc của agent."""
    answer: str                                 # Câu trả lời tiếng Việt
    urgency: str                                # mức độ khẩn cấp (URGENCY_*)
    urgency_label: str                          # nhãn hiển thị có emoji
    specialty: str                              # chuyên khoa chính
    specialty_alternatives: List[str] = field(default_factory=list)
    specialty_confidence: str = "trung bình"   # cao/trung bình/thấp
    predicted_diseases: List[Dict] = field(default_factory=list)
    safety_flags: List[str] = field(default_factory=list)
    triage_reasons: List[str] = field(default_factory=list)
    out_of_scope: bool = False                  # vấn đề không phải mụn
    is_greeting: bool = False                   # chỉ là lời chào

    def to_dict(self) -> Dict:
        return asdict(self)


class SymptomAgent:
    """
    Agent chính cho Chuyên đề 2.

    Khác với một chatbot RAG đơn thuần ở chỗ:
      - Có triage tool chạy trước LLM (an toàn + không tốn token)
      - Có specialty resolver deterministic dựa trên RAG metadata
      - Output có CẤU TRÚC (urgency, specialty, diseases) chứ không
        chỉ là free text → UI hiển thị card kết quả rõ ràng
    """

    def __init__(self, llm_client: Optional[LLMClient] = None):
        # Khởi tạo LLM (Groq hoặc Gemini)
        self.llm = llm_client if llm_client is not None else get_llm_client()
        print(f"[Agent] Sử dụng LLM provider: {self.llm.name}")

        # Khởi tạo RAG (Chuyên đề 1)
        print("[Agent] Đang khởi tạo hệ thống RAG...")
        self.rag_system = get_rag_system()
        print("[Agent] Agent đã sẵn sàng (triage + RAG + specialty + LLM)")

    # ------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------

    def _is_greeting(self, message: str) -> bool:
        greetings = [
            "xin chào", "chào", "hello", "hi", "hey",
            "chào bạn", "chào bot", "bắt đầu", "start",
            "giúp tôi", "help", "hướng dẫn",
        ]
        m = message.lower().strip()
        return any(m == g or m.startswith(g + " ") for g in greetings) or len(m) < 5

    def _format_chat_history(self, chat_history: List[Dict[str, str]]) -> str:
        if not chat_history:
            return "Chưa có lịch sử hội thoại."
        recent = chat_history[-MAX_HISTORY_MESSAGES:]
        lines = []
        for msg in recent:
            role = "Người dùng" if msg["role"] == "user" else "Trợ lý"
            lines.append(f"{role}: {msg['content']}")
        return "\n".join(lines)

    def _build_user_prompt(
        self,
        user_message: str,
        chat_history: List[Dict[str, str]],
        rag_context: str,
        triage: TriageResult,
        spec: SpecialtyRecommendation,
    ) -> str:
        """
        Ghép RAG context + kết quả triage/specialty vào user prompt.
        Triage + specialty đã được giải quyết deterministic ở các tool
        trước, nên LLM chỉ cần diễn đạt lại tự nhiên và bám theo.
        """
        history_text = self._format_chat_history(chat_history)

        triage_block = (
            f"## KẾT QUẢ TRIAGE (deterministic - LLM phải tôn trọng):\n"
            f"- Mức độ khẩn cấp: {URGENCY_LABEL[triage.urgency]}\n"
            f"- Cờ an toàn: {', '.join(triage.flags) if triage.flags else 'không có'}\n"
            f"- Lý do: {'; '.join(triage.reasons) if triage.reasons else 'không có'}\n"
            f"- Ngoài phạm vi mụn: {'CÓ' if triage.out_of_scope else 'không'}"
        )

        specialty_block = (
            f"## CHUYÊN KHOA GỢI Ý (deterministic - LLM phải tôn trọng):\n"
            f"- Chính: {spec.primary}\n"
            f"- Phụ: {', '.join(spec.alternatives) if spec.alternatives else 'không có'}\n"
            f"- Độ tin cậy: {spec.confidence}\n"
            f"- Dựa trên: {', '.join(spec.based_on_diseases) if spec.based_on_diseases else 'không có'}"
        )

        if rag_context and "Không tìm thấy" not in rag_context:
            base = QUERY_WITH_CONTEXT_TEMPLATE.format(
                rag_context=rag_context,
                chat_history=history_text,
                user_message=user_message,
            )
        else:
            base = QUERY_WITHOUT_CONTEXT_TEMPLATE.format(
                chat_history=history_text,
                user_message=user_message,
            )

        return (
            f"{base}\n\n"
            f"{triage_block}\n\n"
            f"{specialty_block}\n\n"
            f"## YÊU CẦU BẮT BUỘC:\n"
            f"- Phải tôn trọng kết quả triage và chuyên khoa ở trên\n"
            f"- Nếu triage báo 'khám ngay': nhấn mạnh đi cấp cứu/khám gấp\n"
            f"- Nếu có cờ pregnancy: cảnh báo TUYỆT ĐỐI tránh Retinoid/Isotretinoin/Salicylic Acid liều cao\n"
            f"- Nếu có cờ infant: nhắc KHÔNG bôi thuốc trị mụn người lớn cho trẻ\n"
            f"- Nếu out_of_scope = CÓ: lịch sự thông báo phạm vi tư vấn về mụn và khuyên khám da liễu\n"
            f"- KHÔNG đưa chuyên khoa khác với kết quả ở trên (đã được tính từ cơ sở dữ liệu)\n"
        )

    # ------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------

    def analyze(
        self,
        user_message: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> AgentResponse:
        """
        Pipeline đầy đủ của agent: triage → RAG → specialty → LLM.

        Returns:
            AgentResponse với đầy đủ các trường có cấu trúc.
        """
        if chat_history is None:
            chat_history = []

        # Lời chào: bypass toàn bộ pipeline
        if self._is_greeting(user_message) and len(chat_history) == 0:
            return AgentResponse(
                answer=GREETING_RESPONSE,
                urgency="khám_thường_quy",
                urgency_label=URGENCY_LABEL["khám_thường_quy"],
                specialty="Da liễu",
                specialty_confidence="thấp",
                is_greeting=True,
            )

        # 1. Triage (tool 1)
        triage = run_triage(user_message)

        # 2. RAG retrieval (tool 2 - Chuyên đề 1)
        rag_results = self.rag_system.search(
            user_message, top_k=3, apply_threshold=False
        )
        rag_context = self.rag_system.get_context_for_query(user_message)

        # 3. Specialty resolver (tool 3)
        spec = resolve_specialty(rag_results, triage_flags=triage.flags)

        # Out-of-scope: vẫn chạy LLM để có lời từ chối lịch sự,
        # nhưng đặt confidence thấp và specialty mặc định Da liễu
        if triage.out_of_scope:
            spec = SpecialtyRecommendation(
                primary="Da liễu",
                alternatives=[],
                confidence="thấp",
                based_on_diseases=[],
            )

        # 4. Gọi LLM với prompt đã ghép kết quả các tool trước
        try:
            user_prompt = self._build_user_prompt(
                user_message, chat_history, rag_context, triage, spec
            )
            answer = self.llm.generate(SYSTEM_PROMPT, user_prompt)
            if not answer or not answer.strip():
                answer = (
                    "Xin lỗi, tôi không thể xử lý yêu cầu này. "
                    "Bạn có thể mô tả lại tình trạng mụn được không?"
                )
        except Exception as e:
            answer = self._format_error(e)

        # 5. Đóng gói response có cấu trúc
        predicted = []
        for r in rag_results[:3]:
            doc = r["document"]
            predicted.append({
                "disease": doc["disease"],
                "category": doc.get("category", "acne"),
                "score": round(r["score"], 3),
                "severity": doc.get("severity", ""),
            })

        return AgentResponse(
            answer=answer,
            urgency=triage.urgency,
            urgency_label=URGENCY_LABEL[triage.urgency],
            specialty=spec.primary,
            specialty_alternatives=spec.alternatives,
            specialty_confidence=spec.confidence,
            predicted_diseases=predicted,
            safety_flags=triage.flags,
            triage_reasons=triage.reasons,
            out_of_scope=triage.out_of_scope,
        )

    # Backward-compat: trả về str như API cũ
    def process_message(
        self,
        user_message: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        return self.analyze(user_message, chat_history).answer

    def get_rag_results(self, query: str) -> List[Dict]:
        return self.rag_system.search(query)

    def _format_error(self, e: Exception) -> str:
        msg = str(e).lower()
        if "api_key" in msg or "authentication" in msg or "invalid api key" in msg:
            return f"⚠️ Lỗi xác thực API ({self.llm.name}). Vui lòng kiểm tra API key trong .env"
        if "quota" in msg or "rate" in msg or "429" in msg:
            return "⚠️ Đã vượt quá giới hạn API. Vui lòng thử lại sau ít phút."
        print(f"[Agent] Lỗi: {e}")
        return (
            "Xin lỗi, đã có lỗi xảy ra trong quá trình xử lý. "
            "Vui lòng thử lại hoặc mô tả triệu chứng theo cách khác."
        )


# Singleton
_agent_instance: Optional[SymptomAgent] = None


def get_agent() -> SymptomAgent:
    global _agent_instance
    if _agent_instance is None:
        _agent_instance = SymptomAgent()
    return _agent_instance
