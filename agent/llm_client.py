"""
Lớp adapter thống nhất cho các LLM provider (Groq / Gemini).
Cho phép Agent chuyển đổi backend mà không cần sửa logic chính.
"""

from abc import ABC, abstractmethod
from typing import Optional

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    LLM_PROVIDER,
    GROQ_API_KEY,
    GROQ_MODEL,
    GOOGLE_API_KEY,
    GEMINI_MODEL,
    GENERATION_TEMPERATURE,
    MAX_OUTPUT_TOKENS,
)


class LLMClient(ABC):
    """Interface chung cho tất cả LLM provider."""

    name: str = "base"

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Gửi system + user prompt, nhận lại câu trả lời text."""
        ...


class GroqClient(LLMClient):
    """Backend Groq Cloud với API tương thích OpenAI chat completions."""

    name = "groq"

    def __init__(self, api_key: str = GROQ_API_KEY, model: str = GROQ_MODEL):
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY chưa được cấu hình! "
                "Lấy key miễn phí tại https://console.groq.com/keys "
                "rồi thêm vào file .env: GROQ_API_KEY=your_key_here"
            )
        from groq import Groq
        self.client = Groq(api_key=api_key)
        self.model = model

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=GENERATION_TEMPERATURE,
            max_tokens=MAX_OUTPUT_TOKENS,
        )
        return completion.choices[0].message.content or ""


class GeminiClient(LLMClient):
    """Backend Google Gemini."""

    name = "gemini"

    def __init__(self, api_key: str = GOOGLE_API_KEY, model: str = GEMINI_MODEL):
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY chưa được cấu hình! "
                "Lấy key tại https://aistudio.google.com/apikey "
                "rồi thêm vào file .env: GOOGLE_API_KEY=your_key_here"
            )
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        self._genai = genai
        self.model_name = model
        self._cached_system: Optional[str] = None
        self._model = None

    def _ensure_model(self, system_prompt: str):
        # Cache model với system_instruction để không tạo lại mỗi lần generate.
        if self._model is None or self._cached_system != system_prompt:
            self._model = self._genai.GenerativeModel(
                model_name=self.model_name,
                system_instruction=system_prompt,
                generation_config=self._genai.GenerationConfig(
                    temperature=GENERATION_TEMPERATURE,
                    max_output_tokens=MAX_OUTPUT_TOKENS,
                ),
            )
            self._cached_system = system_prompt
        return self._model

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        model = self._ensure_model(system_prompt)
        response = model.generate_content(user_prompt)
        return response.text if response and response.text else ""


def get_llm_client(provider: Optional[str] = None) -> LLMClient:
    """
    Factory chọn LLM provider.

    Args:
        provider: "groq" hoặc "gemini". Nếu None, đọc từ config (LLM_PROVIDER env).
    """
    p = (provider or LLM_PROVIDER).lower()
    if p == "groq":
        return GroqClient()
    if p == "gemini":
        return GeminiClient()
    raise ValueError(
        f"LLM_PROVIDER không hợp lệ: {p}. Chỉ hỗ trợ 'groq' hoặc 'gemini'."
    )
