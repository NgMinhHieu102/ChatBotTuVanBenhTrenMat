"""
Cấu hình cho hệ thống Chatbot tư vấn bệnh lý da mặt.
Kết hợp PhoBERT + RAG + Agent phân tích triệu chứng.
"""

import os
from dotenv import load_dotenv

# Load biến môi trường từ file .env
load_dotenv()

# ============================================================
# CẤU HÌNH LLM PROVIDER
# ============================================================
# Provider sinh câu trả lời: "groq" hoặc "gemini"
# Có thể đặt qua biến môi trường LLM_PROVIDER trong .env
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()

# ---- Groq ----
# Lấy free tại https://console.groq.com/keys
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
# Model Groq mặc định. Một số lựa chọn:
#   - llama-3.3-70b-versatile  : chất lượng cao, ngữ cảnh 128k
#   - llama-3.1-8b-instant     : nhanh, miễn phí dư dả
#   - mixtral-8x7b-32768       : multilingual tốt
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# ---- Google Gemini ----
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

# ============================================================
# CẤU HÌNH PHOBERT EMBEDDING
# ============================================================
# Model PhoBERT dùng để tạo embedding cho văn bản tiếng Việt
PHOBERT_MODEL_NAME = "vinai/phobert-base"

# Chiều dài tối đa của token đầu vào PhoBERT
PHOBERT_MAX_LENGTH = 256

# ============================================================
# CẤU HÌNH RAG (Retrieval-Augmented Generation)
# ============================================================
# Đường dẫn file dữ liệu bệnh lý
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "acne_data.json")

# Số lượng tài liệu trả về khi tìm kiếm (top-K)
RAG_TOP_K = 3

# Ngưỡng cosine similarity tối thiểu để coi kết quả là liên quan.
# Vì embedding đã được L2-normalize và FAISS dùng IndexFlatIP,
# score trả về chính là cosine similarity (range [-1, 1]).
# Tài liệu có score < ngưỡng này sẽ bị loại khỏi context đưa vào LLM.
RAG_SCORE_THRESHOLD = 0.5

# Bật/tắt word-segmentation tiếng Việt trước khi đưa vào PhoBERT.
# PhoBERT được pre-train trên dữ liệu đã word-segmented bằng VnCoreNLP,
# nên bước này quan trọng để đạt chất lượng embedding tốt nhất.
USE_WORD_SEGMENTATION = True

# ============================================================
# CẤU HÌNH AGENT
# ============================================================
# Số lượng tin nhắn lịch sử tối đa gửi cho LLM
MAX_HISTORY_MESSAGES = 10

# Nhiệt độ sinh text (0.0 = chính xác, 1.0 = sáng tạo)
GENERATION_TEMPERATURE = 0.7

# Số token tối đa cho câu trả lời
MAX_OUTPUT_TOKENS = 2048

# ============================================================
# CẤU HÌNH CHUYÊN KHOA
# ============================================================
SPECIALTIES = {
    "da_lieu": "Da liễu",
    "noi_tiet": "Nội tiết",
    "di_ung_mien_dich": "Dị ứng - Miễn dịch",
    "tham_my": "Thẩm mỹ",
    "noi_khoa": "Nội khoa",
    "san_phu_khoa": "Sản phụ khoa",
}
