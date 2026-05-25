"""
Giao diện Streamlit Chat cho hệ thống Chatbot tư vấn bệnh lý da mặt.
Kết hợp 2 chuyên đề:
- Chuyên đề 1: Ứng dụng mô hình RAG kết hợp PhoBERT
- Chuyên đề 2: Agent phân tích triệu chứng và gợi ý chuyên khoa

Giao diện chat hiện đại với lịch sử hội thoại và sidebar thông tin.
"""

import streamlit as st
import sys
import os

# Thêm thư mục gốc vào path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent.symptom_agent import get_agent
from agent.prompts import GREETING_RESPONSE

# ============================================================
# CẤU HÌNH TRANG STREAMLIT
# ============================================================
st.set_page_config(
    page_title="Chatbot Tư Vấn Mụn Da Mặt",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# SIDEBAR - THÔNG TIN HỆ THỐNG
# ============================================================
with st.sidebar:
    st.title("🏥 Thông tin hệ thống")
    st.markdown("---")

    st.markdown("""
    ### 📋 Giới thiệu
    Chatbot tư vấn về **MỤN trên da mặt** kết hợp 2 chuyên đề:

    **🔬 Chuyên đề 1:**
    Ứng dụng mô hình RAG kết hợp PhoBERT trong chatbot
    tư vấn các bệnh lý mụn trên da mặt.

    **🤖 Chuyên đề 2:**
    Agent phân tích triệu chứng ban đầu và gợi ý
    chuyên khoa thăm khám.

    Pipeline agent:
    `Triage → RAG → Specialty → LLM`
    """)

    st.markdown("---")

    st.markdown("""
    ### 🛠️ Công nghệ sử dụng
    - **PhoBERT** (vinai/phobert-base) + pyvi - Embedding tiếng Việt
    - **FAISS** - Vector search (cosine similarity)
    - **Groq / Gemini** - Sinh câu trả lời (cấu hình qua `.env`)
    - **RAG** - Retrieval-Augmented Generation
    - **Streamlit** - Giao diện web
    """)

    st.markdown("---")

    st.markdown("""
    ### 🩺 Phạm vi tư vấn (58 bệnh)
    **45 loại mụn** chia theo nhóm:
    - Cơ chế: trứng cá, viêm/nang, nội tiết, ẩn, nấm
    - Nguyên nhân: corticoid, mỹ phẩm, khẩu trang, nắng, chloracne, nghề nghiệp, sáp tóc, anabolic steroid, EGFR
    - Đối tượng: dậy thì, trưởng thành, thai kỳ, sơ sinh, nhũ nhi, trẻ em, tiền mãn kinh
    - Nội tiết: PCOS, cường androgen, tiền kinh nguyệt
    - Nặng/hiếm: conglobata, fulminans, pyoderma, gram-negative, hidradenitis (mụn ngược), SAPHO
    - Đặc biệt: excoriée, detergicans, nhiệt đới, keloidalis nuchae, necrotica, Morbihan, nevus comedonicus, steatocystoma
    - Hậu quả: sẹo mụn, thâm sau mụn

    **13 bệnh hay nhầm với mụn:**
    - Milia, Rosacea (cổ điển + ocular + phymatous)
    - Viêm nang lông, Demodex, Hot tub, Eosinophilic
    - Viêm da quanh miệng, Dày sừng nang lông
    - Pseudofolliculitis (cạo râu), Tăng sản tuyến bã
    - Acne Agminata
    """)

    st.markdown("---")

    st.markdown("""
    ### ⚠️ Lưu ý quan trọng
    Đây là công cụ **tư vấn sơ bộ về mụn**, không thay thế
    việc khám và chẩn đoán của bác sĩ da liễu.
    Nếu mụn nặng, lan nhanh, có sốt, ảnh hưởng mắt — đến cơ sở y tế ngay.
    """)

    st.markdown("---")

    # Nút xóa lịch sử chat
    if st.button("🗑️ Xóa lịch sử hội thoại", use_container_width=True):
        st.session_state.messages = []
        st.session_state.agent_initialized = False
        st.rerun()

# ============================================================
# KHỞI TẠO SESSION STATE
# ============================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "agent_initialized" not in st.session_state:
    st.session_state.agent_initialized = False

if "agent" not in st.session_state:
    st.session_state.agent = None

# ============================================================
# TIÊU ĐỀ CHÍNH
# ============================================================
st.title("💬 Chatbot Tư Vấn Mụn Da Mặt")
st.caption("Ứng dụng RAG + PhoBERT trong chatbot tư vấn các bệnh lý mụn trên da mặt")

# ============================================================
# KHỞI TẠO AGENT
# ============================================================


@st.cache_resource(show_spinner=False)
def initialize_agent():
    """Khởi tạo agent (cached để không load lại model mỗi lần refresh)."""
    return get_agent()


# Khởi tạo agent với loading indicator
if not st.session_state.agent_initialized:
    with st.spinner("🔄 Đang khởi tạo hệ thống (tải PhoBERT + xây dựng FAISS index)..."):
        try:
            agent = initialize_agent()
            st.session_state.agent = agent
            st.session_state.agent_initialized = True
        except ValueError as e:
            st.error(f"❌ Lỗi cấu hình: {str(e)}")
            st.info(
                "💡 Hãy tạo file `.env` trong thư mục dự án với nội dung:\n"
                "```\n"
                "LLM_PROVIDER=groq\n"
                "GROQ_API_KEY=your_groq_api_key_here\n"
                "```\n"
                "Hoặc dùng Gemini:\n"
                "```\n"
                "LLM_PROVIDER=gemini\n"
                "GOOGLE_API_KEY=your_google_api_key_here\n"
                "```"
            )
            st.stop()
        except Exception as e:
            st.error(f"❌ Lỗi khởi tạo hệ thống: {str(e)}")
            st.stop()

# ============================================================
# HIỂN THỊ TIN NHẮN CHÀO MỪNG
# ============================================================
if not st.session_state.messages:
    # Hiển thị tin nhắn chào mừng
    with st.chat_message("assistant", avatar="🤖"):
        st.markdown(GREETING_RESPONSE)

# ============================================================
# HIỂN THỊ LỊCH SỬ HỘI THOẠI
# ============================================================
for message in st.session_state.messages:
    avatar = "👤" if message["role"] == "user" else "🤖"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

# ============================================================
# XỬ LÝ INPUT TỪ NGƯỜI DÙNG
# ============================================================
if prompt := st.chat_input("Mô tả tình trạng mụn của bạn..."):
    # Hiển thị tin nhắn người dùng
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    # Lưu tin nhắn người dùng vào lịch sử
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Xử lý và hiển thị phản hồi
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("🔍 Đang phân tích triệu chứng (triage → RAG → specialty → LLM)..."):
            agent = st.session_state.agent
            result = agent.analyze(
                user_message=prompt,
                chat_history=st.session_state.messages[:-1],
            )

        # Card structured output (Chuyên đề 2: Agent + chuyên khoa)
        if not result.is_greeting:
            # Hàng thông tin chính
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Mức độ khẩn cấp", result.urgency_label)
            with col2:
                st.metric("Chuyên khoa", result.specialty)
            with col3:
                st.metric("Độ tin cậy", result.specialty_confidence.capitalize())

            # Cảnh báo an toàn nếu có flag đặc biệt
            if "emergency" in result.safety_flags:
                st.error("🚨 **Triệu chứng có dấu hiệu nguy hiểm — hãy đến cơ sở y tế ngay!**")
            if "pregnancy" in result.safety_flags:
                st.warning("⚠️ **Đang mang thai**: tránh Retinoid, Isotretinoin, Salicylic Acid liều cao. Luôn hỏi bác sĩ trước khi dùng thuốc.")
            if "infant" in result.safety_flags:
                st.warning("⚠️ **Trẻ sơ sinh / trẻ nhỏ**: KHÔNG bôi thuốc trị mụn của người lớn. Khám nhi khoa nếu lo ngại.")
            if result.out_of_scope:
                st.info("ℹ️ Vấn đề bạn mô tả có vẻ không thuộc nhóm bệnh mụn. Tôi vẫn sẽ trả lời nhưng khuyên bạn khám bác sĩ da liễu để được chẩn đoán chính xác.")

            # Bệnh nghi ngờ (top-3 từ RAG)
            if result.predicted_diseases:
                with st.expander("🔬 Bệnh nghi ngờ (từ RAG retrieval)"):
                    for d in result.predicted_diseases:
                        cat = "🟢 Mụn" if d["category"] == "acne" else "🟡 Hay nhầm với mụn"
                        st.write(
                            f"- **{d['disease']}** | {cat} | "
                            f"Mức độ: {d['severity']} | "
                            f"Score: `{d['score']}`"
                        )

            # Chuyên khoa thay thế
            if result.specialty_alternatives:
                st.caption(
                    f"💡 Có thể phối hợp thêm: {', '.join(result.specialty_alternatives)}"
                )

        # Nội dung trả lời chính
        st.markdown(result.answer)

    # Lưu phản hồi vào lịch sử (chỉ lưu text answer)
    st.session_state.messages.append({"role": "assistant", "content": result.answer})
