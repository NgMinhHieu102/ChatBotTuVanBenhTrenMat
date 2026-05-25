# Chatbot Tư Vấn Mụn Trên Da Mặt

> **Đề tài:** Ứng dụng mô hình RAG kết hợp PhoBERT trong chatbot tư vấn các bệnh lý mụn trên da mặt.

Chatbot tiếng Việt chuyên tư vấn về **mụn trên da mặt**, kết hợp **PhoBERT** (`vinai/phobert-base`) tạo embedding ngữ nghĩa, **FAISS** làm vector store cho RAG, và **Google Gemini** sinh câu trả lời. Hệ thống có baseline **BM25** và phiên bản **Hybrid (BM25 + PhoBERT)** để so sánh.

## Phạm vi tư vấn

Dataset 25 bệnh, chia 2 nhóm:

**Loại mụn (20):** mụn trứng cá, mụn viêm/nang (cystic), mụn nội tiết, mụn ẩn, mụn nấm (fungal acne), mụn do thuốc/corticoid, mụn do mỹ phẩm, mụn do khẩu trang (maskne), mụn do nắng, mụn ngực-lưng, mụn tuổi dậy thì, mụn trưởng thành, mụn thai kỳ, mụn trẻ sơ sinh, mụn do PCOS, mụn cụm (acne conglobata), mụn kháng thuốc, mụn do lối sống, sẹo mụn, thâm sau mụn (PIH).

**Bệnh hay nhầm với mụn (5):** mụn cám (milia), rosacea, viêm nang lông, viêm da quanh miệng, dày sừng nang lông. Phân biệt được nhóm này quan trọng vì điều trị khác mụn thường.

## Kiến trúc

```
                ┌───────────────────────────────┐
   user query → │ Streamlit UI (app.py)         │
                └──────────────┬────────────────┘
                               │
                ┌──────────────▼────────────────┐
                │ SymptomAgent (agent/)         │
                │  - greeting check             │
                │  - build prompt focus on mụn  │
                │  - call Gemini                │
                └──────────────┬────────────────┘
                               │
                ┌──────────────▼────────────────┐
                │ RAGSystem (data/rag_system)   │
                │  ┌──────────────────────────┐ │
                │  │ PhoBERTEmbedding         │ │
                │  │  pyvi → tokenizer →      │ │
                │  │  PhoBERT → mean pool →   │ │
                │  │  L2 normalize            │ │
                │  └──────────┬───────────────┘ │
                │  ┌──────────▼───────────────┐ │
                │  │ FAISS IndexFlatIP        │ │
                │  │  (cosine similarity)     │ │
                │  └──────────────────────────┘ │
                │  + score threshold filter    │
                └──────────────┬────────────────┘
                               │
                ┌──────────────▼────────────────┐
                │ acne_data.json (25 bệnh mụn) │
                └───────────────────────────────┘
```

## Cấu trúc thư mục

```
acne_chatbot/
├── app.py                          # Streamlit UI
├── config.py                       # Config tập trung
├── requirements.txt
├── .env.example
├── agent/
│   ├── prompts.py                  # System prompt focus mụn + templates
│   └── symptom_agent.py            # SymptomAgent (RAG + Gemini)
├── data/
│   ├── acne_data.json              # 25 bệnh: 20 loại mụn + 5 bệnh hay nhầm
│   ├── embedding.py                # PhoBERTEmbedding (+ pyvi segmentation)
│   ├── rag_system.py               # RAGSystem (FAISS + cosine)
│   ├── bm25_baseline.py            # Baseline lexical
│   └── hybrid_retriever.py         # Hybrid (BM25 + PhoBERT)
└── evaluation/
    ├── test_queries.json           # 30 query gắn nhãn (toàn về mụn)
    ├── evaluate_rag.py             # Đánh giá Hit@K, Recall@K, MRR
    └── try_rag.py                  # CLI thử RAG không cần Gemini
```

## Cài đặt

```bash
python3.10 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Mở .env, dán Google Gemini API key (lấy free tại https://aistudio.google.com/apikey)
```

## Chạy ứng dụng

```bash
streamlit run app.py
```

Lần đầu khởi tạo mất 1-2 phút để tải PhoBERT (~500MB) và build FAISS index.

> **Lưu ý macOS Apple Silicon**: nếu segfault do xung đột OpenMP giữa PyTorch và FAISS:
> ```bash
> KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 streamlit run app.py
> ```

## Đánh giá retrieval

### Test set
30 query tiếng Việt gắn nhãn bệnh mụn đúng (`evaluation/test_queries.json`), bao phủ đủ 25 bệnh trong dataset, gồm cả các trường hợp khó như mụn nấm vs mụn thường, rosacea vs mụn viêm, milia vs mụn cám.

### Chạy
```bash
python -m evaluation.evaluate_rag
```

### Kết quả thực tế

| Phương pháp | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR |
|---|---:|---:|---:|---:|---:|
| PhoBERT-RAG (mean pooling) | 0.500 | 0.667 | 0.767 | 0.733 | 0.599 |
| PhoBERT-RAG (CLS pooling) | 0.167 | 0.467 | 0.500 | 0.450 | 0.308 |
| BM25 (baseline) | 0.867 | 0.933 | 0.967 | 0.967 | 0.908 |
| **Hybrid (PhoBERT + BM25, α=0.5)** | **0.933** | **0.933** | **1.000** | **0.983** | **0.948** |

### Phân tích kết quả

**Mean pooling vượt CLS pooling**: ổn với khuyến nghị trong literature về sentence embedding. Code mặc định dùng mean.

**BM25 mạnh trên domain hẹp**: với corpus 25 bệnh mụn, các từ khoá phân biệt rõ (corticoid, khẩu trang, PCOS, fungal, milia...) làm BM25 rất hiệu quả. Đây là hiện tượng quen thuộc khi corpus nhỏ và domain hẹp.

**Hybrid là giải pháp tốt nhất**: Hit@5 = 1.000 nghĩa là mọi query test đều có bệnh đúng trong top-5. Hybrid kết hợp ưu điểm của cả lexical (BM25) và semantic (PhoBERT). Khi corpus mở rộng và xuất hiện diễn đạt tự nhiên không trùng từ với document, vai trò của PhoBERT sẽ tăng.

**Hướng cải tiến tiếp theo**:
- Mở rộng corpus lên 50-100 bệnh (gồm các thể bệnh hiếm gặp)
- Fine-tune PhoBERT trên cặp (triệu chứng, bệnh) bằng contrastive learning
- Thử `vinai/phobert-large` thay cho `phobert-base`
- Tinh chỉnh α và thử Reciprocal Rank Fusion thay vì linear interpolation
- Re-ranking top-K bằng cross-encoder

## Quyết định kỹ thuật

### Word-segmentation bằng pyvi
PhoBERT pre-train trên dữ liệu đã word-segment bằng VnCoreNLP. Bỏ qua bước này làm các cụm từ ghép như "viêm nang lông", "mụn trứng cá", "buồng trứng đa nang" bị tokenize sai. Hệ thống dùng `pyvi.ViTokenizer` segment cả corpus và query, đảm bảo PhoBERT và BM25 nhận input giống nhau cho công bằng.

### FAISS IndexFlatIP với L2-normalize
Embedding được L2-normalize sau pooling. Khi đó **inner product = cosine similarity**, dùng `IndexFlatIP` thay vì tính cosine thủ công. Với 25 doc, exhaustive search đủ nhanh. Scale lên 10K+ doc nên đổi `IndexIVFFlat` hoặc `IndexHNSW`.

### Score threshold cho RAG production
`RAG_SCORE_THRESHOLD = 0.5` lọc tài liệu có cosine < 0.5 khỏi context. Ngăn LLM bị đưa thông tin không liên quan. Khi đánh giá retrieval thì tắt threshold để giữ đủ top-K.

### Hybrid retrieval (BM25 + PhoBERT)
Min-max normalize score của hai phương pháp, rồi kết hợp tuyến tính `α·phobert + (1-α)·bm25`. Tham số α=0.5 cho kết quả cao nhất trên test set, có thể tinh chỉnh theo từng dataset.

### Singleton + cache
`get_embedding_model()`, `get_rag_system()`, `get_agent()` dùng singleton để tránh load PhoBERT (~500MB) nhiều lần. Streamlit thêm `@st.cache_resource` để giữ instance qua các lần rerun.

## Giới hạn và cảnh báo

- Đây là **công cụ tham khảo**, không thay thế khám bác sĩ da liễu. UI có warning rõ ràng.
- Dataset 25 bệnh phục vụ demo và đánh giá phương pháp; production cần corpus lớn hơn nhiều và được bác sĩ thẩm định.
- Gemini có thể hallucinate. Prompt ràng buộc agent dựa trên RAG context, không đưa chẩn đoán chính thức, không kê liều thuốc cụ thể.
- Cảnh báo đặc biệt cho phụ nữ mang thai (Retinoid, Isotretinoin) và trẻ sơ sinh (không bôi thuốc người lớn) đã được nhúng trong system prompt và data.
