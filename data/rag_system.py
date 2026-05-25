"""
Hệ thống RAG (Retrieval-Augmented Generation) sử dụng FAISS.
Kết hợp PhoBERT embedding với FAISS vector store để tìm kiếm
tài liệu liên quan dựa trên ngữ nghĩa.

Chuyên đề 1: Ứng dụng mô hình RAG kết hợp PhoBERT
trong chatbot tư vấn các bệnh lý mụn trên da mặt.
"""

import json
import faiss
import numpy as np
from typing import List, Dict, Tuple, Optional

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_PATH, RAG_TOP_K, RAG_SCORE_THRESHOLD
from data.embedding import get_embedding_model


class RAGSystem:
    """
    Hệ thống Retrieval-Augmented Generation.

    Quy trình hoạt động:
    1. Đọc dữ liệu bệnh lý từ file JSON
    2. Tạo embedding cho mỗi tài liệu bằng PhoBERT
    3. Xây dựng FAISS index để tìm kiếm nhanh
    4. Khi có truy vấn: tạo embedding → tìm top-K tài liệu gần nhất
    """

    def __init__(
        self,
        data_path: str = DATA_PATH,
        top_k: int = RAG_TOP_K,
        score_threshold: float = RAG_SCORE_THRESHOLD,
    ):
        """
        Khởi tạo hệ thống RAG.

        Args:
            data_path: Đường dẫn đến file dữ liệu JSON
            top_k: Số lượng tài liệu trả về mặc định
            score_threshold: Ngưỡng cosine similarity tối thiểu để giữ kết quả
        """
        self.data_path = data_path
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.documents: List[Dict] = []
        self.document_texts: List[str] = []
        self.index: Optional[faiss.Index] = None
        self.embedding_model = None

        # Tự động khởi tạo
        self._load_data()
        self._build_index()

    def _load_data(self):
        """Đọc dữ liệu bệnh lý từ file JSON."""
        print(f"[RAG] Đang đọc dữ liệu từ: {self.data_path}")

        with open(self.data_path, "r", encoding="utf-8") as f:
            self.documents = json.load(f)

        # Tạo văn bản đại diện cho mỗi tài liệu để embedding
        self.document_texts = []
        for doc in self.documents:
            # Kết hợp tất cả thông tin thành một đoạn văn bản
            symptoms_text = ", ".join(doc["symptoms"]) if isinstance(doc["symptoms"], list) else doc["symptoms"]
            category_label = {
                "acne": "Loại mụn",
                "acne_mimic": "Bệnh hay nhầm với mụn",
            }.get(doc.get("category", "acne"), "Bệnh lý da")

            text = (
                f"{category_label}: {doc['disease']}. "
                f"Triệu chứng: {symptoms_text}. "
                f"Nguyên nhân: {doc.get('causes', 'Không rõ')}. "
                f"Mức độ: {doc.get('severity', 'Không xác định')}. "
                f"Tư vấn: {doc['advice']}. "
                f"Chuyên khoa: {doc.get('recommended_specialty', 'Da liễu')}."
            )
            self.document_texts.append(text)

        print(f"[RAG] Đã tải {len(self.documents)} tài liệu bệnh lý")

    def _build_index(self):
        """
        Xây dựng FAISS index từ document embeddings.
        Sử dụng IndexFlatIP (Inner Product) vì embedding đã được normalize,
        nên Inner Product tương đương Cosine Similarity.
        """
        print("[RAG] Đang tạo embedding cho tài liệu...")

        # Lấy model embedding
        self.embedding_model = get_embedding_model()

        # Tạo embedding cho tất cả tài liệu
        embeddings = self.embedding_model.encode(self.document_texts)

        # Xây dựng FAISS index
        dimension = embeddings.shape[1]  # 768 cho phobert-base
        self.index = faiss.IndexFlatIP(dimension)  # Inner Product (cosine similarity khi đã normalize)
        self.index.add(embeddings)

        print(f"[RAG] FAISS index đã sẵn sàng - {self.index.ntotal} vectors, dimension={dimension}")

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        apply_threshold: bool = True,
    ) -> List[Dict]:
        """
        Tìm kiếm tài liệu liên quan đến truy vấn.

        Args:
            query: Câu hỏi/triệu chứng của người dùng
            top_k: Số lượng kết quả trả về (mặc định dùng self.top_k)
            apply_threshold: Có lọc kết quả theo score_threshold không
                (đặt False khi đánh giá retrieval để giữ đủ top-K cho metrics)

        Returns:
            Danh sách các tài liệu liên quan, mỗi tài liệu gồm:
            - document: Dữ liệu gốc từ JSON
            - text: Văn bản đã format
            - score: Điểm tương đồng (cosine similarity, càng cao càng giống)
        """
        if top_k is None:
            top_k = self.top_k

        # Tạo embedding cho truy vấn
        query_embedding = self.embedding_model.encode(query)

        # Tìm kiếm trong FAISS index
        scores, indices = self.index.search(query_embedding, top_k)

        # Tổng hợp kết quả
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.documents):
                continue
            score_f = float(score)
            if apply_threshold and score_f < self.score_threshold:
                continue
            results.append({
                "document": self.documents[idx],
                "text": self.document_texts[idx],
                "score": score_f,
                "doc_index": int(idx),
            })

        return results

    def get_context_for_query(self, query: str, top_k: Optional[int] = None) -> str:
        """
        Lấy context từ RAG để đưa vào prompt cho LLM.
        Format kết quả thành chuỗi văn bản dễ đọc.

        Args:
            query: Câu hỏi của người dùng
            top_k: Số lượng tài liệu lấy

        Returns:
            Chuỗi context đã format, sẵn sàng đưa vào prompt
        """
        results = self.search(query, top_k)

        if not results:
            return (
                "Không tìm thấy thông tin liên quan trong cơ sở dữ liệu "
                "(không có tài liệu nào vượt ngưỡng tương đồng)."
            )

        context_parts = []
        for i, result in enumerate(results, 1):
            doc = result["document"]
            score = result["score"]
            symptoms_text = ", ".join(doc["symptoms"]) if isinstance(doc["symptoms"], list) else doc["symptoms"]
            category_label = {
                "acne": "Loại mụn",
                "acne_mimic": "Bệnh hay nhầm với mụn",
            }.get(doc.get("category", "acne"), "Bệnh lý da")

            context_part = (
                f"--- Tài liệu {i} (Độ liên quan: {score:.3f}) ---\n"
                f"{category_label}: {doc['disease']}\n"
                f"Triệu chứng: {symptoms_text}\n"
                f"Nguyên nhân: {doc.get('causes', 'Chưa rõ')}\n"
                f"Mức độ nghiêm trọng: {doc.get('severity', 'Chưa xác định')}\n"
                f"Lời khuyên: {doc['advice']}\n"
                f"Chuyên khoa khuyến nghị: {doc.get('recommended_specialty', 'Da liễu')}\n"
            )
            context_parts.append(context_part)

        return "\n".join(context_parts)

    def get_all_specialties(self) -> List[str]:
        """Lấy danh sách tất cả chuyên khoa có trong dữ liệu."""
        specialties = set()
        for doc in self.documents:
            if "recommended_specialty" in doc:
                specialties.add(doc["recommended_specialty"])
        return sorted(list(specialties))


# Singleton instance
_rag_instance = None


def get_rag_system() -> RAGSystem:
    """
    Lấy instance RAG system (singleton pattern).
    Chỉ khởi tạo một lần duy nhất.
    """
    global _rag_instance
    if _rag_instance is None:
        _rag_instance = RAGSystem()
    return _rag_instance
