"""
Hybrid retriever kết hợp BM25 (lexical) và PhoBERT-RAG (semantic).

Cách kết hợp: chuẩn hoá min-max score của cả hai phương pháp,
rồi tính trọng số tuyến tính:
    final_score = alpha * phobert_score + (1 - alpha) * bm25_score

Đây là kỹ thuật phổ biến trong retrieval khi muốn tận dụng cả
tín hiệu từ vựng (BM25) lẫn ngữ nghĩa (PhoBERT).
"""

from typing import List, Dict, Optional
import numpy as np

from data.rag_system import RAGSystem
from data.bm25_baseline import BM25Retriever


class HybridRetriever:
    def __init__(
        self,
        rag: Optional[RAGSystem] = None,
        bm25: Optional[BM25Retriever] = None,
        alpha: float = 0.5,
        top_k: int = 3,
    ):
        """
        Args:
            rag: PhoBERT-RAG system (semantic)
            bm25: BM25 retriever (lexical)
            alpha: trọng số cho PhoBERT, 1-alpha cho BM25 (0 <= alpha <= 1)
            top_k: số kết quả trả về sau khi merge
        """
        self.rag = rag if rag is not None else RAGSystem()
        self.bm25 = bm25 if bm25 is not None else BM25Retriever()
        self.alpha = alpha
        self.top_k = top_k
        self.n_docs = len(self.rag.documents)

    @staticmethod
    def _minmax(scores: np.ndarray) -> np.ndarray:
        s_min = float(scores.min())
        s_max = float(scores.max())
        if s_max - s_min < 1e-9:
            return np.zeros_like(scores)
        return (scores - s_min) / (s_max - s_min)

    def search(self, query: str, top_k: Optional[int] = None) -> List[Dict]:
        if top_k is None:
            top_k = self.top_k

        # Lấy điểm cho TOÀN BỘ corpus từ cả hai retriever
        # PhoBERT: encode query, dot product với tất cả vector trong index
        q_vec = self.rag.embedding_model.encode(query)
        all_phobert, _ = self.rag.index.search(q_vec, self.n_docs)
        phobert_scores = all_phobert[0]  # shape (n_docs,) theo thứ tự index của FAISS

        # FAISS trả ra theo thứ tự score giảm dần với indices riêng,
        # nên cần map lại về thứ tự doc_index gốc
        _, indices = self.rag.index.search(q_vec, self.n_docs)
        phobert_by_doc = np.zeros(self.n_docs, dtype=np.float32)
        for s, idx in zip(phobert_scores, indices[0]):
            phobert_by_doc[idx] = s

        # BM25 trả về theo thứ tự doc_index gốc rồi
        tokenized_q = self.bm25._tokenize(query)
        bm25_by_doc = np.array(self.bm25.bm25.get_scores(tokenized_q), dtype=np.float32)

        # Min-max normalize trước khi cộng tuyến tính
        phobert_norm = self._minmax(phobert_by_doc)
        bm25_norm = self._minmax(bm25_by_doc)
        final = self.alpha * phobert_norm + (1.0 - self.alpha) * bm25_norm

        ranked = np.argsort(-final)[:top_k]
        results = []
        for idx in ranked:
            results.append({
                "document": self.rag.documents[int(idx)],
                "text": self.rag.document_texts[int(idx)],
                "score": float(final[idx]),
                "doc_index": int(idx),
                "phobert_score": float(phobert_by_doc[idx]),
                "bm25_score": float(bm25_by_doc[idx]),
            })
        return results
