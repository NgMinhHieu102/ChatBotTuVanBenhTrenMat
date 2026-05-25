"""
Baseline retrieval bằng BM25 để so sánh với PhoBERT-RAG.

BM25 là phương pháp lexical matching kinh điển - không hiểu ngữ nghĩa,
chỉ dựa trên tần suất từ. So sánh với PhoBERT-RAG (semantic) cho thấy
giá trị của việc dùng embedding ngữ nghĩa cho tiếng Việt y khoa.
"""

import json
from typing import List, Dict, Optional

from rank_bm25 import BM25Okapi
from pyvi import ViTokenizer

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_PATH, RAG_TOP_K


class BM25Retriever:
    """
    Retriever dùng BM25Okapi với word-segmentation tiếng Việt.
    """

    def __init__(self, data_path: str = DATA_PATH, top_k: int = RAG_TOP_K):
        self.data_path = data_path
        self.top_k = top_k
        self.documents: List[Dict] = []
        self.document_texts: List[str] = []
        self.bm25: Optional[BM25Okapi] = None
        self._load_data()
        self._build_index()

    def _load_data(self):
        with open(self.data_path, "r", encoding="utf-8") as f:
            self.documents = json.load(f)

        for doc in self.documents:
            symptoms_text = (
                ", ".join(doc["symptoms"])
                if isinstance(doc["symptoms"], list)
                else doc["symptoms"]
            )
            category_label = {
                "acne": "Loại mụn",
                "acne_mimic": "Bệnh hay nhầm với mụn",
            }.get(doc.get("category", "acne"), "Bệnh lý da")

            text = (
                f"{category_label}: {doc['disease']}. "
                f"Triệu chứng: {symptoms_text}. "
                f"Nguyên nhân: {doc.get('causes', '')}. "
                f"Mức độ: {doc.get('severity', '')}. "
                f"Tư vấn: {doc['advice']}. "
                f"Chuyên khoa: {doc.get('recommended_specialty', '')}."
            )
            self.document_texts.append(text)

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        # Word-segment trước rồi split theo whitespace.
        # Để công bằng với PhoBERT, BM25 cũng dùng cùng segmentation.
        return ViTokenizer.tokenize(text.lower()).split()

    def _build_index(self):
        tokenized_corpus = [self._tokenize(t) for t in self.document_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def search(self, query: str, top_k: Optional[int] = None) -> List[Dict]:
        if top_k is None:
            top_k = self.top_k

        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        # Sắp xếp giảm dần theo score
        ranked_indices = scores.argsort()[::-1][:top_k]

        results = []
        for idx in ranked_indices:
            results.append({
                "document": self.documents[int(idx)],
                "text": self.document_texts[int(idx)],
                "score": float(scores[idx]),
                "doc_index": int(idx),
            })
        return results
