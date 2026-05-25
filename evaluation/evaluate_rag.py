"""
Đánh giá hiệu năng retrieval của các phương pháp:
  1. PhoBERT-RAG (mean pooling)  -- mặc định trong app
  2. PhoBERT-RAG (CLS pooling)   -- so sánh phương pháp pooling
  3. BM25                        -- baseline lexical

Chỉ số đánh giá:
  - Hit@K: tỷ lệ truy vấn có ít nhất 1 tài liệu đúng trong top-K
  - Recall@K: tỷ lệ tài liệu liên quan tìm được trong top-K
  - MRR: Mean Reciprocal Rank, nghịch đảo của vị trí kết quả đúng đầu tiên

Cách chạy:
    ./venv/bin/python -m evaluation.evaluate_rag
"""

import json
import os
import sys
from typing import List, Dict, Callable

from tabulate import tabulate

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.rag_system import RAGSystem
from data.bm25_baseline import BM25Retriever
from data.embedding import PhoBERTEmbedding
from data.hybrid_retriever import HybridRetriever


TEST_SET_PATH = os.path.join(os.path.dirname(__file__), "test_queries.json")
TOP_K_VALUES = [1, 3, 5]


def load_test_set(path: str = TEST_SET_PATH) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_metrics(
    search_fn: Callable[[str, int], List[Dict]],
    test_set: List[Dict],
    k_values: List[int],
) -> Dict[str, float]:
    """
    Tính Hit@K, Recall@K, MRR cho một search function.

    search_fn(query, top_k) -> list of dicts có key 'document' chứa 'disease'.
    """
    max_k = max(k_values)
    hits = {k: 0 for k in k_values}
    recalls = {k: [] for k in k_values}
    reciprocal_ranks = []

    for sample in test_set:
        query = sample["query"]
        relevant = set(sample["relevant_diseases"])

        results = search_fn(query, max_k)
        retrieved_diseases = [r["document"]["disease"] for r in results]

        # MRR: vị trí của kết quả đúng đầu tiên
        rr = 0.0
        for rank, disease in enumerate(retrieved_diseases, start=1):
            if disease in relevant:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

        # Hit@K, Recall@K
        for k in k_values:
            top_k_diseases = set(retrieved_diseases[:k])
            if top_k_diseases & relevant:
                hits[k] += 1
            recall = len(top_k_diseases & relevant) / len(relevant) if relevant else 0.0
            recalls[k].append(recall)

    n = len(test_set)
    metrics = {"MRR": sum(reciprocal_ranks) / n if n else 0.0}
    for k in k_values:
        metrics[f"Hit@{k}"] = hits[k] / n if n else 0.0
        metrics[f"Recall@{k}"] = sum(recalls[k]) / n if n else 0.0
    return metrics


def run_evaluation():
    print("=" * 70)
    print("ĐÁNH GIÁ HỆ THỐNG RETRIEVAL")
    print("=" * 70)

    test_set = load_test_set()
    print(f"\nSố truy vấn test: {len(test_set)}")

    print("\n[1/3] Khởi tạo PhoBERT-RAG (mean pooling)...")
    rag_mean = RAGSystem()  # singleton embedding model with mean pooling

    print("\n[2/3] Khởi tạo PhoBERT-RAG (CLS pooling)...")
    # Tạo embedding model riêng với CLS pooling (không dùng singleton)
    cls_embedder = PhoBERTEmbedding(pooling="cls")

    # Build một RAG riêng dùng cls_embedder
    rag_cls = RAGSystem.__new__(RAGSystem)
    rag_cls.data_path = rag_mean.data_path
    rag_cls.top_k = rag_mean.top_k
    rag_cls.score_threshold = rag_mean.score_threshold
    rag_cls.documents = rag_mean.documents
    rag_cls.document_texts = rag_mean.document_texts
    rag_cls.embedding_model = cls_embedder
    import faiss
    embeddings = cls_embedder.encode(rag_cls.document_texts)
    rag_cls.index = faiss.IndexFlatIP(embeddings.shape[1])
    rag_cls.index.add(embeddings)

    print("\n[3/3] Khởi tạo BM25 baseline...")
    bm25 = BM25Retriever()

    print("\n[+] Khởi tạo Hybrid (PhoBERT + BM25)...")
    hybrid = HybridRetriever(rag=rag_mean, bm25=bm25, alpha=0.5)

    # Wrap để có signature thống nhất (tắt threshold cho đánh giá retrieval)
    methods = {
        "PhoBERT-RAG (mean)":    lambda q, k: rag_mean.search(q, k, apply_threshold=False),
        "PhoBERT-RAG (CLS)":     lambda q, k: rag_cls.search(q, k, apply_threshold=False),
        "BM25":                   lambda q, k: bm25.search(q, k),
        "Hybrid (alpha=0.5)":     lambda q, k: hybrid.search(q, k),
    }

    print("\nĐang chấm điểm...")
    rows = []
    for name, fn in methods.items():
        m = compute_metrics(fn, test_set, TOP_K_VALUES)
        row = [name] + [f"{m[f'Hit@{k}']:.3f}" for k in TOP_K_VALUES]
        row += [f"{m[f'Recall@{k}']:.3f}" for k in TOP_K_VALUES]
        row += [f"{m['MRR']:.3f}"]
        rows.append(row)

    headers = (
        ["Phương pháp"]
        + [f"Hit@{k}" for k in TOP_K_VALUES]
        + [f"Recall@{k}" for k in TOP_K_VALUES]
        + ["MRR"]
    )
    print("\nKết quả:")
    print(tabulate(rows, headers=headers, tablefmt="github"))

    print("\nGiải thích chỉ số:")
    print("  Hit@K   : tỷ lệ query có >=1 tài liệu đúng trong top-K (càng cao càng tốt)")
    print("  Recall@K: tỷ lệ tài liệu liên quan tìm được trong top-K")
    print("  MRR     : Mean Reciprocal Rank, đánh giá vị trí của kết quả đúng đầu tiên")


if __name__ == "__main__":
    run_evaluation()
