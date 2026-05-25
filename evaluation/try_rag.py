"""
CLI thử nghiệm RAG retrieval mà không cần Gemini API.
Gõ câu hỏi, xem top-K tài liệu PhoBERT tìm được + so sánh với BM25.

Cách chạy:
    KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 \
        ./venv/bin/python -m evaluation.try_rag
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.rag_system import get_rag_system
from data.bm25_baseline import BM25Retriever


def print_results(name: str, results):
    print(f"\n--- {name} ---")
    if not results:
        print("  (không có kết quả)")
        return
    for i, r in enumerate(results, 1):
        print(f"  {i}. [{r['score']:.3f}] {r['document']['disease']}")
        print(f"     → Chuyên khoa: {r['document']['recommended_specialty']}")


def main():
    print("Khởi tạo PhoBERT-RAG và BM25 (lần đầu mất ~1 phút)...")
    rag = get_rag_system()
    bm25 = BM25Retriever()
    print("\nSẵn sàng. Gõ câu hỏi (Ctrl+C để thoát):\n")

    try:
        while True:
            query = input("> ").strip()
            if not query:
                continue

            phobert_results = rag.search(query, top_k=5, apply_threshold=False)
            bm25_results = bm25.search(query, top_k=5)

            print_results("PhoBERT-RAG (mean pooling)", phobert_results)
            print_results("BM25 baseline", bm25_results)
            print()
    except (KeyboardInterrupt, EOFError):
        print("\nThoát.")


if __name__ == "__main__":
    main()
