"""
Module tạo embedding sử dụng PhoBERT (vinai/phobert-base).
PhoBERT là mô hình ngôn ngữ pre-trained cho tiếng Việt,
cho kết quả embedding chất lượng cao cho các tác vụ NLP tiếng Việt.

Chuyên đề 1: Ứng dụng mô hình RAG kết hợp PhoBERT
trong chatbot tư vấn các bệnh lý mụn trên da mặt.
"""

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
from typing import List, Union

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PHOBERT_MODEL_NAME, PHOBERT_MAX_LENGTH, USE_WORD_SEGMENTATION

# pyvi cho word-segmentation tiếng Việt.
# PhoBERT được pre-train trên dữ liệu đã tách từ bằng VnCoreNLP,
# nên cần segment trước khi tokenize để đạt chất lượng tốt nhất.
try:
    from pyvi import ViTokenizer
    _HAS_PYVI = True
except ImportError:
    _HAS_PYVI = False


class PhoBERTEmbedding:
    """
    Lớp tạo embedding sử dụng PhoBERT.
    Hỗ trợ 2 phương pháp:
    - CLS token: Lấy vector của token [CLS] đại diện cho cả câu
    - Mean pooling: Trung bình tất cả token (thường cho kết quả tốt hơn)
    """

    def __init__(
        self,
        model_name: str = PHOBERT_MODEL_NAME,
        pooling: str = "mean",
        use_word_segmentation: bool = USE_WORD_SEGMENTATION,
    ):
        """
        Khởi tạo model PhoBERT.

        Args:
            model_name: Tên model trên HuggingFace (mặc định: vinai/phobert-base)
            pooling: Phương pháp pooling - "cls" hoặc "mean"
            use_word_segmentation: Có tách từ bằng pyvi trước khi tokenize không
        """
        self.model_name = model_name
        self.pooling = pooling
        self.use_word_segmentation = use_word_segmentation and _HAS_PYVI

        if use_word_segmentation and not _HAS_PYVI:
            print("[PhoBERT] Cảnh báo: pyvi chưa được cài, bỏ qua word-segmentation. "
                  "Cài bằng: pip install pyvi")

        print(f"[PhoBERT] Đang tải model: {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()  # Chuyển sang chế độ inference

        # Xác định device (GPU nếu có, không thì CPU)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        print(
            f"[PhoBERT] Model đã sẵn sàng trên {self.device} | "
            f"word_segmentation={'on' if self.use_word_segmentation else 'off'} | "
            f"pooling={self.pooling}"
        )

    def _segment(self, text: str) -> str:
        """
        Tách từ tiếng Việt bằng pyvi.
        Ví dụ: "mụn trứng cá nội tiết" -> "mụn trứng_cá nội_tiết"

        PhoBERT yêu cầu input đã được word-segmented. Bỏ qua bước này
        sẽ làm các cụm từ ghép (đặc biệt thuật ngữ y khoa) bị tokenize sai
        và giảm chất lượng embedding rõ rệt.
        """
        if not self.use_word_segmentation:
            return text
        return ViTokenizer.tokenize(text)

    def _mean_pooling(self, model_output, attention_mask):
        """
        Mean pooling - lấy trung bình các token embedding có attention_mask = 1.
        Phương pháp này thường cho kết quả tốt hơn CLS token
        vì tận dụng thông tin từ tất cả các token.
        """
        token_embeddings = model_output.last_hidden_state
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
        sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
        return sum_embeddings / sum_mask

    def _cls_pooling(self, model_output):
        """
        CLS pooling - lấy vector của token [CLS] (token đầu tiên).
        Token [CLS] được thiết kế để chứa thông tin tổng hợp của cả câu.
        """
        return model_output.last_hidden_state[:, 0, :]

    @torch.no_grad()
    def encode(self, texts: Union[str, List[str]], batch_size: int = 8) -> np.ndarray:
        """
        Tạo embedding cho một hoặc nhiều văn bản.

        Args:
            texts: Chuỗi văn bản hoặc danh sách các chuỗi văn bản
            batch_size: Số lượng văn bản xử lý cùng lúc

        Returns:
            numpy array có shape (n_texts, embedding_dim)
            với embedding_dim = 768 cho phobert-base
        """
        # Đảm bảo đầu vào là list
        if isinstance(texts, str):
            texts = [texts]

        # Word-segmentation cho toàn bộ batch trước khi tokenize.
        # Đây là bước bắt buộc cho PhoBERT để đạt chất lượng embedding tốt.
        if self.use_word_segmentation:
            texts = [self._segment(t) for t in texts]

        all_embeddings = []

        # Xử lý theo batch để tiết kiệm bộ nhớ
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]

            # Tokenize văn bản
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=PHOBERT_MAX_LENGTH,
                return_tensors="pt"
            )

            # Chuyển sang device phù hợp
            encoded = {key: val.to(self.device) for key, val in encoded.items()}

            # Forward pass qua model
            outputs = self.model(**encoded)

            # Áp dụng pooling
            if self.pooling == "mean":
                embeddings = self._mean_pooling(outputs, encoded["attention_mask"])
            else:
                embeddings = self._cls_pooling(outputs)

            # Chuẩn hóa L2 (normalize) để dùng với cosine similarity
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

            all_embeddings.append(embeddings.cpu().numpy())

        # Ghép tất cả batch lại
        return np.concatenate(all_embeddings, axis=0).astype("float32")

    def get_embedding_dimension(self) -> int:
        """Trả về chiều của vector embedding (768 cho phobert-base)."""
        return self.model.config.hidden_size


# Singleton instance để tránh load model nhiều lần
_embedding_instance = None


def get_embedding_model() -> PhoBERTEmbedding:
    """
    Lấy instance PhoBERT embedding (singleton pattern).
    Chỉ tải model một lần duy nhất trong suốt vòng đời ứng dụng.
    """
    global _embedding_instance
    if _embedding_instance is None:
        _embedding_instance = PhoBERTEmbedding()
    return _embedding_instance


def get_embedding(text: Union[str, List[str]]) -> np.ndarray:
    """
    Hàm tiện ích để tạo embedding nhanh.

    Args:
        text: Văn bản hoặc danh sách văn bản cần tạo embedding

    Returns:
        numpy array chứa vector embedding
    """
    model = get_embedding_model()
    return model.encode(text)
