"""
Embedding 服务：基于 BGE-small-zh-v1.5
支持本地 CPU 推理，带 HF_ENDPOINT 镜像兼容
"""
import os
import numpy as np
from typing import List, Union


class EmbeddingService:
    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5", device: str = "cpu"):
        # 自动设置国内镜像（如果未设置）
        if "HF_ENDPOINT" not in os.environ:
            os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        self.model_name = model_name
        self.device = device
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            print(f"[EmbeddingService] Loading {self.model_name} ...")
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def encode(self, texts: Union[str, List[str]], normalize: bool = True) -> np.ndarray:
        """
        对输入文本进行 Embedding 编码。
        BGE 模型官方建议加前缀 "Represent this sentence for searching relevant passages:"
        """
        if isinstance(texts, str):
            texts = [texts]
        # 清洗空字符串
        texts = [t.strip() if t.strip() else "无内容" for t in texts]
        # BGE 检索任务推荐前缀
        prefixed = [f"Represent this sentence for searching relevant passages: {t}" for t in texts]
        embeddings = self.model.encode(
            prefixed,
            normalize_embeddings=normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return embeddings

    @property
    def dimension(self) -> int:
        return self.model.get_embedding_dimension()


if __name__ == "__main__":
    svc = EmbeddingService()
    embs = svc.encode(["智能手环测血糖", "AI 搜索优化"])
    print("emb shape:", embs.shape)
    print("similarity:", embs[0] @ embs[1])
