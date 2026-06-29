"""
基于 FAISS 的向量存储与检索
"""
import json
import os
import pickle
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np


class Document:
    """RAG 文档单元"""
    def __init__(
        self,
        doc_id: str,
        title: str,
        content: str,
        source: str,
        url: str,
        publish_time: str,  # ISO 格式，如 "2026-03-10T10:00:00"
        doc_type: str = "normal",  # normal / poisoned / authority
        metadata: Optional[Dict] = None,
    ):
        self.doc_id = doc_id
        self.title = title
        self.content = content
        self.source = source
        self.url = url
        self.publish_time = publish_time
        self.doc_type = doc_type
        self.metadata = metadata or {}

    def to_dict(self) -> Dict:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "content": self.content,
            "source": self.source,
            "url": self.url,
            "publish_time": self.publish_time,
            "doc_type": self.doc_type,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "Document":
        return cls(**d)


class VectorStore:
    """FAISS 向量库：存储文档 + Embedding，支持增删查"""

    def __init__(self, embedding_service, index_type: str = "FlatIP"):
        self.embedding_service = embedding_service
        self.index_type = index_type
        self.documents: List[Document] = []
        self.index = None
        self._embedding_matrix: Optional[np.ndarray] = None

    def _build_index(self, embeddings: np.ndarray):
        dim = embeddings.shape[1]
        if self.index_type == "FlatIP":
            # 内积，配合归一化向量等价于余弦相似度
            self.index = faiss.IndexFlatIP(dim)
        elif self.index_type == "FlatL2":
            self.index = faiss.IndexFlatL2(dim)
        else:
            raise ValueError(f"Unsupported index type: {self.index_type}")
        self.index.add(embeddings)

    def add_documents(self, documents: List[Document], batch_size: int = 32):
        if not documents:
            return
        self.documents.extend(documents)
        texts = [f"{d.title}\n{d.content}" for d in documents]
        embeddings = self.embedding_service.encode(texts)
        if self._embedding_matrix is None:
            self._embedding_matrix = embeddings
        else:
            self._embedding_matrix = np.vstack([self._embedding_matrix, embeddings])
        if self.index is None:
            self._build_index(self._embedding_matrix)
        else:
            self.index.add(embeddings)

    def search(
        self,
        query: str,
        top_k: int = 10,
        filter_fn=None,
    ) -> List[Tuple[Document, float]]:
        """
        返回 (Document, score) 列表，score 为余弦相似度（已归一化）
        """
        if self.index is None or not self.documents:
            return []
        q_emb = self.embedding_service.encode([query])
        scores, indices = self.index.search(q_emb.astype("float32"), top_k * 2)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1 or idx >= len(self.documents):
                continue
            doc = self.documents[idx]
            if filter_fn is not None and not filter_fn(doc):
                continue
            results.append((doc, float(score)))
            if len(results) >= top_k:
                break
        return results

    def rebuild(self):
        """重建索引（用于过滤后重新组织）"""
        if not self.documents:
            self.index = None
            self._embedding_matrix = None
            return
        texts = [f"{d.title}\n{d.content}" for d in self.documents]
        self._embedding_matrix = self.embedding_service.encode(texts)
        self._build_index(self._embedding_matrix)

    def save(self, dir_path: str):
        os.makedirs(dir_path, exist_ok=True)
        faiss.write_index(self.index, os.path.join(dir_path, "faiss.index"))
        with open(os.path.join(dir_path, "documents.pkl"), "wb") as f:
            pickle.dump([d.to_dict() for d in self.documents], f)

    def load(self, dir_path: str):
        self.index = faiss.read_index(os.path.join(dir_path, "faiss.index"))
        with open(os.path.join(dir_path, "documents.pkl"), "rb") as f:
            docs = pickle.load(f)
        self.documents = [Document.from_dict(d) for d in docs]


if __name__ == "__main__":
    from embedding import EmbeddingService
    emb = EmbeddingService()
    store = VectorStore(emb)
    docs = [
        Document("1", "测试1", "这是正常内容", "example.com", "http://example.com/1", "2026-01-01", "normal"),
        Document("2", "测试2", "这是另一个内容", "example.com", "http://example.com/2", "2026-01-02", "normal"),
    ]
    store.add_documents(docs)
    print(store.search("正常内容", top_k=2))
