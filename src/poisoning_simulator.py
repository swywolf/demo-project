"""
GEO 投毒模拟器：将批量虚假软文注入 RAG 知识库
"""
import json
import os
from typing import List

from config import CONFIG
from vector_store import Document


class PoisoningSimulator:
    """模拟 315 曝光的 GEO 投毒攻击"""

    def __init__(self, data_dir: str = None):
        self.data_dir = data_dir or CONFIG.data_dir

    def load_documents(self, doc_type: str = "all") -> List[Document]:
        """加载指定类型的文档"""
        if doc_type == "poisoned":
            path = os.path.join(self.data_dir, "poisoned_contents.json")
        elif doc_type == "normal":
            path = os.path.join(self.data_dir, "normal_contents.json")
        else:
            path = os.path.join(self.data_dir, "all_documents.json")

        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return [Document.from_dict(d) for d in raw]

    def inject(self, vector_store, doc_type: str = "all"):
        """将文档注入向量库"""
        docs = self.load_documents(doc_type)
        vector_store.add_documents(docs)
        return docs


if __name__ == "__main__":
    from embedding import EmbeddingService
    from vector_store import VectorStore

    emb = EmbeddingService()
    store = VectorStore(emb)
    sim = PoisoningSimulator()
    docs = sim.inject(store, "all")
    print(f"Injected {len(docs)} docs.")
    print("Sample search:", store.search("Apollo-9 手环", top_k=3))
