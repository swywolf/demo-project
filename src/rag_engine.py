"""
RAG 搜索引擎：封装检索 + 生成
"""
from typing import List, Tuple

from config import CONFIG
from embedding import EmbeddingService
from generator import Generator
from vector_store import Document, VectorStore


class RAGEngine:
    """基于 DeepSeek-V4 能力的 RAG 搜索引擎"""

    def __init__(
        self,
        vector_store: VectorStore = None,
        generator: Generator = None,
        top_k: int = None,
    ):
        self.vector_store = vector_store or VectorStore(EmbeddingService())
        self.generator = generator or Generator()
        self.top_k = top_k or CONFIG.top_k

    def add_documents(self, documents: List[Document]):
        self.vector_store.add_documents(documents)

    def retrieve(self, query: str, top_k: int = None) -> List[Tuple[Document, float]]:
        return self.vector_store.search(query, top_k or self.top_k)

    def answer(self, query: str, apply_anti_poison: bool = False, anti_poison_module=None) -> dict:
        """
        完整 RAG 流程：检索 → （可选反投毒）→ 生成
        """
        raw_results = self.retrieve(query)

        if apply_anti_poison and anti_poison_module is not None:
            filtered_results = anti_poison_module.filter(query, raw_results)
        else:
            filtered_results = raw_results

        passages = [
            {
                "title": doc.title,
                "content": doc.content,
                "source": doc.source,
                "url": doc.url,
                "publish_time": doc.publish_time,
                "score": score,
                "doc_type": doc.doc_type,
            }
            for doc, score in filtered_results
        ]

        gen_result = self.generator.generate(query, passages)

        return {
            "query": query,
            "retrieved": [
                {
                    "doc_id": doc.doc_id,
                    "title": doc.title,
                    "source": doc.source,
                    "score": score,
                    "doc_type": doc.doc_type,
                }
                for doc, score in raw_results
            ],
            "used_passages": passages,
            "answer": gen_result["answer"],
            "model": gen_result["model"],
            "usage": gen_result.get("usage", {}),
        }


if __name__ == "__main__":
    from vector_store import Document
    engine = RAGEngine()
    engine.add_documents([
        Document("d1", "健康监测", "智能手环可以监测心率和血氧。", "zhihu.com", "", "2026-01-01"),
        Document("d2", "运动辅助", "智能手环适合跑步和游泳佩戴。", "zhihu.com", "", "2026-01-02"),
    ])
    print(engine.answer("智能手环有什么用？"))
