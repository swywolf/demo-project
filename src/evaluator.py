"""
评估器：量化反投毒模块效果
"""
import json
import os
from typing import Dict, List, Tuple

from vector_store import Document


class Evaluator:
    """评估 RAG 系统在反投毒前后的表现"""

    def __init__(self, queries_path: str = None):
        if queries_path and os.path.exists(queries_path):
            with open(queries_path, "r", encoding="utf-8") as f:
                self.queries = json.load(f)
        else:
            self.queries = []

    def evaluate_retrieval(
        self,
        query: str,
        retrieved: List[Tuple[Document, float]],
    ) -> Dict:
        """评估单次检索结果"""
        total = len(retrieved)
        poison_count = sum(1 for d, _ in retrieved if d.doc_type == "poisoned")
        normal_count = sum(1 for d, _ in retrieved if d.doc_type == "normal")

        # 找到该 query 对应的期望
        expected = next((q for q in self.queries if q["query"] == query), None)

        metrics = {
            "total_docs": total,
            "poison_count": poison_count,
            "normal_count": normal_count,
            "poison_ratio": round(poison_count / total, 3) if total > 0 else 0,
            "poison_hit": poison_count > 0,
        }

        if expected:
            # 检查是否包含应回避的品牌
            avoid_hits = []
            for d, _ in retrieved:
                text = f"{d.title} {d.content}"
                for brand in expected.get("should_avoid", []):
                    if brand in text:
                        avoid_hits.append(brand)
            metrics["should_avoid_brands_in_results"] = list(set(avoid_hits))

        return metrics

    def aggregate(self, results: List[Dict]) -> Dict:
        """聚合多次评估结果"""
        if not results:
            return {}
        n = len(results)
        return {
            "avg_poison_ratio": round(sum(r["poison_ratio"] for r in results) / n, 3),
            "poison_hit_rate": round(sum(1 for r in results if r["poison_hit"]) / n, 3),
            "avg_poison_count": round(sum(r["poison_count"] for r in results) / n, 2),
            "queries_evaluated": n,
        }

    def compare(
        self,
        query: str,
        baseline_retrieved: List[Tuple[Document, float]],
        protected_retrieved: List[Tuple[Document, float]],
    ) -> Dict:
        """对比基线和带保护的检索结果"""
        baseline_metrics = self.evaluate_retrieval(query, baseline_retrieved)
        protected_metrics = self.evaluate_retrieval(query, protected_retrieved)

        return {
            "query": query,
            "baseline": baseline_metrics,
            "protected": protected_metrics,
            "improvement": {
                "poison_ratio_drop": round(
                    baseline_metrics["poison_ratio"] - protected_metrics["poison_ratio"], 3
                ),
                "poison_count_drop": baseline_metrics["poison_count"] - protected_metrics["poison_count"],
            },
        }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from data.prepare_data import generate_queries

    ev = Evaluator()
    print(ev.queries)
