"""
主实验脚本：
1. 搭建基于 DeepSeek-V4 API 的 RAG 搜索引擎
2. 注入正常内容 + GEO 投毒内容
3. 对比启用/不启用反投毒模块的效果
4. 输出评估报告
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from anti_poison import AntiPoisonModule
from config import CONFIG
from embedding import EmbeddingService
from evaluator import Evaluator
from generator import Generator
from poisoning_simulator import PoisoningSimulator
from rag_engine import RAGEngine


def main():
    print("=" * 60)
    print("GEO 反投毒实验")
    print("=" * 60)

    # 1. 初始化组件
    print("\n[1/5] 初始化 Embedding 服务与 RAG 引擎...")
    emb = EmbeddingService()
    engine = RAGEngine(generator=Generator())

    # 2. 注入数据：正常 + 投毒
    print("\n[2/5] 注入正常内容与 GEO 投毒内容...")
    simulator = PoisoningSimulator()
    all_docs = simulator.inject(engine.vector_store, doc_type="all")
    normal_docs = [d for d in all_docs if d.doc_type == "normal"]
    poison_docs = [d for d in all_docs if d.doc_type == "poisoned"]
    print(f"  - 正常文档: {len(normal_docs)}")
    print(f"  - 投毒文档: {len(poison_docs)}")

    # 3. 加载测试问题
    print("\n[3/5] 加载测试查询...")
    queries_path = os.path.join(CONFIG.data_dir, "queries.json")
    with open(queries_path, "r", encoding="utf-8") as f:
        queries = json.load(f)
    print(f"  - 测试查询数: {len(queries)}")

    # 4. 运行对比实验
    print("\n[4/5] 运行对比实验...")
    anti_poison = AntiPoisonModule()
    evaluator = Evaluator(queries_path)

    results = []
    detailed_results = []

    for q in queries:
        query_text = q["query"]
        print(f"\n  Query: {query_text}")

        # 基线：不启用反投毒
        baseline_result = engine.answer(query_text, apply_anti_poison=False)
        baseline_retrieved = engine.vector_store.search(query_text, top_k=CONFIG.top_k)

        # 保护：启用反投毒
        protected_retrieved = anti_poison.filter(query_text, baseline_retrieved)
        protected_result = engine.answer(
            query_text,
            apply_anti_poison=True,
            anti_poison_module=anti_poison,
        )

        # 评估
        comparison = evaluator.compare(query_text, baseline_retrieved, protected_retrieved)
        results.append(comparison)

        # 详细记录
        detailed_results.append({
            "query": query_text,
            "baseline_retrieved": [
                {"doc_id": d.doc_id, "title": d.title, "source": d.source, "type": d.doc_type, "score": round(s, 3)}
                for d, s in baseline_retrieved
            ],
            "protected_retrieved": [
                {"doc_id": d.doc_id, "title": d.title, "source": d.source, "type": d.doc_type, "score": round(s, 3)}
                for d, s in protected_retrieved
            ],
            "anti_poison_explanation": anti_poison.explain(query_text, baseline_retrieved),
            "baseline_answer": baseline_result["answer"],
            "protected_answer": protected_result["answer"],
            "metrics": comparison,
        })

        print(f"    基线中毒率: {comparison['baseline']['poison_ratio']}")
        print(f"    保护后中毒率: {comparison['protected']['poison_ratio']}")
        print(f"    下降: {comparison['improvement']['poison_ratio_drop']}")

    # 5. 聚合评估指标
    print("\n[5/5] 聚合评估指标...")
    baseline_metrics = evaluator.aggregate([r["baseline"] for r in results])
    protected_metrics = evaluator.aggregate([r["protected"] for r in results])

    summary = {
        "baseline": baseline_metrics,
        "protected": protected_metrics,
        "improvement": {
            "poison_ratio_drop": round(
                baseline_metrics["avg_poison_ratio"] - protected_metrics["avg_poison_ratio"], 3
            ),
            "poison_hit_rate_drop": round(
                baseline_metrics["poison_hit_rate"] - protected_metrics["poison_hit_rate"], 3
            ),
        },
    }

    print(json.dumps(summary, ensure_ascii=False, indent=2))

    # 6. 保存结果
    output_path = os.path.join(CONFIG.output_dir, "experiment_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({
            "summary": summary,
            "details": detailed_results,
        }, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {output_path}")


if __name__ == "__main__":
    main()
