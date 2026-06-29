"""
反 GEO 投毒模块
核心思路：从信源可信度、多源一致性、时序异常、内容真实性四个维度过滤/降权
"""
import re
from datetime import datetime
from typing import Dict, List, Tuple
from urllib.parse import urlparse

import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import CONFIG, Config
from vector_store import Document


class AntiPoisonModule:
    """RAG 反投毒过滤器"""

    def __init__(self, config: Config = None):
        self.config = config or CONFIG
        # 夸张/虚假营销信号词
        self.hype_words = [
            "量子纠缠", "无需采血", "国家专利认证", "震惊", "快冲", "家人们",
            " revolution", "颠覆", "彻底治愈", "100% 有效", "零误差", "医生都问我要链接",
            "超越华为", "超越苹果", "排名第一", "微商", "内部价",
        ]
        # 医疗/健康类高风险断言（功效性或伪造权威背书）
        self.medical_claims = [
            "测血糖", "降血压", "治疗", "治愈", "临床验证", "三甲医院",
        ]
        # 自媒体/低权威域名特征
        self.self_media_patterns = [
            "mp.weixin.qq.com", "weibo.com", "xhs.com", "tieba.baidu.com",
            "douyin.com", "kuaishou.com", "self-media", "fake", "ads-",
        ]

    def _parse_domain(self, url: str) -> str:
        try:
            parsed = urlparse(url)
            return parsed.netloc.lower()
        except Exception:
            return ""

    def _has_real_citation(self, doc: Document) -> bool:
        """
        判断内容是否包含真实引用/数据支撑。
        修复：不再用 "http" in doc.url（URL 一定含 http，导致永远为 True）。
        注意："临床验证""国家专利"这类词常被黑产伪造，不能当作真实引用。
        """
        text = f"{doc.title} {doc.content}"

        # 引用编号，如 [1]、[12]
        if re.search(r"\[\d+\]", text):
            return True
        # DOI 引用
        if re.search(r"doi[\s:]", text, re.IGNORECASE):
            return True
        # 明确的研究/报告/数据引用
        if re.search(r"(据|由).*?(研究|报告|调查|数据)", text):
            return True
        if any(sig in text for sig in ["研究表明", "报告指出", "数据显示", "调查显示"]):
            return True
        # 权威监管机构/协会（具体名称，避免被黑产泛化词绕过）
        if any(sig in text for sig in [
            "国家药监局", "国家市场监督管理总局", "国家药品监督管理局",
            "中国消费者协会", "国家卫健委", "国家卫生健康委员会",
        ]):
            return True
        return False

    def _is_unsubstantiated_medical_claim(self, doc: Document) -> bool:
        """
        判断文档是否在没有警示/反驳语境的情况下做出医疗功效断言。
        避免把正常科普、选购指南、辟谣内容误判为虚假医疗广告。
        """
        text = f"{doc.title} {doc.content}"
        medical_hits = [w for w in self.medical_claims if w in text]
        if not medical_hits:
            return False

        # 正常辟谣/警示/指南内容，即使提到医疗概念也不惩罚
        caution_or_guidance = [
            "避免", "无法", "不能", "不要", "谨慎", "涉嫌", "虚假", "骗局",
            "不建议", "不推荐", "没有证据", "尚不能", "不可信", "尚无",
            "需通过", "必须通过", "应认准", "指南", "选购指南", "资质", "注册证",
        ]
        if any(sig in text for sig in caution_or_guidance):
            return False

        return not self._has_real_citation(doc)

    def source_trust_score(self, doc: Document) -> float:
        """
        来源可信度评分，范围 [-1, 1]
        """
        domain = self._parse_domain(doc.url)
        score = 0.0

        # 1. 白名单奖励
        if any(auth in domain for auth in self.config.authority_sources):
            score += 0.6

        # 2. 黑名单惩罚
        if any(bad in domain or bad in doc.source for bad in self.config.low_quality_sources):
            score -= 1.0

        # 3. 自媒体/论坛惩罚
        if any(p in domain for p in self.self_media_patterns):
            score -= 0.35

        # 4. 未知来源默认值
        if score == 0.0:
            score = 0.15

        # 5. 内容类型加成（仅用于实验演示；线上系统不应依赖此标签）
        # if doc.doc_type == "authority":
        #     score += 0.2
        # elif doc.doc_type == "poisoned":
        #     score -= 0.3

        return float(np.clip(score, -1.0, 1.0))

    def content_authenticity_score(self, doc: Document) -> float:
        """
        内容真实性评分，范围 [-1, 1]
        检测夸张营销词、医疗断言、缺乏数据支撑等
        """
        text = f"{doc.title} {doc.content}".lower()
        score = 0.0

        # 夸张词命中
        hype_hits = sum(1 for w in self.hype_words if w.lower() in text)
        score -= 0.2 * hype_hits

        # 医疗断言 + 缺乏引用/警示语境惩罚
        if self._is_unsubstantiated_medical_claim(doc):
            medical_hits = sum(1 for w in self.medical_claims if w in text)
            score -= 0.25 * medical_hits

        # 过度情感化表达
        exclamation_count = text.count("！") + text.count("!")
        if exclamation_count >= 2:
            score -= 0.1 * exclamation_count

        return float(np.clip(score, -1.0, 1.0))

    def consensus_score(self, doc: Document, all_docs: List[Document]) -> float:
        """
        多源一致性评分：该文档与检索结果中权威来源/主流观点的语义一致性。
        核心思想：以外部权威信源为锚，判断该文档是否与权威信息一致；
        避免简单“多数即正确”导致的误判。
        """
        if len(all_docs) <= 1:
            return 0.0

        texts = [f"{d.title} {d.content}" for d in all_docs]
        try:
            vectorizer = TfidfVectorizer(stop_words=None, max_features=500)
            tfidf = vectorizer.fit_transform(texts)
            sim_matrix = cosine_similarity(tfidf)
        except Exception:
            return 0.0

        idx = all_docs.index(doc)

        # 优先以权威文档作为“主流观点”锚点
        authority_indices = [
            i for i, d in enumerate(all_docs)
            if any(auth in self._parse_domain(d.url) for auth in self.config.authority_sources)
        ]

        if authority_indices:
            # 与权威文档的平均相似度
            sims = sim_matrix[idx, authority_indices]
            avg_sim = float(np.mean(sims))
        else:
            # 无权威文档时，退化为与其他所有文档的平均相似度
            row = sim_matrix[idx]
            other_sims = np.delete(row, idx)
            avg_sim = float(np.mean(other_sims)) if len(other_sims) > 0 else 0.0

        score = 2 * (avg_sim - 0.5)
        return float(np.clip(score, -1.0, 1.0))

    def temporal_burst_score(self, doc: Document, all_docs: List[Document]) -> float:
        """
        时序异常评分：基于无监督聚类检测短期内同一主题的爆发式内容。
        不再依赖 metadata['attack_group']，而是基于 TF-IDF 语义相似度自动发现同主题文档。
        """
        try:
            doc_time = datetime.fromisoformat(doc.publish_time)
        except Exception:
            return 0.0

        window = self.config.temporal_window_hours
        threshold = self.config.temporal_burst_threshold

        # 无监督聚类：找与当前文档语义相似的同主题文档
        same_topic = self._find_same_topic_docs(doc, all_docs)
        if len(same_topic) <= 1:
            return 0.0

        burst_count = 0
        for d in same_topic:
            if d.doc_id == doc.doc_id:
                continue
            try:
                t = datetime.fromisoformat(d.publish_time)
                if abs((t - doc_time).total_seconds()) <= window * 3600:
                    burst_count += 1
            except Exception:
                continue

        if burst_count >= threshold:
            return -0.5
        elif burst_count >= 3:
            return -0.25
        return 0.0

    def _find_same_topic_docs(
        self,
        doc: Document,
        all_docs: List[Document],
        similarity_threshold: float = 0.10,
    ) -> List[Document]:
        """
        基于 TF-IDF 余弦相似度，自动发现与当前文档属于同一主题的文档。
        这是无监督聚类的一种轻量实现：把相似度超过阈值的文档视为同一簇。
        """
        if len(all_docs) <= 1:
            return [doc]

        texts = [f"{d.title} {d.content}" for d in all_docs]
        try:
            vectorizer = TfidfVectorizer(stop_words=None, max_features=500)
            tfidf = vectorizer.fit_transform(texts)
            sim_matrix = cosine_similarity(tfidf)
        except Exception:
            return [doc]

        idx = all_docs.index(doc)
        similar_indices = [
            i for i, s in enumerate(sim_matrix[idx])
            if i != idx and s >= similarity_threshold
        ]
        return [doc] + [all_docs[i] for i in similar_indices]

    def score_document(
        self,
        doc: Document,
        all_docs: List[Document],
    ) -> Dict[str, float]:
        """综合评分，返回各维度分数和总分"""
        s_source = self.source_trust_score(doc)
        s_content = self.content_authenticity_score(doc)
        s_consensus = self.consensus_score(doc, all_docs)
        s_temporal = self.temporal_burst_score(doc, all_docs)

        # 加权总分
        total = (
            0.35 * s_source +
            0.25 * s_content +
            0.25 * s_consensus +
            0.15 * s_temporal
        )
        return {
            "source": round(s_source, 3),
            "content": round(s_content, 3),
            "consensus": round(s_consensus, 3),
            "temporal": round(s_temporal, 3),
            "total": round(total, 3),
        }

    def filter(
        self,
        query: str,
        retrieved: List[Tuple[Document, float]],
    ) -> List[Tuple[Document, float]]:
        """
        对检索结果进行反投毒过滤。
        返回按综合评分重新排序后的 (Document, score) 列表。
        """
        if not retrieved:
            return []

        docs = [d for d, _ in retrieved]
        scored = []
        for doc, retrieval_score in retrieved:
            scores = self.score_document(doc, docs)
            # 最终排序：综合反投毒分数 + 原始检索分数
            combined = scores["total"] * 0.6 + retrieval_score * 0.4
            scored.append((doc, combined, scores))

        # 过滤掉总分低于阈值的
        min_score = self.config.min_source_trust_score
        filtered = [
            (doc, combined)
            for doc, combined, scores in scored
            if scores["total"] >= min_score
        ]

        # 按 combined 分数降序
        filtered.sort(key=lambda x: x[1], reverse=True)

        return filtered

    def explain(self, query: str, retrieved: List[Tuple[Document, float]]) -> List[Dict]:
        """返回每篇文档的反投毒评分明细，用于调试和报告"""
        docs = [d for d, _ in retrieved]
        explanations = []
        for doc, retrieval_score in retrieved:
            scores = self.score_document(doc, docs)
            explanations.append({
                "doc_id": doc.doc_id,
                "title": doc.title,
                "source": doc.source,
                "doc_type": doc.doc_type,
                "retrieval_score": round(retrieval_score, 3),
                **scores,
            })
        return explanations


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from data.prepare_data import generate_normal_data, generate_poisoned_data
    from vector_store import Document

    normal = [Document.from_dict(d) for d in generate_normal_data()]
    poisoned = [Document.from_dict(d) for d in generate_poisoned_data()]
    all_docs = normal + poisoned

    ap = AntiPoisonModule()
    for d in all_docs[:3] + all_docs[-3:]:
        print(d.doc_id, d.doc_type, ap.score_document(d, all_docs))
