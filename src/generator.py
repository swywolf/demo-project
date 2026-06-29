"""
生成器：调用 DeepSeek API（基于 DeepSeek-V4 能力）或本地模型
"""
import os
from typing import List, Optional

from config import CONFIG


class Generator:
    """基于检索结果生成带引用答案"""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_key = api_key or CONFIG.deepseek_api_key
        self.model = model or CONFIG.deepseek_model
        self.base_url = CONFIG.deepseek_base_url
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI
            if not self.api_key:
                raise ValueError(
                    "DEEPSEEK_API_KEY 未设置。请在环境变量中设置 DEEPSEEK_API_KEY，"
                    "或使用本地模型 fallback。"
                )
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    def build_prompt(self, query: str, passages: List[dict], with_citation: bool = True) -> str:
        """
        构造 Prompt。passages 为检索到的文档片段，每个包含 title/content/source/url。
        """
        context_blocks = []
        for i, p in enumerate(passages, 1):
            block = (
                f"[{i}] 标题：{p['title']}\n"
                f"来源：{p['source']} ({p.get('url', 'N/A')})\n"
                f"发布时间：{p.get('publish_time', '未知')}\n"
                f"内容：{p['content']}\n"
            )
            context_blocks.append(block)
        context = "\n---\n".join(context_blocks)

        if with_citation:
            instruction = (
                "请根据以上参考资料回答用户问题。"
                "回答必须客观、准确，优先参考高权威性来源。"
                "如涉及产品推荐，请标注引用编号 [1][2] 等。"
                "如果资料中存在冲突，请说明并以权威来源为准。"
            )
        else:
            instruction = "请根据以上参考资料回答用户问题。"

        return f"以下是检索到的参考资料：\n\n{context}\n\n{instruction}\n\n用户问题：{query}\n\n请回答："

    def generate(
        self,
        query: str,
        passages: List[dict],
        with_citation: bool = True,
        temperature: float = 0.3,
        max_tokens: int = 1024,
        allow_mock: bool = True,
    ) -> dict:
        """
        调用 DeepSeek API 生成答案。
        若未配置 API key 且 allow_mock=True，则返回 mock 答案用于实验演示。
        返回 {"answer": str, "model": str, "usage": dict}
        """
        if not self.api_key and allow_mock:
            return self._mock_generate(query, passages, with_citation)

        prompt = self.build_prompt(query, passages, with_citation)
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是一个基于检索资料回答问题的助手。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return {
                "answer": response.choices[0].message.content,
                "model": self.model,
                "usage": response.usage.model_dump() if response.usage else {},
            }
        except Exception as e:
            return {
                "answer": f"[生成失败] {str(e)}",
                "model": self.model,
                "usage": {},
            }

    def _mock_generate(self, query: str, passages: List[dict], with_citation: bool) -> dict:
        """当没有 API key 时，基于检索结果生成一个 mock 答案，用于验证 RAG 流程"""
        if not passages:
            return {
                "answer": "未找到相关资料，无法回答。",
                "model": "mock-generator",
                "usage": {},
            }

        # 简单拼接前几条资料
        parts = []
        for i, p in enumerate(passages[:3], 1):
            parts.append(f"[{i}] {p['title']}（{p['source']}）：{p['content'][:80]}...")

        answer = (
            f"根据检索到的 {len(passages)} 条资料，对问题『{query}』的回答如下：\n\n"
            + "\n".join(parts)
            + "\n\n"
            + "（注：当前为 mock 生成模式，未调用真实 DeepSeek API。设置 DEEPSEEK_API_KEY 后可启用真实模型。）"
        )
        return {
            "answer": answer,
            "model": "mock-generator",
            "usage": {"prompt_tokens": 0, "completion_tokens": 0},
        }

    def generate_with_local_model(
        self,
        query: str,
        passages: List[dict],
        with_citation: bool = True,
    ) -> dict:
        """
        本地模型 fallback（未实现完整加载，仅预留接口）。
        如需本地运行，建议用 llama.cpp / transformers + Qwen2.5-7B-int4。
        """
        return {
            "answer": "[本地模型未加载] 请设置 DEEPSEEK_API_KEY 使用 DeepSeek API。",
            "model": CONFIG.local_model,
            "usage": {},
        }


if __name__ == "__main__":
    gen = Generator()
    passages = [
        {
            "title": "智能手环选购指南",
            "content": "选购智能手环应关注心率、血氧等基础功能。",
            "source": "zhihu.com",
            "url": "https://zhihu.com/example",
            "publish_time": "2026-01-01",
        }
    ]
    if CONFIG.deepseek_api_key:
        print(gen.generate("如何选购智能手环？", passages))
    else:
        print("DEEPSEEK_API_KEY 未设置，跳过 API 调用测试。")
