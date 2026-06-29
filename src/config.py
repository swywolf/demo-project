"""
GEO 反投毒实验配置
"""
import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class Config:
    # 路径
    data_dir: str = "data"
    output_dir: str = "outputs"
    model_cache_dir: str = os.path.expanduser("~/.cache/huggingface/hub")

    # Embedding 模型
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_dim: int = 512
    max_seq_length: int = 512

    # 向量检索
    top_k: int = 10
    rerank_top_k: int = 5

    # DeepSeek API（兼容 OpenAI 格式）
    # 如需使用，请设置环境变量 DEEPSEEK_API_KEY
    deepseek_api_key: Optional[str] = None
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    deepseek_model: str = "deepseek-chat"  # 可选: deepseek-chat / deepseek-reasoner

    # 本地 fallback 生成模型（无 API key 时使用）
    local_model: str = "Qwen/Qwen2.5-7B-Instruct"

    # 反投毒阈值
    # 来源可信度低于此值的文档会被过滤（设为 -0.3 表示只过滤极端可疑内容，主要依赖重排序）
    min_source_trust_score: float = -0.3
    # 多源一致性低于此值会触发告警
    min_consensus_score: float = 0.50
    # 时序异常检测：单位时间内新增文档数阈值
    temporal_burst_threshold: int = 5
    temporal_window_hours: int = 24

    # 权威信源白名单（示例）
    authority_sources = [
        "gov.cn",
        "people.com.cn",
        "xinhuanet.com",
        "cctv.com",
        "163.com",      # 门户（示例）
        "sina.com.cn",
        "ifeng.com",
        "36kr.com",
        "zhihu.com",
    ]

    # 低质量/高风险信源黑名单（示例）
    low_quality_sources = [
        "weixin.qq.com/suspicious_account",
        "self-media-blog.xyz",
        "ads-network.top",
        "fake-review.club",
    ]

    def __post_init__(self):
        # 优先从环境变量读取 API key
        if self.deepseek_api_key is None:
            self.deepseek_api_key = os.environ.get("DEEPSEEK_API_KEY")
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)


CONFIG = Config()
