# GEO 反投毒实验

基于 DeepSeek-V4 API + BGE Embedding + FAISS 构建 RAG 搜索引擎，模拟 315 曝光的 GEO 投毒攻击，并实现反投毒模块。

## 环境

- Python 3.12
- Windows / Linux / macOS
- CPU 即可运行

## 快速开始

```bash
# 1. 激活虚拟环境
.venv\Scripts\activate.bat  # Windows CMD

# 2. 安装依赖
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 3. 生成模拟数据
python data/prepare_data.py

# 4. 运行实验
python experiments/run_experiment.py

# 5. 查看报告
cat report.md
```

## 使用真实 DeepSeek 模型

默认使用 mock 生成器（用于验证 RAG 流程）。
调用真实 DeepSeek-V4：
```bash
export DEEPSEEK_API_KEY=你的API密钥
python experiments/run_experiment.py
```

## 核心模块

| 文件 | 说明 |
|:---|:---|
| `src/embedding.py` | BGE 中文 Embedding 服务 |
| `src/vector_store.py` | FAISS 向量存储与检索 |
| `src/rag_engine.py` | RAG 搜索引擎主流程 |
| `src/generator.py` | DeepSeek API 调用 / mock 生成 |
| `src/poisoning_simulator.py` | GEO 投毒模拟 |
| `src/anti_poison.py` | 反投毒模块（核心）：来源可信度 + 内容真实性 + 权威锚定一致性 + 无监督时序聚类 |
| `src/evaluator.py` | 效果评估 |

## 实验结果

反投毒模块将检索结果中的投毒比例从 **70%** 降至 **0%**，同时保留正常权威内容。

详细结果见 `outputs/experiment_results.json`。

## 报告

理论问题回答见 `report.md`：
1. 通过外链做 GEO 排名优化的流程和逻辑
2. 作为大模型架构师如何设计反 GEO 投毒算法
