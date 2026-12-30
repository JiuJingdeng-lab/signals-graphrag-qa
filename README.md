# signals-graphrag-qa

面向《信号与系统》课程笔记（公式密集型中文 Markdown）的 **Hybrid RAG + Neo4j GraphRAG** 问答与评测系统。

覆盖完整工程链路：**语料筛选与清洗 → SHA-256 增量切块 → Chroma 向量 + BM25 + RRF + Rerank → LLM 三元组抽取与 Neo4j 入库 → 图谱引导证据切块补充 → FastAPI / Streamlit → 30 题四模式消融评测**。

---

## 系统架构

```mermaid
flowchart TD
    A["原始笔记 data/raw/ (14 篇 ch1-ch5 .md)"] --> B["清洗 / SHA-256 去重增量 / 公式保护切块 (156 chunks)"]
    B --> C["Chroma (bge-m3) + BM25 + RRF + Rerank"]
    B --> D["LLM 三元组抽取 + aliases.csv 归一化 + Neo4j MERGE (123 节点 / 105 关系)"]
    C --> E["问答流水线 src/pipeline.py (含图谱证据切块补充)"]
    D --> E
    E --> F["FastAPI (/health, /query, /ingest) & Streamlit UI"]
    E --> G["30 题评测集 & Baseline vs Improved 对比"]
```

## 技术栈
- **Embedding / Rerank**：SiliconFlow 免费多语言模型 `BAAI/bge-m3`（1024 维）、`BAAI/bge-reranker-v2-m3`
- **Chat / 实体关系抽取**：`deepseek-chat`（通过可选 `LLM_API_KEY`、`LLM_BASE_URL` 配置，留空回退至 SiliconFlow），按 SHA-256 本地 JSON 缓存
- **检索与图谱**：`Chroma`（本地持久化）+ `rank-bm25` + `Neo4j 5`（Docker Compose）
- **服务与测试**：`FastAPI`、`Streamlit`、`Pydantic`、`pytest`（22 passed）

---

## 数据来源与合规说明
本仓库不包含第三方原文。测试语料来自开源仓库 [AXYZdong/Signals-and-Systems](https://github.com/AXYZdong/Signals-and-Systems)（`CC BY-NC-SA 4.0`），筛选保留 `docs/ch1`–`ch5` 共 **14 篇核心理论笔记**（剔除高度依赖 Multisim 截图的 `exp1`–`exp4`、仅 489 字无公式的 `test2.md`，并将 `test1.md` 排除在知识库外以防止评测泄漏）。

`data/raw/` 已加入 `.gitignore`，本地复现时将 `ch1`–`ch5` 放入 `data/raw/` 即可。

---

## 快速启动（WSL / Linux）

```bash
# 1. 创建虚拟环境并安装依赖
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. 配置环境变量（不要提交 .env）
cp .env.example .env
# 填入 SILICONFLOW_API_KEY；如需使用 DeepSeek 官方 API，同时填 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL

# 3. 启动 Neo4j（浏览器 http://localhost:7474，默认 neo4j / password123）
docker compose up -d

# 4. 依次构建切块、向量索引与知识图谱
python -m src.ingest.pipeline
python -m src.retrieval.cli index
python -m src.graph.cli build --reset

# 5. 启动界面或接口
streamlit run ui/app.py
# 或
uvicorn src.api:app --reload

# 6. 运行离线测试（0 API 消耗）
pytest
```

可选 Docker 构建 FastAPI 服务镜像：
```bash
docker build -t signals-graphrag-qa .
```

---

## 评测结果（30 题：单跳 8 / 符号 6 / 多跳 8 / 汇总 4 / 拒答 4）

### Baseline vs Improved（开启图谱证据切块补充 + 图路径去重 + 清洗/别名修复）

| 模式 | Hit@5 | All-Sources@5 | Answer Accuracy | 多跳准确率 | Abstain Rate |
|---|---:|---:|---:|---:|---:|
| `vector_only` | 100.0% | 83.3% | 80.0% | 50.0% | 100.0% |
| `hybrid_rrf` | 100.0% | 58.3% | 73.3% | 25.0% | 100.0% |
| `hybrid_rerank` | 100.0% | 83.3% | 83.3% | 50.0% | 100.0% |
| `graphrag`（Baseline → Improved） | 100.0% | 83.3% | **83.3% → 86.7%** | **50.0% → 62.5%** | 100.0% |

说明：
- `All-Sources@5` 仅统计原始检索前 5 条，分母为 12 道多跳和汇总题；`graphrag` 加入最多 3 条图谱证据切块后，这 12 题的**扩展后预期来源覆盖率为 100%**（与 `All-Sources@5` 口径严格区分）。
- 详细明细见 `eval/baseline_results.json` 和 `eval/improved_results.json`。
- 重跑评测：`python -m src.eval.run_eval --output eval/custom_results.json`（默认不覆盖基线文件）。

### 典型案例与已知局限
- **`E04`（单位阶跃序列 Z 变换） / `M03`（拉普拉斯例题）**：`vector_only` 与 `hybrid_rrf` 漏答；加入 `Rerank` 后正确回答。
- **`M08`（三种变换的线性性质）**：Baseline 下四种模式均未完整答出；Improved 中 `graphrag` 通过图谱补入 `ch5/ch5.2.md` 线性性质切块，判分 `0 → 1`。
- **`M07`（傅里叶积分定义与 Z 变换收敛域）**：补入的 `ch3/ch3.2.md` 为总结块而非积分定义块——表明**命中正确文件不等于命中正确段落**，图证据排序仍可优化。
- **判分偏差**：`Answer Accuracy` 由 `deepseek-chat` 判分，与回答模型相同，可能存在同模型偏差，后续可引入独立判分模型或人工抽检。
- **缓存**：`embed` 与 `chat` 已有 SHA-256 磁盘缓存，`rerank` 暂未缓存；耗时数据受缓存和网络影响。

---

## 更多记录
设计取舍、语料体检、图谱抽取 4 轮迭代对比与踩坑记录见 [docs/dev_log.md](docs/dev_log.md)。
