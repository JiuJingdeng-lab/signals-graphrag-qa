# stem-formula-graphrag

面向公式密集型理工科课程（**Signals & Systems** / MIT OCW 6.003）的多源文档解析、知识图谱与混合检索（Hybrid RAG + GraphRAG）评测系统。

> **设计目标**：覆盖 AI 数据处理（解析/去重/增量更新/校验）、混合检索（向量 + BM25 + Rerank）、Neo4j 知识图谱（实体关系抽取/别名归一化/多跳查询）、量化评测与工程交付（FastAPI + Docker + 日志/重试 + pytest）。

## 技术栈
- **LLM / Embedding / Rerank**：SiliconFlow（`BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` 多语言免费向量/重排，按 SHA-256 本地缓存省额度）
- **文档解析**：`PyMuPDF`（基线） vs [MinerU](https://github.com/opendatalab/MinerU)（复杂公式/表格对比）
- **检索与图谱**：`Chroma`（本地持久化）+ `BM25` + `Neo4j 5`
- **服务与界面**：`FastAPI` + `Streamlit` + `Docker Compose`

## Day 1 快速启动（WSL）

```bash
# 1. 创建虚拟环境并安装依赖
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. 配置环境变量（填入硅基流动 API Key，不要提交 .env！）
cp .env.example .env

# 3. 启动 Neo4j（浏览器访问 http://localhost:7474）
docker compose up -d

# 4. 跑离线冒烟测试（0 API 消耗）
pytest
```

## 数据源（公开合规）
从 [MIT OCW 6.003 Lecture Notes](https://ocw.mit.edu/courses/6-003-signals-and-systems-fall-2011/pages/lecture-notes/) 下载核心 PDF 放入 `data/raw/`（建议先放 L1–L6、L8–L9、L14–L16、L21 共 12 份，调试期只放 1 份）。
`data/aliases.csv` 提供中英术语与缩写归一化映射，用于实体消歧。

## 开发路线图（Day 1–7）
- [x] Day 1：项目骨架、Docker Neo4j、SiliconFlow 缓存客户端、别名表、冒烟测试
- [ ] Day 2：`src/ingest/` 解析、清洗、SHA-256 去重与增量更新、切分 + `pytest`
- [ ] Day 3：`src/retrieval/` 向量 + BM25 + RRF + Rerank 混合检索与引用溯源
- [ ] Day 4：`src/graph/` LLM 三元组抽取（Pydantic JSON）+ 别名归一化 + Neo4j `MERGE` + 多跳查询
- [ ] Day 5：`src/api.py` FastAPI（`/ingest`、`/query`）+ `ui/app.py` Streamlit 模式切换演示
- [ ] Day 6：`eval/` 评测集（35~40 题）与消融实验表 + Bad Case 分析
- [ ] Day 7：补齐 `Dockerfile`、架构图、运行截图、`docs/dev_log.md`（Codex 调试记录）

## 评测对比表（Day 6 填入真实数据）

| 方案 | 单跳事实 Hit@5 | 公式/术语精准率 | 多跳关系准确率 | 全局汇总召回率 | 平均耗时 |
|---|---:|---:|---:|---:|---:|
| 纯向量 RAG | - | - | - | - | - |
| Hybrid + Rerank | - | - | - | - | - |
| Hybrid RAG + Neo4j GraphRAG | - | - | - | - | - |
