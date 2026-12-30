# Codex 分天协作 Prompt（不要一次性让它写完整个仓库！）

每完成一天就跑一遍 `pytest` 并手动验证输出，把抓到的 Bug / 踩坑记到 `docs/dev_log.md`（面试加分项）。

---

## Day 2：`src/ingest/`（解析、去重、增量更新、切分）
> 阅读 `src/config.py` 和 `README.md`。请在 `src/ingest/` 下实现模块化的数据入库流水线：
> 1. 支持读取 `data/raw/` 下的 `.pdf`（用 PyMuPDF 提取文本并保留 `page` 页码）和 `.md`/`.txt`；
> 2. 计算每个文件的 SHA-256 hash，并在 `storage/manifest.json` 记录已入库文件的 hash 与对应 `chunk_ids`；未变化文件直接跳过并打 INFO 日志，文件修改后需先返回待删除的旧 `chunk_ids` 再重新切分；
> 3. 支持按内容 hash 去重（跳过重复文档）；
> 4. 切分时尽量按标题/空行并带 overlap，每个 chunk 输出 Pydantic 模型：`chunk_id`, `doc_id`, `source`, `page`, `text`, `file_hash`；
> 5. 补 3~4 条 `pytest` 测试（覆盖重复文件跳过、内容变更触发增量更新、空文本过滤）。不要调用任何 LLM API。

## Day 3：`src/retrieval/`（向量 + BM25 + RRF + Rerank）
> 阅读 `src/llm_client.py` 和 Day 2 的 `src/ingest/`。请实现 `src/retrieval/`：
> 1. 使用 `chromadb.PersistentClient(path=settings.chroma_dir)` 存储 chunk 向量（调用 `SiliconFlowClient.embed`）；支持按 `chunk_ids` 删除旧向量以配合增量更新；
> 2. 使用 `rank_bm25` 构建内存 BM25 索引（注意中英文混排分词不要太简陋）；
> 3. 实现 `vector_only`、`hybrid_rrf`（RRF 融合向量 + BM25）和 `hybrid_rerank`（调用 `SiliconFlowClient.rerank`）三种检索模式；
> 4. 返回结果必须包含 `source`、`page`、`score`、`text` 方便引用溯源；
> 5. 为 RRF 融合逻辑写 `pytest` 单元测试。

## Day 4：`src/graph/`（实体关系抽取 + 别名归一化 + Neo4j GraphRAG）
> 阅读 `data/aliases.csv`、`src/config.py` 和 `src/llm_client.py`。请实现 `src/graph/`：
> 1. 定义 Pydantic Schema：节点标签限 `Concept`、`Transform`、`Property`、`System`、`Formula`；关系类型限 `DEPENDS_ON`、`SPECIAL_CASE_OF`、`HAS_PROPERTY`、`DETERMINES`、`CONTRASTS_WITH`；
> 2. 加载 `data/aliases.csv` 做实体名归一化（不区分大小写，映射到 `canonical`），同时记录抽取时对非法 JSON / 越界标签的过滤日志；
> 3. 用 `SiliconFlowClient.chat(..., json_mode=True)` 抽取三元组（利用已有 disk cache，确保重跑 0 额外消耗）；
> 4. 用 Neo4j Python Driver 写入图谱，**必须使用 `MERGE` 防止重复节点和重复边**；
> 5. 实现给定问题关键词/实体的 1~2 跳子图查询函数，格式化为可读的引用路径字符串；
> 6. 为别名归一化与非法三元组过滤写 `pytest` 测试。
