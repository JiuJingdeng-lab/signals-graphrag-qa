# 开发与实验日志（Dev Log）

> 记录本项目的关键设计决策、实测数据、迭代对比与踩坑记录。不包含任何密钥或隐私信息。

---

## 一、项目整体框架

```text
原始语料 (data/raw/, 只读)
  → 清洗 / 去重 / SHA-256 增量记账 / 公式保护切块 (src/ingest/)
  → 向量库 Chroma + BM25 + RRF + Rerank (src/retrieval/)
  → LLM 三元组抽取 + 别名归一化 + Neo4j MERGE (src/graph/)
  → [待建] Hybrid/GraphRAG 问答 + FastAPI + Streamlit
  → [待建] 评测数据集、消融对比表与 Bad Case 分析
```

模型职责拆分（成本与质量平衡）：
- **Embedding / Rerank**：SiliconFlow 免费多语言模型（`BAAI/bge-m3`，1024 维；`BAAI/bge-reranker-v2-m3`）
- **Chat / 三元组抽取**：支持通过 `LLM_API_KEY`、`LLM_BASE_URL` 单独配置 OpenAI 兼容接口（当前使用 DeepSeek 官方 API `deepseek-chat`）；留空时自动回退至 SiliconFlow。

---

## 二、第 1–2 关：语料筛选、清洗与切块

### 1. 语料来源与筛选决策
来源：[AXYZdong/Signals-and-Systems](https://github.com/AXYZdong/Signals-and-Systems)（中文 Markdown + LaTeX 公式，协议 `CC BY-NC-SA 4.0`）。原始语料共 20 篇教学 `.md` 文件（约 108 KB / 79,494 字符），`data/raw/` 加入 `.gitignore` 不入库。

按文字/公式密度与图片占比做了初筛：

| 分类 | 文件 | 去图字数 | 图片数 | `$` 数量 | 处理决策 |
|---|---|---:|---:|---:|---|
| 核心理论 | `ch1`–`ch5`（14 篇） | ~49,200 | 53（`ch3.1`/`ch4.3` 为 0） | 1,652 | **保留入库** |
| 测验 1 | `test1.md` | 2,173 | 2 | 106 | 排除（避免评测数据泄漏） |
| 仿真实验 | `exp1`–`exp4`（4 篇） | 11,442 | **43** | 212 | 排除（高度依赖 Multisim 截图） |
| 测验 2 | `test2.md` | 489 | 2 | 0 | 排除（正文过短、无公式） |

### 2. 原始噪音审计（20 篇全量扫描）
- 100 处 Markdown 图片外链（其中 99 处 alt 为 CSDN 默认占位词 `在这里插入图片描述`）
- 414 处 HTML 标签（如 `<strong>`）
- 316 处 `	` 制表符（部分混在 LaTeX 公式内）

抽样检查图片上下文后确认：部分图片是电路图、波形图或例题截图（并非无意义垃圾），但纯文本检索无法读取图片内容，因此 MVP 阶段选择剔除图片重灾区 `experiment/`，并对核心章节移除图片语法。

### 3. 切块流水线实测与全量校验
- 执行 `python -m src.ingest.pipeline`：处理 **14 个文件 → 156 个切块**，长度范围 `17 ~ 600` 字符，平均 **282.6 字符**。
- 幂等性验证：第二次重跑时 **14/14 文件均打印 `skipped (unchanged)`**。
- 对 `data/processed/chunks.jsonl` 全量复查（156 块）：
  - 残留图片语法：`0`
  - 残留 `	` 制表符：`0`
  - `$$...$$` 数量为奇数的切块：`0`（无块级公式被截断）
  - 数学不等式保护：审计正则曾误报 `ch3/ch3.3.md` 中的 `$0<a<1$`，复核确认清洗逻辑正确保留了公式不等号。
- 离线测试：`pytest` **5 passed**（含重复文件去重、内容变更返回 `stale_chunk_ids`、公式完整性、不误删 `<`/`>`）。

### 4. 待优化项（留作后续实验/修复）
- `ch4/ch4.1.md` 仍残留一对 `<center>...</center>`（清洗白名单未包含 `center`）。
- 156 块中有 10 块 `<40` 字符（如各章 `前言` 19–27 字），后续评测时观察是否干扰召回。

---

## 三、第 3 关：混合检索与重排（`src/retrieval/`）

- 实现 `Chroma` 持久化向量库（分批 `upsert`、按 `chunk_id` 删除）、中英文与公式混排分词的 `BM25`、以及 `reciprocal_rank_fusion(ranked_lists, k=60)`。
- 支持 3 种模式：`vector_only`、`hybrid_rrf`、`hybrid_rerank`。
- 实测验证：
  - 向量索引写入 **156 条**；再次运行 `index` 未触发新的 Embedding API 请求（依赖 SHA-256 磁盘缓存）。
  - 单元测试：`pytest` **8 passed**。
  - 查询 `"什么是收敛域？"`：`hybrid_rrf` 将 `ch5/ch5.1.md` 的「序列收敛域的几种情况」提升至第 2 名，同时保留 `ch4/ch4.1.md` 拉氏变换收敛域。
  - 查询 `"帕斯瓦尔等式"`（`hybrid_rrf`）：Top-1 为 `ch3/ch3.3.md`「二、能量谱」（score=`0.032787`，即 `1/61 + 1/61`），Top-2 跨语言命中 `ch3/ch3.1.md` 的 `Parseval等式`。
- **待优化项**：`SiliconFlowClient.rerank` 暂未接磁盘缓存，重复运行评测时会重复请求。

---

## 四、第 4 关：知识图谱抽取与 Neo4j 入库（`src/graph/`）

### 1. Schema 约束
- 节点标签：`Concept`、`Transform`、`Property`、`System`、`Formula`
- 关系类型：`DEPENDS_ON`、`SPECIAL_CASE_OF`、`HAS_PROPERTY`、`DETERMINES`、`CONTRASTS_WITH`
- 写入使用 Neo4j `MERGE`，节点按 `name` 唯一，关系保留 `sources` / `chunk_ids` 溯源属性。

### 2. 抽取效果 4 轮迭代记录

| 轮次 | 模型 | 样本范围 | Prompt / 规则调整 | 有效 / 过滤 | 关键问题与结论 |
|---|---|---|---|---:|---|
| V1 | `Qwen/Qwen2.5-7B-Instruct` | 3 块（`ch1`） | 初始宽松 Prompt | 14 / 0（21 节点 / 14 边） | **语义不合格**：14 条全为 `DEPENDS_ON`，句子碎片被抽为实体，误标 `Transform` |
| V2 | `Qwen/Qwen2.5-7B-Instruct` | 8 块（`ch1/3/4/5`） | 严格 Prompt + 1-triple few-shot + 后处理过滤 | 3 / 4（5 节点 / 3 边） | 噪音压住，但 **5/8 块返回空**，且仍有 1 条同义反复（`线性性质 DETERMINES 线性`） |
| V3 | `deepseek-chat` | 同 8 块 | 仅切换模型（控制变量） | 8 / 0（12 节点 / 8 边） | **0 空块、0 语义错误**；因 few-shot 每例仅 1 条，召回偏保守 |
| V4 | `deepseek-chat` | 8 块 → **全量 156 块** | 多关系 few-shot + 移除样本硬编码词，改为通用短语过滤 | 8 块: 13 / 0<br>全量: **131 / 12** | Neo4j `MERGE` 去重后：**125 节点 / 105 关系** |

注：V2 排查时直接读取本地 `cache/chat/` 验证（0 API 调用），确认过滤掉的 4 条（过长短语、单个符号 `F_b(s)`/`f(t)`、过泛词 `取值范围`）均属合理过滤，瓶颈确为 7B 模型在严格约束下交白卷。

### 3. 全量图谱统计（156 块，耗时 1m33s）
- 节点数：**125**，关系数：**105**（131 条有效三元组经 `MERGE` 合并 26 条跨切块重复边）
- 关系分布：`DEPENDS_ON` (42)、`CONTRASTS_WITH` (35)、`HAS_PROPERTY` (25)、`DETERMINES` (2)、`SPECIAL_CASE_OF` (1)
- 度数 Top-8 节点：`Laplace Transform (15)`、`Fourier Transform (12)`、`Fourier Series (6)`、`线性 (5)`、`Impulse Response (5)`、`Z-Transform (5)`、`卷积积分 (4)`、`周期信号 (4)`
- 2 跳子图查询已打通 `ch1`、`ch3.1`、`ch3.2`、`ch3.3`、`ch4.2`（例如 `Fourier Transform -> 线性 <- Laplace Transform`、`Fourier Transform -> 线性 <- LTI System`）。
- **待优化项**：`Parseval等式`（`ch3/ch3.1.md`）与 `帕斯瓦尔方程`（`ch3/ch3.3.md`）尚未在 `data/aliases.csv` 归并。

---

## 五、环境与工程踩坑记录

1. **WSL 多版本与 `venv`**：本机同时存在 `Ubuntu-22.04`（Python 3.10，无 Docker）和 `Ubuntu-24.04`（Python 3.12，已装 Docker）；迁移至 `24.04` 并安装 `python3-venv`。
2. **GitHub SSH 22 端口被代理拦截**：`git push` 在 22 端口 `Connection closed`；配置 `~/.ssh/config` 走 GitHub 官方 443 端口（`ssh.github.com:443`）恢复正常。
3. **Docker Hub CDN 超时**：`cloudfront.docker.com` 发生 `TLS handshake timeout`，可通过重试或配置镜像源解决。
4. **代码审查发现**：Codex 初期在 `extractor.py` 中硬编码了个别单样本过滤词，V4 已替换为通用规则；`README.md` 与 `pyproject.toml` 中的初始简介（MIT OCW 6.003）待第 6 关统一更新为实际语料说明。

---

## 六、快速回忆清单（面试前 10 分钟复盘）

1. 看本文件（`docs/dev_log.md`）复习所有决策与实验数字。
2. 关键代码文件：`src/ingest/clean.py`、`src/ingest/manifest.py`、`src/retrieval/retriever.py`、`src/graph/extractor.py`、`src/graph/store.py`。
3. 常用验证命令：
   ```bash
   source .venv/bin/activate
   pytest
   docker compose up -d
   python -m src.retrieval.cli query "帕斯瓦尔等式" --mode hybrid_rrf --top-k 3
   python -m src.graph.cli query "傅里叶变换 拉普拉斯变换" --hops 2
   ```
4. Neo4j Browser（`http://localhost:7474`）：
   ```cypher
   MATCH (n)-[r]->(m) RETURN n, r, m LIMIT 80
   ```

---

## 七、第 5 关：问答流水线、FastAPI 与 Streamlit UI

- 新增 `src/pipeline.py`（支持 `vector_only` / `hybrid_rrf` / `hybrid_rerank` / `graphrag`，Neo4j 不可用时记录警告并自动降级为仅检索）、`src/api.py`（`/health`、`/query`、`/ingest`）、`ui/app.py`、`tests/test_api.py`。
- 离线测试增至 **`16 passed`**。
- 实测问题“傅里叶变换、拉普拉斯变换和线性性质之间有什么关系？”：
  - `vector_only` 漏掉 `ch3/ch3.3.md` 傅里叶变换线性性质，老实拒答；
  - `graphrag` 通过图谱补充了 `FT -> 线性`、`LT -> 线性`、`FT <-> LT` 跨章节线索，同时发现当时未将边关联的原文切块拉回上下文，且存在重复路径。

---

## 八、第 6 关：30 题评测、图谱引导切块补充与最终收尾

### 1. 基线评测（`eval/baseline_results.json`，120 条，0 失败，`pytest` `18 passed`）
- `vector_only`: Hit@5 `100.0%` | All-Sources@5 `83.3%` | Answer Accuracy `80.0%`（多跳 `50.0%`）| Abstain `100.0%`
- `hybrid_rrf`: Hit@5 `100.0%` | All-Sources@5 `58.3%` | Answer Accuracy `73.3%`（多跳 `25.0%`）| Abstain `100.0%`
- `hybrid_rerank`: Hit@5 `100.0%` | All-Sources@5 `83.3%` | Answer Accuracy `83.3%`（多跳 `50.0%`，符号 `100.0%`）| Abstain `100.0%`
- `graphrag`: Hit@5 `100.0%` | All-Sources@5 `83.3%`（含图来源 `100.0%`）| Answer Accuracy `83.3%`（多跳 `50.0%`）| Abstain `100.0%`
- 结论：无权重 RRF 易被中文 BM25 噪音拖累，`Rerank` 显著拉回；Baseline `graphrag` 指对了来源但没把对应切块送给 LLM，导致准确率未提升。

### 2. 针对性修复与复测（`eval/improved_results.json`，`pytest` `22 passed`）
1. **图谱引导切块补充 + 路径去重**：`graphrag` 从关键词直接关联边中补充最多 3 个尚未引用的真实切块（`score=0.0` 仅作标识）。
2. **`<center>` 清洗修复**：`src/ingest/clean.py` 白名单加入 `center`，增量同步仅影响 `1` 个切块（`ch4/ch4.1.md`）。
3. **Parseval 实体消歧**：`data/aliases.csv` 新增 `Parseval Identity` 映射，命中已有 chat 缓存重建图谱（0 新 HTTP 请求），Neo4j 节点从 `125` 合并至 **`123`**（关系保持 `105`）。
4. **复测结果**：三个对照模式数字完全不变；`graphrag` Answer Accuracy **`83.3% → 86.7%`**，多跳题 **`50.0% → 62.5%`**，`M08` 由 `0 → 1`。
5. **剩余局限**：`M07` 补入的是 `ch3/ch3.2.md` 总结块而非积分定义块（图证据排序待优化）；同模型（`deepseek-chat`）判分偏差待人工复核或独立判分模型验证。
