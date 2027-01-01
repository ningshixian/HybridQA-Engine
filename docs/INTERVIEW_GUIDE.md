# HybridQA-Engine 简历亮点与高频面试深挖指南

> 定位说明：面向 **AI 应用工程师 / RAG 工程师 / Agent 后端工程师** 岗位。所有指标均来自本仓库可复现脚本，绝不夸大为“全自动替代人工”或“全量 GraphRAG”。

---

## 一、简历项目描述模板（可直接复制裁剪）

**HybridQA-Engine｜企业级混合检索与可控客服问答引擎（独立微服务 + 上层 Agent 编排）**
- **技术栈**：Python / FastAPI / FAISS (MRL + SQ8/PQ) / `bm25s` / `BAAI/bge-m3` / `bge-reranker-v2-m3` / Redis / PostgreSQL / Kafka / OpenTelemetry / MCP
- **核心架构**：
  1. 负责双层解耦设计：底层独立可控 RAG 引擎（`HybridQA-Engine`）通过 REST + 标准 **MCP JSON-RPC 2.0**（4 工具 + stdio）赋能上层多专家客服编排（`Intelligent_Customer_Agent`），远端不可达时自动回退本地检索。
  2. 构建 `conversation -> cascade routing -> conditional rewriting -> hybrid recall -> rerank -> isolated generation -> faithfulness verification` 全链路：Tier 1 概率校准混合路由毫秒级分流与 `None` 拒识；清晰单轮问句走 **Skip Gate**，多轮指代/黑话缩写/多子问走改写与 RRF 融合。
  3. 落地生产级可靠性与安全护栏：无 `pickle` + SHA-256 原子快照、`shadow_version` 双索引灰度与一键回滚；`<untrusted_context>` 防间接提示词注入；**边界安全的 Span 级数字/承诺忠实度验真**与 SSE 分阶段流式 `override` 纠偏；检索前 fail-closed ACL 隔离与量纲无关时间衰减。
  4. **推理与性能**：将 Embedding / Reranker 解耦为远程 Infinity/TEI 协议服务；实现版本化语义答案缓存（绑定 `index_version + tenant + acl_groups`，内置数字与限定词一致性防误命中校验），并发压测缓存命中率达 `90.0%`（`chat_warm` 从无语义缓存 `0%` 提升至 `90%`）。
  5. **量化结果**：搭建 8 域 120 条 FAQ 语料 + 6 桶 200 条分层评测集，在本地 Apple Silicon MPS 真实 `BAAI/bge-m3` + `bge-reranker-v2-m3`（`degraded=false`）下完成 6 组消融：**`Recall@5` 从 `0.7829`（BM25）/ `0.8000`（Dense）提升至 `0.9200`（+13.71pp / +12.00pp）**，**`MRR@10` 从 `0.7601` 提升至 `0.9105`（+15.04pp）**，多轮指代 MRR 从 **`0.0041` → `0.6000`**；精确缓存使 `search_warm` P50 延迟降 **392×**（`344.2ms → 0.88ms`），语义缓存让 `chat_warm` 命中率从 `0%` 升至 **`90.0%`**。

---

## 二、10 道高频深挖面试题与高分答法

### Q1：为什么用 Weighted RRF 而不是线性加权？你在消融实验里踩过什么坑？
- **答法要点**：BM25 分数无上界而余弦相似度有界（[-1, 1]），直接线性相加会被异常大 BM25 分主导；Weighted RRF（`k=60`）只依赖各路**排名**，天然免疫量纲失配。
- **真实加分坑**：我们在 200 条分层消融里发现修复前 `hybrid_rrf` Recall@5 反而低于单路（`0.7371` vs BM25 `0.7771`）。排查发现 `priority_rule_filter` 加了固定常数 `0.040`，而单路 RRF 满分仅 `~0.0164`，高优先级无关文档把低优先级精确匹配文档顶掉了。改成**基于批次 `score_scale` 的相对比例缩放**后，规则既能打破平局又不淹没核心相关性。

### Q2：语义缓存怎么防误命中（如“7天退款”vs“超过7天怎么退款”）和版本脏读？
- **答法要点**：
  1. **准入闸门**：仅对无历史单轮、非动态订单号（正则过滤 `ORD-`/`SF-`/长数字串）、`faq_rag` 高/中置信度回答生效；
  2. **命名空间隔离**：键包含 `index_version + tenant + sorted(acl_groups) + filters + route_name`，重建/切换索引时立即 `invalidate_version(old_version)`；
  3. **数字与限定词一致性校验**：即使两句余弦相似度达 `0.99`，只要数字集合或否定/边界词（`超过`/`未`/`不`/`免费`/`vip` 等）不一致，强制判 Miss，杜绝张冠李戴。

### Q3：如果 LLM 带着正确的引用编号 `[1]` 编造了数字（把“7天”写成“15天”），你怎么拦？
- **答法要点**：仅校验 `doc_id` 存在性远远不够。我们在 `generation/faithfulness.py` 做了可插拔 Span/Claim 级忠实度验真（支持 `heuristic_nli` / `lettucedetect` / `llm_judge`）：拆分句段、剥离引用标记、提取数字+单位和绝对承诺词做**边界安全正则比对**（防止 `"500度"` 子串误命中 `"1500度"`，并处理中文紧邻数字如 `"3个工作日"`）。一旦判定不支持，LLM 模式下带冲突片段**自动纠偏重写一次**，仍失败则拦截并置 `escalated=true` 转人工。

### Q4：为什么要把 Embedding / Reranker 从 FastAPI 业务进程里解耦出来？
- **答法要点**：业务进程多 Worker 扩容时会重复加载数 GB PyTorch 权重导致 OOM，且 CPU/GPU 资源无法独立弹性扩缩容；同时单请求推理无法充分利用连续批处理（Continuous Batching）。我们把 `VectorProcessor` 和 `CrossEncoderReranker` 抽象出 `local` / `infinity` / `tei` 三种后端，内部 HTTP 调用统一 `trust_env=False`，业务镜像保持轻量无 Torch 依赖。

### Q5：SSE 流式输出中途断流或事后验真发现违规怎么处理？
- **答法要点**：`POST /v1/chat/stream` 采用三段式事件流 `stage -> token* -> final`。首帧立刻推路由/改写/召回耗时缓解等待焦虑；流式期间逐 token 输出压低感知 TTFT；一旦中途异常（`stream_failed`）或后验输出护栏/忠实度校验失败，尾帧 `final` 会下发完整的安全接地回答并携带 `override: true`，前端用权威版本覆盖半截输出，同时补齐完整审计与 `X-Trace-Id`。

### Q6：为什么要暴露标准 MCP Server，而不只留 HTTP REST 接口？
- **答法要点**：REST 适合微服务间固定契约调用；**MCP（Model Context Protocol）** 是主流 Agent 客户端/宿主的标准工具发现与调用协议。我们在 `api/mcp_server.py` 用极简 JSON-RPC 2.0 适配层（零侵入内核，支持 `POST /mcp` 和 `stdio`）暴露 `hybrid_search`、`guarded_chat`、`route_query`、`index_status` 四个工具，同时校验 `acl_groups` 等参数，让同一引擎既服务业务后端又即插即用融入 Agent 生态。

### Q7：多租户、多角色知识库（公开 / VIP / 内部坐席）怎么防越权泄露？
- **答法要点**：坚持 **Fail-Closed + Pre-Filtering** 原则：
  1. 检索层 `_finalize_hits` 在**重排和进 LLM 上下文之前**执行 `acl_filter`；无匹配权限组的受限文档直接丢弃，连外部 `ExternalRetriever` 返回结果也不例外；
  2. 两级缓存（精确缓存 `QueryCache` 与语义缓存 `SemanticAnswerCache`）的 key/命名空间均纳入规范化后的 `acl_groups`，杜绝高权限用户的回答串读给普通用户。

### Q8：为什么不在客服 FAQ 热路径全量上 GraphRAG？什么时候用树索引/图谱？
- **答法要点**：客服 80% 高频流量是确定性短条目 FAQ、规则与时效条款，核心 SLA 是低延迟、低幻觉、强审计和快速回滚。全量 GraphRAG 建图成本与多跳检索延迟在 FAQ 上得不偿失。我们用克制的解耦方案：主干保持 `HybridQA-Engine`，通过 `core/interfaces.py:ExternalRetriever` 在 `ServiceContainer` 暴露按路由挂载点——长 PDF 制度手册可分流给 PageIndex 类树索引，跨文档多跳关系可分流给 LightRAG / HippoRAG。

### Q9：离线评测集怎么分桶？微调为什么坚持“先 Reranker 后 Embedding + MRL”？
- **答法要点**：只测单轮同义问法容易自嗨。我们把 200 条黄金评测集拆为 6 个桶：`single_turn`、`multi_turn_coref`、`glossary_acronym`、`filter_and_temporal`、`guardrail_oos_handoff`、`hard_negative_paraphrase`。微调策略上，Cross-Encoder 参数更小、不需重刷全量向量索引即可直接拉升 Top-1/NDCG，ROI 最高；Embedding 微调搭配 **Matryoshka（MRL）** 截断则用于长期压降召回漏斗与索引内存。

### Q10：线上突然出现召回退化，怎么快速定位和止血？
- **答法要点**：四步闭环：
  1. 先查 `/health` 看是否触发模型/验真器显式降级（`degraded=true` 及原因）；
  2. 用响应头 `X-Trace-Id` 在 `GET /v1/admin/traces`（或对接的 Langfuse/Phoenix OTel）查子 Span 耗时、路由结果、改写跳过率、命中数与忠实度分；
  3. 对比 `shadow_version` 影子索引重合度日志判断是否是新索引/新权重退化；
  4. 立即调用 `POST /v1/admin/index/switch` 原子回滚到上一版 SHA-256 校验快照，同时自动清空旧版本语义缓存，再将坏 Case 沉淀进分层评测集形成闭环。

---

## 三、3 个 STAR 工程复盘故事

1. **RRF 量纲失配淹没精确匹配**：`ablation` 发现 `hybrid_rrf` 低于单路 → 定位 `priority_rule_filter` 固定 `+0.040` vs RRF `0.0164` → 改用 `score_scale` 相对缩放（同步保护 `time_decay_filter`）→ 真实 `bge-m3` 消融中 `hybrid_rrf` 反超单路，`hybrid_rrf_rerank_rewrite` 达 `Recall@5=0.9200`、`MRR@10=0.9105`。
2. **数字忠实度边界误放行漏洞**：代码审查发现 `marker not in ctx_norm` 会把 `"500度"` 当作 `"1500度"` 子串放行，且中文紧邻数字漏检 → 改为边界安全正则 `_marker_in_context` + `_ANY_NUM_RE` 并补齐单测。
3. **语义缓存并发重复写入 & 误命中防护**：审查加压测发现纯精确哈希下 `chat_warm` 命中率 `0%` → 落地版本化语义缓存 + 原地去重 + 数字/否定词一致性校验，压测命中率升至 `90.0%` 且零误串读。
