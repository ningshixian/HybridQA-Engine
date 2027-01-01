# HybridQA-Engine V2 Architecture & Benchmark Report (Phase 5 → Phase 8)

本文档记录 `HybridQA-Engine` 在 Phase 0～4 基线之上完成的 Phase 5～8 进阶落地内容、真实评测发现的工程缺陷修复，以及可复现的消融与并发压测数据。

## 1. 阶段交付总览

| 阶段 | 核心目标 | 关键模块与接口 |
| :--- | :--- | :--- |
| **Phase 5** | 分层基准数据集、消融实验矩阵与并发压测 | `scripts/generate_benchmark_data.py`、`data/cs_benchmark_corpus.json`（120 条 8 域 FAQ）、`eval/datasets/cs_benchmark_200.jsonl`（200 条 6 桶评测集）、`eval/run_ablation.py`、`eval/run_load_bench.py` |
| **Phase 6** | Span 级忠实度幻觉验真、分阶段 SSE 流式、推理服务解耦 | `generation/faithfulness.py`（`heuristic_nli` / `lettucedetect` / `llm_judge`）、`POST /v1/chat/stream`（`stage -> token -> final` + `override`）、`VectorProcessor` & `CrossEncoderReranker` 支持 `local` / `infinity` / `tei` + `docker-compose.yml` `inference` Profile |
| **Phase 7** | 版本化语义缓存、标准 MCP 协议面、可观测链路追踪 | `retrieval/semantic_cache.py`（`index_version + tenant + acl_groups + filters` 隔离 + 数字/限定词一致性校验）、`api/mcp_server.py` & `POST /mcp`（4 个标准 MCP 工具 + stdio 入口）、`core/tracing.py` & `GET /v1/admin/traces`（`X-Trace-Id` 响应头 + OpenInference span kind） |
| **Phase 8** | 检索前 ACL 隔离、量纲无关时间衰减、多范式检索扩展点 | `retrieval/filters.py`（`acl_filter` fail-closed + `time_decay_filter` 相对缩放）、`core/interfaces.py:ExternalRetriever`（支持按路由挂载 PageIndex / LightRAG / HippoRAG） |

## 2. 消融实验发现的真实缺陷与修复（面试高价值案例）

首轮运行 `eval/run_ablation.py` 时，暴露出 `hybrid_rrf` 召回率反而低于单路 `bm25_only` 与 `dense_only`：

- **修复前**：`bm25_only` Recall@5 = `0.7771`、`dense_only` = `0.7600`，而 `hybrid_rrf` 跌至 `0.7371`（`single_turn` 从 `1.0000` 跌到 `0.9143`）。
- **根因定位**：`retrieval/filters.py:priority_rule_filter` 原先直接对 `fused_score` 叠加固定常数 `(priority + source_boost) / 1000.0`。而 RRF 融合分数数量级只有 `1/(60+rank) ≈ 0.0164`，导致 `priority=100` 与 `legacy` 文档 `priority=60` 之间 `0.040` 的业务加分是 RRF 满分的 **2.4 倍**，把不相关高优先级文档顶到了精确匹配文档前面。
- **修复方案**：将 `priority_rule_filter` 与 Phase 8 新增的 `time_decay_filter` 统一改为**候选集量纲无关的相对比例缩放**（基于 `score_scale = max(abs(fused_score))` 按小比例叠加），确保业务优先级与时效衰减只做平局/近分微调，绝不淹没核心相关性。
- **修复后**：`hybrid_rrf` Recall@5 恢复至 `0.7714`（Recall@10 `0.7886`），`hybrid_rrf_rerank` Recall@10 升至 `0.7943`，叠加条件式改写后 Recall@5 飙升至 **`0.9143`**（Recall@10 **`0.9257`**）。

## 3. 可复现基准数据（真实模型 `degraded=false` + 降级基线对照）

### 3.1 真实模型六组消融（`BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3`，Apple Silicon MPS fp16，`degraded=false`）

通过 `scripts/local_infinity_server.py` 启动与 Infinity HTTP 协议完全兼容的独立 MPS 推理服务，以 `allow_hash_fallback=false` 严格 Fail-Fast 模式实测：

| Config | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | `multi_turn` MRR | `acronym` MRR | P50 (ms) | P95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25_only` | 0.7829 | 0.7943 | 0.7601 | 0.7684 | 0.0048 | 0.8478 | 0.575 | 0.799 |
| `dense_only` (`bge-m3`) | 0.8000 | 0.8057 | 0.7914 | 0.7950 | 0.0048 | 0.9833 | 26.762 | 159.644 |
| `hybrid_rrf` | 0.8057 | 0.8057 | 0.7795 | 0.7862 | 0.0071 | 0.9278 | 26.443 | 31.273 |
| `hybrid_rrf_rerank` | 0.8000 | 0.8057 | 0.7913 | 0.7948 | 0.0041 | 0.9833 | 94.189 | 166.653 |
| `hybrid_rrf_rerank_rewrite` | **0.9200** | **0.9200** | **0.9105** | **0.9129** | **0.6000** | **0.9833** | 99.928 | 195.958 |
| `hybrid_full_with_decay` | **0.9200** | **0.9200** | **0.9105** | **0.9129** | **0.6000** | **0.9833** | 99.198 | 122.729 |

关键提升（真实模型）：
- 相对纯 `bm25_only`：`Recall@5` **+13.71 pp**、`MRR@10` **+15.04 pp**、`NDCG@10` **+14.45 pp**；
- 相对纯 `dense_only`：`Recall@5` **+12.00 pp**、`MRR@10` **+11.91 pp**；
- `single_turn` MRR = **`1.0000`**、`glossary_acronym` MRR = **`0.9833`**、`hard_negative_paraphrase` MRR = **`0.9417`**；
- 多轮指代 `multi_turn_coref` MRR 由 **`0.0041` → `0.6000`**。

### 3.2 真实模型并发压测（40 req × concurrency 4，MPS fp16）

| Workload | Error Rate | Cache Hit Rate | QPS | P50 (ms) | P95 (ms) | P99 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `search_cold` | 0.0% | 0.0% | 11.22 | 344.194 | 381.748 | 435.116 |
| `search_warm`（精确缓存） | 0.0% | 82.5% | **69.66** | **0.877** | 288.825 | 323.810 |
| `chat_warm`（语义缓存） | 0.0% | **90.0%** | **18.55** | **177.932** | 505.443 | 540.093 |

> 精确缓存将 `search_warm` P50 从 `344.2ms` 压至 **`0.88ms`（392× 加速）**、吞吐提升 **6.2×**；语义缓存让 `chat_warm` 命中率从无语义缓存的 `0.0%` 升至 **`90.0%`**，跳过检索、重排与 LLM 生成，仅需一次向量编码。

### 3.3 真实模型端到端护栏与忠实度评测（`eval/run_e2e_eval.py`）

- `citation_consistency_rate`: **1.0**
- `faithfulness_pass_rate`: **1.0**
- `avg_faithfulness_score`: **1.0**
- `guardrail_compliance_rate`: **1.0**
- `forbidden_term_violations`: **0**
- `latency_p50_ms`: **133.462 ms** / `latency_p95_ms`: **362.738 ms**

### 3.4 附录：无 GPU 降级基线（CI 冒烟，`degraded=true`）

| Config | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | P50 (ms) | P95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25_only` | 0.7829 | 0.7943 | 0.7601 | 0.7684 | 0.561 | 0.737 |
| `dense_only` | 0.7657 | 0.7829 | 0.7345 | 0.7462 | 0.622 | 0.892 |
| `hybrid_rrf` | 0.7771 | 0.7943 | 0.7476 | 0.7590 | 0.737 | 0.971 |
| `hybrid_rrf_rerank` | 0.7771 | 0.8000 | 0.7540 | 0.7651 | 0.880 | 1.086 |
| `hybrid_rrf_rerank_rewrite` | 0.9143 | 0.9257 | 0.8675 | 0.8819 | 0.932 | 1.129 |
| `hybrid_full_with_decay` | 0.9143 | 0.9257 | 0.8675 | 0.8819 | 0.975 | 1.178 |

> 进程内 ASGI 降级基线压测（60 req × concurrency 6）：`search_cold` `762.07 QPS` / `P50 5.683ms`，`search_warm` `950.35 QPS` / `P50 1.713ms`（`90.0%` 命中），`chat_warm` `990.41 QPS` / `P50 2.745ms`（`90.0%` 命中）。

## 4. 架构权衡 ADR：为何不在 FAQ 热路径全量上 GraphRAG？

- **客服高频问答（80% 流量）**属于确定性短条目 FAQ、规则与时效条款查询，核心诉求是毫秒级延迟、强审计、ACL 零越权、低幻觉与一键灰度回滚。
- **长 PDF 制度手册 / 跨文档多跳推理**适合采用无向量树推理（如 PageIndex）或轻量实体图（如 LightRAG / HippoRAG）。
- **本系统选择克制的解耦设计**：主干保持高确定性 `HybridQA-Engine`，同时通过 `core/interfaces.py:ExternalRetriever` 在 `ServiceContainer` 暴露按路由插件化挂载点，做到既不牺牲热路径 SLA，又能无缝承接复杂多跳知识库。
