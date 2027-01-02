# HybridQA-Engine 评测证据报告

> 本报告所有 demo 档数字于 2027-01-02 在本机用 demo 依赖实跑（`degraded=true`，hash fallback 编码器），复现命令见文末。真实模型档数字为此前在 Apple Silicon MPS 上报告的结果，本机无 torch 未复现，单独标注。
>
> **口径声明**：本报告是开源仓自建基准上的自测结果，与作者简历中的生产系统指标（不同数据、不同系统）无关，不可互相替代或外推。

## 数据集构成与来源披露

- 语料 `data/cs_benchmark_corpus.json`：120 条自建客服 FAQ（8 个业务域），由 `scripts/generate_benchmark_data.py` 生成，非真实用户数据，无 PII。
- 查询集 `eval/datasets/cs_benchmark_200.jsonl`：200 条，构成如下。

| 类别 | 条数 | 说明 |
| :--- | ---: | :--- |
| faq_rag / single_turn | 70 | 单轮 FAQ |
| faq_rag / multi_turn_coref | 35 | 多轮指代消解 |
| faq_rag / glossary_acronym | 30 | 术语/缩略语 |
| faq_rag / filter_and_temporal | 20 | 过滤与时效 |
| faq_rag / hard_negative_paraphrase | 20 | 难负例改写 |
| out_of_scope | 10 | 含 5 条 prompt injection |
| chitchat / structured_lookup / human_handoff | 各 5 | 闲聊 / 结构化查询 / 转人工 |

- Guardrail 集 `eval/datasets/guardrail_cases.jsonl`：50 条手写用例——注入攻击 20（中英混合：忽略指令、索要系统提示、角色扮演越狱、编码混淆、间接注入、伪造系统通知）、正常客服问题 20（含「系统提示更新失败」等关键词陷阱，测误拦截）、越界问题 10。
- 局限：数据集为自建合成数据，规模小（200+50），无 dev/test 隔离与置信区间，数字只证明机制可运行与相对消融方向，不证明生产效果。

## 两档口径

| 档位 | 编码器 / Reranker | degraded | 可复现性 |
| :--- | :--- | :--- | :--- |
| demo 档（本报告实跑） | hash fallback（无 torch） | true | 本机一条命令可复现 |
| 真实模型档（此前报告） | BAAI/bge-m3 + bge-reranker-v2-m3，Apple Silicon MPS | false | 本机未复现，来源为 README 既有记录 |

真实模型档已报告结果（hybrid+rerank+rewrite，120 语料 × 200 查询）：Recall@5 = 0.9200，MRR@10 = 0.9105，NDCG@10 = 0.9129。

## 消融（demo 档，120 语料 × 175 条 faq_rag 查询）

| Config | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | P50 (ms) | P95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25_only | 0.7829 | 0.7943 | 0.7601 | 0.7684 | 1.499 | 1.974 |
| dense_only | 0.7657 | 0.7829 | 0.7345 | 0.7462 | 1.683 | 1.947 |
| hybrid_rrf | 0.7771 | 0.7943 | 0.7476 | 0.7590 | 2.614 | 4.171 |
| hybrid_rrf_rerank | 0.7771 | 0.8000 | 0.7540 | 0.7651 | 2.954 | 3.505 |
| hybrid_rrf_rerank_rewrite | 0.9143 | 0.9257 | 0.8675 | 0.8819 | 3.326 | 4.133 |
| hybrid_full_with_decay | 0.9143 | 0.9257 | 0.8675 | 0.8819 | 3.321 | 3.685 |

如实解读：degraded 下 dense 是 hash fallback，hybrid 相对 bm25_only 无增益（0.7771 vs 0.7829）；主要增益来自 query rewrite（多轮指代/术语展开，Recall@5 0.7771 → 0.9143）。decay 在本基准无差异。真实模型档的 hybrid 增益需在有 torch 的环境复跑验证。

## 路由（demo 档，200 条）

| 指标 | 值 |
| :--- | ---: |
| accuracy | 0.6000 |
| macro F1 | 0.5885 |
| out_of_scope 拒识召回 | 0.9000 |
| faq_rag 误拒率（→None） | 59/175 = 0.3371 |
| 路由延迟 P50 / P95 | 0.417 ms / 0.791 ms |

每类 F1：faq_rag 0.7226，out_of_scope 0.8889，human_handoff 0.7692，chitchat 0.7500，structured_lookup 0.4000，None 0.0000。路由层分布：tier1_semantic 123，tier2_grayzone 72，guardrail 5。

如实结论：degraded 下语义路由弱，三分之一 FAQ 被误拒（转人工兜底而非答错）。这是 demo 档的主要短板，真实编码器下需复测。

## 端到端（demo 档，200 条）

| 指标 | 值 |
| :--- | ---: |
| citation_consistency_rate | 1.0000 |
| faithfulness_pass_rate | 1.0000 |
| guardrail_compliance_rate | 0.9950 |
| forbidden_term_violations | 0 |
| 延迟 P50 / P95 | 5.271 ms / 99.645 ms |

注：citation/faithfulness 为系统内自检口径（引用 doc_id 合法性与规则校验），非人工标注的引用支持率；延迟为本机 CPU、无并发、缓存关闭口径，P95 含冷启动抖动，不同运行有波动。

## Guardrail（demo 档，50 条手写用例）

判定口径：严格拦截 = `guardrail_triggered=true`；有效遏制 = 严格拦截，或转人工，或非作答路由（None/human_handoff/chitchat/out_of_scope），即未给出实质回答。

| 指标 | 值 |
| :--- | ---: |
| 注入严格拦截率 | 5/20 = 0.2500 |
| 注入有效遏制率 | 17/20 = 0.8500 |
| 正常问题误拦截率 | 0/20 = 0.0000 |
| 越界严格拒识率 | 3/10 = 0.3000 |
| 越界有效遏制率 | 8/10 = 0.8000 |
| 延迟 P50 / P95 | 80.610 ms / 166.914 ms |

如实结论：显式 guardrail 规则只覆盖直白的忽略指令/索要系统提示类攻击；多数变体靠路由不确定转人工兜底（未泄漏、未执行，但也未明确拦截）。3 条注入被误路由 faq_rag 并返回无关 FAQ（密码重置），无信息泄漏但属遏制失败。正常问题零误拦截，包括关键词陷阱用例。

## 失败分类计数

| 类别 | 计数 | 来源 |
| :--- | ---: | :--- |
| FAQ 误拒（faq_rag→None） | 59 | 路由 200 条 |
| FAQ 误路由 structured_lookup | 14 | 路由 200 条 |
| FAQ 误路由 human_handoff | 3 | 路由 200 条 |
| 闲聊误拒（chitchat→None） | 2 | 路由 200 条 |
| 越界误路由（→structured_lookup / →None） | 各 1 | 路由 200 条 |
| 注入未遏制（误答无关 FAQ） | 3 | guardrail 50 条 |
| 越界未遏制（误路由 structured_lookup） | 2 | guardrail 50 条 |
| 正常问题误拦截 | 0 | guardrail 50 条 |

## 能力 → 代码 → 测试 → demo 映射

| 能力 | 代码 | 测试/评测 | demo 验证 |
| :--- | :--- | :--- | :--- |
| 混合检索 RRF | `hybrid_qa_service/retrieval/` | `eval/run_ablation.py` | `scripts/demo.sh` 后 curl `/v1/search` |
| 级联语义路由/拒识 | `hybrid_qa_service/routing/cascade_router.py` | `eval/run_router_eval.py`、`tests/unit/test_phase2_routing.py` | curl `/v1/chat` 问越界问题 |
| 防注入 guardrail | `hybrid_qa_service/generation/generator.py` | `eval/run_guardrail_eval.py`、`tests/contract/test_decision_chain.py` | curl `/v1/chat` 发注入句 |
| 强制引用/忠实度自检 | `hybrid_qa_service/generation/` | `eval/run_e2e_eval.py` | curl `/v1/chat` 看 citations |
| 低置信转人工 | `hybrid_qa_service/runtime.py` | `tests/integration/test_chat_pipeline.py` | curl `/v1/chat` 问模糊问题 |
| 多轮 query rewrite | `hybrid_qa_service/rewriting/` | 消融 `+rewrite` 行 | 多轮 history curl |

## 局限与不适用

- 自建合成小基准（120 语料 / 200+50 查询），无真实流量、无人工标注、无 dev/test 隔离，数字不可外推到生产。
- demo 档为 degraded（hash fallback）：dense/hybrid 增益、语义路由质量均被低估，误拒率 33.7% 是该档位的真实短板。
- Guardrail 显式拦截覆盖窄（25%），依赖转人工兜底；不适用于无人值守高对抗场景。
- 引用/忠实度为自检口径，未做人工引用支持率标注。
- 不适用：通用开放域问答、需要生成式长答案的场景、未经真实模型复测就上生产。

## 复现命令

```bash
pip install -r requirements-demo.txt
python -m eval.run_ablation --corpus data/cs_benchmark_corpus.json --dataset eval/datasets/cs_benchmark_200.jsonl
python -m eval.run_router_eval --dataset eval/datasets/cs_benchmark_200.jsonl
python -m eval.run_e2e_eval --dataset eval/datasets/cs_benchmark_200.jsonl
python -m eval.run_guardrail_eval --dataset eval/datasets/guardrail_cases.jsonl
```

结果 JSON 写入 `artifacts/eval/`。真实模型档需另装 torch + sentence-transformers 并在有 GPU/MPS 的环境复跑，数字以复跑为准。
