# Changelog

## Unreleased

- 评测证据报告：可复现评测、基线消融与失败案例分类（见 `docs/EVALUATION.md`）
- Guardrail 用例集：拒识校准与防注入回归用例并入评测
- README 英文摘要；新增 `docker-compose.slim.yml` 零中间件精简部署档

## v0.1.0 - 2027-01-02

可跑基线（Pre-release），非正式宣传版。

- 一条命令零中间件 demo：`bash scripts/demo.sh`（SQLite + 内存事件总线 + demo 数据冷启动自举）
- 五条决策链契约测试：健康检查、同义改写命中、正常问答带引用、超范围不进 FAQ 路由、注入被拦截
- CI 双 job：单元测试 + demo 依赖冒烟
- README 改为 demo 优先，含决策链示例、降级说明与「局限与不适用场景」
- Apache-2.0 LICENSE、CONTRIBUTING、Issue 模板
