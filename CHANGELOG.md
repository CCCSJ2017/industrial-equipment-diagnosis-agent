# Changelog

## Unreleased

- Tool Calling 评测器新增单例外层超时、逐例 JSONL flush、进度文件、规划错误/超时/Agent 异常字段，并汇总模型选择步数与护栏补齐次数。
- CLI 新增 `--tool-calling-cases`、`--tool-calling-timeout`，并支持只运行 Tool Calling 评测的快速路径；在线规划请求限制 `max_tokens=1024`，避免慢生成长期占用评测。
- `glm-4-flash` 完成 12 例受控在线 Tool Calling 评测：覆盖率、参数正确率、执行成功率均为 100%，无超时、异常或规划回退；该结果包含安全护栏补齐工具，不等同于完全自主多步 Agent。
- 新增超时与逐例落盘测试，当前全量测试为 `47 passed, 1 skipped`。
- 全面校正数据来源说明：明确自建仿真范围仅包括知识语料、文本评测和 SIM 业务夹具；NASA Milling Wear 为公开实验测量派生特征，AI4I 为公开合成基准；同步更新 README、DATA_CARD、PUBLIC_DATA_SOURCES 和报告生成器。
- 提交 `7c36b8f` 推送后，GitHub Actions run [`52939877898`](https://github.com/CCCSJ2017/industrial-equipment-diagnosis-agent/actions/runs/52939877898) 的 `pytest` 与 `docker-smoke` 均通过。

## 2.1.0

- 将持久化向量检索接入 RAG 主链路：新增 `semantic` 检索模式、语义/词面/BM25 混合排序、元数据候选过滤和 `--vector-retrieval` / `VECTOR_RETRIEVAL_ENABLED` 开关；消融结果同时输出 `vector`、`semantic`、`lexical`、`bm25`、`hybrid`。
- 新增 12 例 Tool Calling 评测集、`tool_evaluation.py` 评测器和 `--tool-calling-eval` / `--tool-calling-eval-online` CLI；统计必需工具覆盖、参数正确、执行成功、规划回退、延迟和 token。当前离线结果只代表确定性白名单编排，真实模型指标必须带 Key 在线运行。
- 新增 `human_handoffs` 持久化人工接管表、`GET /handoffs`、`GET /handoffs/{id}`、`POST /handoffs/{id}/resolve`，支持工具失败/冲突/未知报警生成待审批任务，以及拒绝终止或批准后不带重复用户消息恢复执行。
- 新增语义检索、失败恢复、审批 API 和 Tool Calling 评测测试；本地测试为 46 passed、1 skipped。

## 2.0.0

- 将数据访问层升级为 SQLAlchemy，支持默认 SQLite 以及通过 `DATABASE_URL` 连接 PostgreSQL/MySQL。
- 新增 Redis 缓存适配和无外部服务时的进程内 TTL 缓存回退。
- 新增 NASA Milling Wear 公开铣削实验数据特征 CSV、来源说明、ETL 同步和 `/public/milling-wear` 查询接口；真实测量值与派生阈值标签分开记录。
- 新增持久化向量索引：PostgreSQL 可使用 pgvector，SQLite/MySQL 使用可移植向量存储；默认离线字符 N-gram 向量，也支持 OpenAI/智谱兼容 Embedding 接口。
- 新增 LangChain `StructuredTool` 适配层和可选 LangChain Chat Model 构造器，工具执行仍复用本地白名单、校验、超时和错误处理。
- 新增 MCP stdio Server，将四个受控诊断工具暴露给 MCP 客户端。
- 新增 `agent_runs` 与 `tool_call_audit` 审计表，记录 Agent 运行状态、工具来源、脱敏参数、结果摘要、耗时和错误类型。
- 新增 `docker-compose.yml`，可启动 PostgreSQL/pgvector、Redis 和可选 MySQL Profile。
- 新增 SQL/缓存/向量检索/LangChain/MCP/审计/公开数据同步测试；默认离线测试为 42 passed、1 skipped。

## 1.0.0

- 提供设备知识库、中文分块、元数据过滤、TF-IDF/BM25/混合检索、证据引用和黄金证据评测。
- 提供报警码映射、规则诊断、冲突检测、未知问题拒答、安全提示和规则基线回答。
- 提供可选智谱 Chat Completions 生成、引用校验、格式校验、安全校验和规则基线降级。
- 提供白名单诊断 Agent、工具超时、参数校验、工具 trace、失败分类和人工确认状态。
- 提供 FastAPI `/health`、`/diagnose`、`/agent/diagnose`、`/metrics`、请求 ID、统一错误和自动化测试。
- 提供 SQLite 设备状态、报警、工单、会话和消息持久化，以及多轮追问改写。
- 提供受控 function-calling schema、模型规划适配、非法工具拒绝和确定性规划回退。
- 提供回归集、Holdout、OOD、黄金证据、延迟、token、在线模型行为评测和 Docker/CI 交付。
