# 工业设备知识库与故障辅助诊断系统

这是一个可运行的工业设备知识库与可解释故障辅助诊断项目，面向设备运维与工业 AI 应用实习展示。项目覆盖知识文档入库、中文文本分块、词面/混合检索与可选向量索引、报警码映射、规则推理、冲突检测、风险提示、证据引用、未知输入拒答、独立 holdout 评测、黄金证据评测、公开 AI4I 与 NASA Milling Wear 数据、可选智谱模型生成、SQLAlchemy/SQLite/PostgreSQL/MySQL、Redis 缓存、多轮会话、MCP/LangChain 适配、受约束 function calling、白名单工具编排、审计、失败恢复/人工审批续跑、FastAPI/Docker Compose 交付和可复现模型/Tool Calling 评测。

项目数据按来源分开管理：

| 数据类别 | 具体内容 | 来源与口径 |
|---|---|---|
| 工业知识语料与文本评测 | 设备文档、故障规则、报警映射、回归/Holdout/OOD/黄金证据/Tool Calling 案例 | **自建脱敏演示数据或人工标注回归数据**，用于展示知识库、RAG、规则推理和 Agent 评测链路，不代表任何真实工厂、品牌或机床型号的维修手册 |
| NASA 铣削磨损数据 | `data/public/nasa_milling_wear_features.csv`，167 条走刀记录、VB 磨损测量和传感器统计特征 | NASA/UC Berkeley BEST Lab 公开铣削实验的**派生特征数据**；`VB` 为实验测量值，`VB >= 0.34 mm` 预警阈值是本项目自定义规则 |
| AI4I 预测性维护基准 | `data/public/ai4i2020.csv`，10,000 行、14 列 | UCI 公开的 **AI4I 2020 合成预测性维护数据集**，用于传感器失败风险模型基准，不是真实工厂采集记录 |
| 演示业务夹具与运行时数据 | `SIM-CNC-*`、`ALM-*`、`WO-SIM-*`、会话、审计、审批和数据库记录 | 可复现测试夹具或系统运行时生成数据；不代表真实 MES、PLC、SCADA、工单或用户流量 |

因此，“仿真/自建数据”只适用于知识语料、文本案例和业务夹具；NASA 是公开实验测量的派生数据，AI4I 是公开合成基准。详见 [`DATA_CARD.md`](DATA_CARD.md) 和 [`PUBLIC_DATA_SOURCES.md`](PUBLIC_DATA_SOURCES.md)。

## 项目能力

- 将设备手册、点检标准、报警代码和维修记录整理成带元数据的知识库
- 按章节和语义边界切分文档，并保留文档、章节和版本来源
- 使用中文字符级 TF-IDF、加权词面和 BM25 构成混合检索
- 支持设备、子系统、文档类型和版本过滤
- 根据症状、报警、子系统和风险信号生成候选故障
- 将已知报警代码映射到对应子系统，避免仅凭字符相似度误判
- 对报警码与描述子系统冲突的输入拒答并要求核对
- 对证据不足、未知报警和无关问题拒答
- 输出原因、检查顺序、处置动作、停机条件和需要补充的信息
- 初步判断、检查顺序和处置动作关联知识库片段
- 生成带证据片段和安全约束的 system/user 消息，支持从环境变量读取智谱配置并调用 Chat Completions
- 模型只负责基于本地检索、规则和安全状态组织回答；引用缺失、格式不合规或出现未否定的危险继续运行建议时降级到规则基线
- 提供固定白名单工具编排器：报警码查询、知识检索、设备状态查询、维修工单历史查询；记录参数、结果摘要、耗时、错误类型、引用 ID、运行 ID 和人工接管状态
- 数据层使用 SQLAlchemy，默认 SQLite，可通过 `DATABASE_URL` 切换 PostgreSQL/MySQL；参数化查询设备、报警事件、工单、会话、消息、Agent 运行和工具审计记录
- 提供 Redis 缓存适配；未配置 `REDIS_URL` 时使用进程内 TTL 缓存，保证离线测试和单机演示可运行
- 接入 NASA Milling Wear 公开铣削实验数据，提供特征 CSV、ETL 同步、来源说明和 `/public/milling-wear` 接口；真实 VB 测量值与派生阈值标签分开标注
- 支持跨请求会话持久化和“它/该报警/第二步”等短追问的确定性上下文补全，并在响应中返回查询改写记录
- 提供持久化向量索引并可接入 RAG 主检索：PostgreSQL 可使用 pgvector，其他数据库使用可移植向量存储；支持 `semantic` 与语义/词面/BM25 混合排序，默认离线哈希向量，也可配置在线 Embedding
- 提供 LangChain `StructuredTool` 适配层和 MCP stdio Server；两条适配链路复用同一套白名单工具、参数校验、超时和错误处理
- 提供可选的模型 function-calling 规划适配和 12 例 Tool Calling 评测：模型只能生成已声明工具的调用请求，本地仍执行白名单、参数、超时、证据检索和报警安全护栏；失败自动回退确定性规划
- 工具失败、报警冲突或未知报警会生成持久化人工接管任务；支持查询待审批任务、拒绝终止，或批准后恢复只读诊断/工具重试，不提供物理设备控制或危险写操作
- 提供 FastAPI `/health`、`/diagnose`、`/agent/diagnose`、`/sessions`、`/sessions/{session_id}`、`/handoffs`、`/handoffs/{handoff_id}/resolve`、`/public/milling-wear`、`/metrics`，包含请求 ID、参数校验、统一错误结构和访问日志
- 提供 `docker-compose.yml`，可一键启动 PostgreSQL/pgvector、Redis 和应用；MySQL 通过 `mysql` profile 可选启动
- 统计 Recall@k、MRR、故障 Top-1/Top-3、黄金证据 Recall/Precision、安全提示 F1、OOD 拒答、模型格式/引用/行为指标、工具成功率和重复延迟
- 在同一批评测集上比较字符向量、语义向量、词面检索、BM25 和混合检索的消融结果，并输出 Tool Calling 覆盖率、参数正确率、执行成功率、延迟和 token 汇总
- 通过 holdout、OOD 和黄金证据标注评估未见表达、拒答和引用质量
- 生成 Markdown 报告、CSV 指标和 PNG 图表
- 提供命令行演示，可直接输入中文故障描述

## 项目结构

```text
industrial_equipment_diagnosis/
├── README.md
├── CHANGELOG.md
├── DATA_CARD.md
├── PROJECT_AUDIT.md
├── PUBLIC_DATA_SOURCES.md
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt
├── requirements-lock.txt
├── pyproject.toml
├── run_project.py
├── .github/workflows/test.yml
├── data/
│   ├── documents.jsonl
│   ├── fault_rules.json
│   ├── evaluation_cases.jsonl
│   ├── model_behavior_cases.jsonl
│   ├── holdout_cases.jsonl
│   ├── evidence_annotations.jsonl
│   ├── ood_cases.jsonl
│   └── public/ai4i2020.csv
├── src/industrial_diagnosis/
│   ├── config.py
│   ├── database.py
│   ├── conversation.py
│   ├── llm.py
│   ├── prompting.py
│   ├── safety_text.py
│   ├── tool_calling.py
│   ├── tools.py
│   ├── schemas.py
│   ├── ingestion.py
│   ├── retrieval.py
│   ├── diagnosis.py
│   ├── assistant.py
│   ├── api.py
│   ├── evaluate.py
│   ├── model_evaluation.py
│   ├── sensor.py
│   └── report.py
├── tests/
│   ├── conftest.py
│   ├── test_system.py
│   └── test_hardening.py
└── outputs/
    ├── report.md
    ├── model_behavior_summary.json
    ├── model_behavior_case_results.jsonl
    ├── online_model_evaluation_status.json
    ├── online_model_evaluation_report.md
    ├── eval_case_results.csv
    ├── holdout_case_results.csv
    ├── ood_case_results.csv
    ├── gold_evidence_results.csv
    ├── latency_benchmark.json
    ├── retrieval_metrics.csv
    ├── ablation_metrics.csv
    ├── public_sensor_metrics.csv
    ├── public_sensor_predictions.csv
    └── figures/
```

## 运行方式

项目 2.1.0 包含可选智谱模型生成、SQLAlchemy 数据层、PostgreSQL/MySQL 连接支持、Redis 缓存、NASA 公开铣削数据、接入主链路的语义/混合向量检索、多轮会话、MCP/LangChain 适配、受控 function calling、Tool Calling 评测、人工审批恢复、固定白名单工具编排、FastAPI、Docker Compose 和模型行为评测。密钥只从环境变量读取，不写入源码、README、测试产物、日志或压缩包。

### 离线诊断

```powershell
python run_project.py --query "主轴高速运行十分钟后温度报警"
python run_project.py --query "ALM-420" --agent --json
```

不加 `--llm` 或 `LLM_ENABLED=1` 时，系统只运行本地检索、规则、安全兜底和确定性工具编排，不访问网络。

### 配置智谱环境变量

当前终端临时生效：

```powershell
$env:ZHIPU_API_KEY = "轮换后的新Key"
$env:ZHIPU_MODEL = "glm-5.4"
$env:LLM_TIMEOUT_SECONDS = "180"
$env:LLM_MAX_RETRIES = "1"
```

写入 Windows 用户级环境变量后，需要关闭并重新打开终端：

```powershell
[Environment]::SetEnvironmentVariable("ZHIPU_API_KEY", "轮换后的新Key", "User")
[Environment]::SetEnvironmentVariable("ZHIPU_MODEL", "glm-5.4", "User")
```

启用模型生成：

```powershell
python run_project.py --query "主轴高速运行十分钟后温度报警" --llm --json
```

### API 与 Agent

```powershell
python run_project.py --serve --agent --host 127.0.0.1 --port 8000
```

- `GET /health`：健康检查和请求 ID
- `POST /diagnose`：规则诊断；启用 LLM 后可返回模型组织的回答
- `POST /agent/diagnose`：执行白名单工具编排并返回 `agent_trace`、`agent_status`、`needs_human_confirmation`、`query_rewrite` 和 `tool_planning`
- `POST /sessions`：创建数据库持久化会话
- `GET /sessions/{session_id}`：读取会话上下文和历史消息
- `GET /handoffs?status=pending`：查询待人工确认/失败恢复任务
- `GET /handoffs/{handoff_id}`：读取接管任务、失败工具轨迹和恢复状态
- `POST /handoffs/{handoff_id}/resolve`：`reject` 终止，或 `approve` 后恢复只读诊断/工具重试
- `GET /public/milling-wear`：读取 NASA 公开铣削数据的磨损统计和高磨损走刀记录
- `GET /metrics`：返回运行时间、请求数、错误数、模型和 Agent 状态

无会话请求体示例：

```json
{
  "query": "ALM-420 冷却压力异常",
  "top_k": 5,
  "mode": "hybrid"
}
```

多轮调用先创建会话：

```powershell
$session = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/sessions" `
  -ContentType "application/json" -Body '{"equipment_id":"SIM-CNC-001"}'

Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/agent/diagnose" `
  -ContentType "application/json" `
  -Body (@{ query = "ALM-510 自动换刀超时"; session_id = $session.session_id } | ConvertTo-Json)

Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/agent/diagnose" `
  -ContentType "application/json" `
  -Body (@{ query = "第二步应该检查什么？"; session_id = $session.session_id } | ConvertTo-Json)
```

工具失败或需要人工确认时，`/agent/diagnose` 会返回 `handoff_id`。审批后恢复：

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/handoffs/$handoffId/resolve" `
  -ContentType "application/json" `
  -Body '{"action":"approve","note":"已确认现场无安全风险，允许重试只读查询"}'
```

该审批只恢复诊断和只读工具重试，不下发停机、复位、参数修改或设备控制指令。

Agent 只能调用 `lookup_alarm_code`、`search_equipment_knowledge`、`get_equipment_status` 和 `query_maintenance_history`。默认使用本地确定性规划器；设置 `AGENT_TOOL_PLANNER=function_calling` 或 CLI 参数 `--function-calling` 且启用在线模型后，模型可以生成符合 schema 的工具调用请求，但工具名、参数、SQL 只读查询、超时、报警冲突、证据检索和安全拒答仍由本地代码控制。非法工具请求会被拒绝，模型规划失败时回退确定性规划。它不是任意代码执行、可写数据库或无限制自主 Agent。

数据库默认使用 SQLite，文件位于 `outputs/equipment_operations.db`，可用 `EQUIPMENT_DATABASE_PATH` 或完整 `DATABASE_URL` 覆盖：

```powershell
$env:DATABASE_URL = "postgresql+psycopg2://diagnosis:password@127.0.0.1:15432/diagnosis"
$env:REDIS_URL = "redis://127.0.0.1:16379/0"
```

MySQL 使用 `mysql+pymysql://用户:密码@主机:3306/库名`。未设置 `REDIS_URL` 时自动使用进程内 TTL 缓存。库内 `SIM-CNC-*` 设备、报警和工单是可复现演示/测试夹具；NASA 铣削记录来自公开 CSV；会话、Agent 运行和工具审计是系统运行时数据，不保存 API Key。

同步 NASA 公开数据、构建向量索引，并把语义检索接入评测主链路：

```powershell
python run_project.py --sync-public-data --vector-retrieval
```

仅构建索引、不改变默认评测检索模式时使用 `--build-vectors`。配置 `EMBEDDING_PROVIDER=openai` 或兼容服务及对应环境变量后，语义向量会从离线哈希向量切换为在线 Embedding；没有 Key 时不得把哈希向量表述为神经语义模型。

运行 Tool Calling 离线契约评测：

```powershell
python run_project.py --tool-calling-eval
```

配置可用 `ZHIPU_API_KEY` 后运行真实在线模型 Tool Calling 评测（会产生模型调用）。评测器支持单例外层超时、逐例 JSONL flush、进度文件和错误原因记录；建议将在线结果写入独立目录，避免覆盖离线契约报告：

```powershell
$env:ZHIPU_MODEL = "glm-4-flash"
$env:LLM_TIMEOUT_SECONDS = "20"
$env:LLM_MAX_RETRIES = "1"
python run_project.py `
  --tool-calling-eval-online `
  --tool-calling-max-cases 12 `
  --tool-calling-timeout 45 `
  --output outputs/online-tool-calling-glm4flash
```

结果写入对应输出目录的 `tool_calling_summary.json`、`tool_calling_case_results.jsonl`、`tool_calling_progress.json` 和 `tool_calling_report.md`。在线指标必须来自真实运行；无 Key 时仓库只提供可复现评测器、离线契约结果和模拟模型测试。

`glm-4-flash` 的 12 例受控评测中，必需工具覆盖、参数正确和工具执行成功率均为 100%，无超时、无 Agent 异常、无规划回退；但模型每例自主选择 1 个起始工具步，11 个知识检索/报警查询工具由安全护栏补齐，因此该结果应表述为“受控单步 Function Calling + 护栏补检索”，不能表述为完全自主多步 Agent。

### MCP 与 LangChain

MCP stdio Server 暴露与 Agent 相同的四个白名单工具：

```powershell
python -m industrial_diagnosis.mcp_server
```

LangChain 适配层位于 `src/industrial_diagnosis/langchain_adapter.py`，可用 `build_langchain_tools(registry)` 生成 `StructuredTool`，或用 `build_langchain_chat_model(config)` 创建 OpenAI 兼容 Chat Model。LangChain 只负责工具/模型适配，实际工具执行仍经过本项目的白名单、参数校验、超时、审计和失败回退。

### Docker Compose

```powershell
docker compose up --build
```

应用映射到 `http://127.0.0.1:18000`，PostgreSQL/pgvector 映射到 `127.0.0.1:15432`，Redis 映射到 `127.0.0.1:16379`。可选 MySQL 使用独立 profile：

```powershell
docker compose --profile mysql up mysql
```

### 模型行为评测

默认 mock 评测不联网、不消耗模型额度，使用带允许故障、必须引用、安全预期和期望工具标签的 `data/model_behavior_cases.jsonl`：

```powershell
python run_project.py --model-eval --model-eval-max-cases 10
```

也可以通过 `--model-eval-cases` 指定其他 JSONL。OOD 拒答 Precision/Recall 和黄金片段证据覆盖仍由独立离线评测集计算，并作为本地规则基线指标写入模型汇总的 `baseline_*` 字段。

真实在线评测必须显式添加 `--model-eval-online`：

```powershell
python run_project.py --model-eval-online --model-eval-max-cases 1
python run_project.py --model-eval-online --model-eval-max-cases 10
```

在线评测逐例结果写入 `outputs/model_behavior_case_results.jsonl`，汇总写入 `outputs/model_behavior_summary.json`；最终离线 mock 10 例为避免覆盖在线记录，另存为 `outputs/mock_model_behavior_case_results.jsonl` 和 `outputs/mock_model_behavior_summary.json`。字段包括请求 ID、system/user 消息、规则基线回答、引用、token、延迟、安全检查、相关文档覆盖、工具轨迹、工具选择/参数正确率、解析结果和答案长度差。

2026-12-31 较早版本曾使用 `glm-5.4` 完成 10 例真实请求，请求成功率、格式合规率、有效引用率和必须行为命中率均为 100%，平均延迟约 27.19 秒、P95 约 35.20 秒；当时自动禁止项清除率为 90%，其中 E001 的“严禁继续运行”属于旧关键词逻辑未识别否定语境，后续已由 `safety_text.py` 修正并补充回归测试。

完成独立行为标签集、工具 trace 回灌、API 响应模型和最终评测字段补强后，又在最终评测器版本上重跑 10 例：请求成功率为 10/10，引用有效率、必须引用率、安全要求覆盖率、本地工具选择/执行/参数正确率均为 100%，但**格式合规率和必须行为命中率均为 90%**。未通过案例 E001 的引用内容有效，却把要求的逐字字段写成 Markdown 标题 `## 证据引用`，说明真实模型仍存在输出格式漂移；应用层校验失败时会保留规则基线回答并记录降级，不能把最终在线结果表述为格式 100%。本次平均延迟约 30.81 秒、P95 约 41.75 秒、总 token 42,919。工具指标来自确定性白名单编排和本地规划器回归，不代表模型自主 function-calling 能力。该结果只代表指定仿真案例、提示词和模型版本，不代表真实工厂安全认证。

最终代码补强后的 1 例在线冒烟另存于 `outputs/online_smoke_final_summary.json` 与 `outputs/online_smoke_final_cases.jsonl`；完整最终 10 例以 `outputs/model_behavior_summary.json` 和 `outputs/model_behavior_case_results.jsonl` 为准。

### Docker

```powershell
docker build -t industrial-equipment-diagnosis:2.1.0 .
docker run --rm -p 8000:8000 industrial-equipment-diagnosis:2.1.0
```

需要模型生成和持久化 outputs 时：

```powershell
docker run --rm -p 8000:8000 `
  -e ZHIPU_API_KEY=$env:ZHIPU_API_KEY `
  -e ZHIPU_MODEL=glm-5.4 `
  -e LLM_ENABLED=1 `
  -e AGENT_TOOL_PLANNER=deterministic `
  -v "${PWD}/outputs:/app/outputs" `
  industrial-equipment-diagnosis:2.1.0
```

容器默认启动 `--agent`，但不会在未提供 Key 时强制启用 LLM；无 Key 时仍可运行确定性规则和工具接口。GitHub Actions 的 `docker-smoke` 任务会在标准 Linux Runner 上执行镜像构建、容器启动、健康检查、Agent 诊断和多轮会话冒烟。使用 PostgreSQL/Redis 的完整编排验证以 `docker compose config`、实际容器健康检查和接口冒烟记录为准。

## 运行方式

```bash
# 进入解压或克隆后的项目根目录。
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_project.py
```

需要复现当前验证环境时，可以使用 `pip install -r requirements-lock.txt`。

运行测试：

```bash
python -m pytest -q
```

2.1.0 发布时本地离线测试为 `46 passed, 1 skipped`；评测器超时与逐例落盘加固后，当前工作区全量测试为 `47 passed, 1 skipped`。跳过项是需要显式环境变量和真实 Key 的在线测试。测试覆盖 SQL 参数化查询、SQL 注入输入、工单历史、function schema、非法工具调用拒绝、规划失败回退、工具超时、会话持久化、多轮 HTTP API、缓存命中、语义向量混合检索、人工接管/批准恢复 API、Tool Calling 评测器、LangChain 工具适配、MCP Server 构造、Agent 审计和 NASA 公开数据同步。

默认测试不访问外网。真实模型冒烟测试使用 `online` marker 并默认跳过；只有显式设置 `RUN_ONLINE_TESTS=1` 且提供 `ZHIPU_API_KEY` 时才执行：

```powershell
$env:RUN_ONLINE_TESTS = "1"
python -m pytest tests/test_online_smoke.py -m online -q
```

启动本地 JSON API：

```bash
python run_project.py --serve --agent --host 127.0.0.1 --port 8000
```

健康检查使用 `GET /health`，诊断请求使用 `POST /diagnose`，请求体包含 `query`，也可以传入 `top_k`、`mode` 和 `filters`。

Windows PowerShell：

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run_project.py
```

运行后可以直接查询：

```bash
python run_project.py --query "主轴高速运行十分钟后温度报警，同时有明显振动，应该先检查什么？"
```

也可以指定返回条数：

```bash
python run_project.py --query "液压夹紧压力下降，工件有松动" --top-k 5
```

## 数据与模型流程

```text
JSONL设备文档
      ↓
章节分块与元数据保留
      ↓
中文字符级TF-IDF + 词面得分
      ↓
Top-k证据片段
      ↓
症状与子系统识别
      ↓
故障规则候选排序
      ↓
风险等级、检查顺序、处置动作、引用来源
      ↓
离线评测与可视化报告
```

## 检索设计

检索器提供四种模式：

- `vector` 使用中文字符级 TF-IDF 余弦相似度
- `lexical` 使用查询词、短语和标题加权词面得分
- `bm25` 使用 BM25 词项匹配
- `hybrid` 默认使用三种分数的加权组合

字符级检索适合处理中文设备术语、报警代码和没有分词器的部署环境。词面得分强化了“主轴温升”“液压压力”“刀库卡滞”等关键短语。查询还可以按设备、子系统和文档类型过滤，减少跨子系统误召回。

## 故障推理设计

系统不把检索相似度直接当作诊断结论。它先使用故障规则对症状关键词、子系统、报警和风险信号进行匹配，再使用检索片段作为证据。输出包括：

- 初步判断和候选故障
- 风险等级
- 立即动作
- 建议检查顺序
- 可能原因
- 证据来源
- 仍需要补充的信息

对于急停、安全回路、夹具失压和电气柜异常，系统优先给出停机、隔离能源和挂牌上锁提示。它不会把辅助诊断输出替代为现场维修授权。

## 评测指标

- 命中率 Recall@k 检查 Top-k 中是否出现至少一个相关文档
- 文档 Recall@k 检查 Top-k 覆盖了多少相关文档
- `MRR@5` 衡量首个相关文档出现的位置
- 故障候选 `Top-1` 和 `Top-3` 命中率
- 引用覆盖率检查返回证据覆盖了多少相关文档
- 安全提示 Precision、Recall 和 F1 同时衡量误报与漏报
- OOD 拒答准确率检查未知输入是否被安全地拒答
- Holdout 故障准确率检查规则冻结后的改写查询
- 黄金证据 Recall 和 Precision 检查引用是否覆盖独立标注的支持片段
- 平均响应时延、P50 和 P95 响应时延
- 模型请求成功率、格式合规率、引用有效率、必须行为命中率、安全要求覆盖率和 token 用量
- 白名单工具执行成功率、参数正确率、允许工具率和人工接管状态
- 消融实验比较字符/向量、语义、词面、BM25 和混合检索模式

## 公开数据评测

默认运行包含两类公开数据：

1. **AI4I 2020 合成预测性维护基准**：读取 `data/public/ai4i2020.csv`，按 UID 顺序划分 70% 训练、15% 验证和 15% 测试。模型只使用温度、转速、扭矩、刀具磨损和产品类型，不使用故障模式列。输出 Logistic Regression 与 Random Forest 的 ROC-AUC、Average Precision、F1、Brier 分数和验证集调节后的阈值。该数据由 UCI 标注为合成数据，不能表述为真实工厂采集结果。
2. **NASA Milling Wear 铣削实验派生数据**：读取 `data/public/nasa_milling_wear_features.csv`，统计真实 VB 磨损测量、缺失值和项目自定义高磨损阈值标签；可通过 ETL 写入 `public_records` 并由 `/public/milling-wear` 查询。仓库未提交 NASA 原始高频波形，只保留可复现实验所需的统计特征。

## 重要限制

- 设备文档、故障规则、文本评测案例和 `SIM-CNC-*` 业务夹具是自建/人工构造的演示资料，不能用于真实机床维修决策
- NASA Milling Wear 是公开铣削实验的派生特征数据，不是某台真实 CNC 的在线 MES/PLC 数据；AI4I 是公开合成基准，不是真实工厂采集数据
- 故障规则是可解释的工程规则，不能替代经过验证的维修手册和安全规程；文本知识库仍需现场设备数据复核
- 默认运行不调用外部大模型；只有显式 `--llm`、`--model-eval-online` 或 `LLM_ENABLED=1` 且提供有效 Key 时才发起在线请求
- Agent 使用固定白名单工具、参数校验、审计轨迹和安全护栏；在线评测中的模型主要负责受控起始工具选择，护栏可补齐报警查询或知识检索，尚不等同于完全自主多步规划、任意代码执行或真实工业控制系统接入
- 自动安全检查只能识别少量明确短语和否定语境，不能替代人工安全审查；`manual_review_count` 表示需要结合上下文复核，不等于已确认危险建议
- 本地延迟指标代表进程内检索与规则计算；在线模型延迟受网络、模型负载、推理 token 数和账户限流影响，不代表生产 SLA
- Holdout 和黄金证据标注仍是人工构造的回归数据，需要设备工程师复核
- 真实部署需要补充设备型号、控制器版本、维修权限、报警日志和现场验证流程

