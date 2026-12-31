# 工业设备知识库与故障辅助诊断系统

这是一个可运行的工业设备知识库与可解释故障辅助诊断原型，面向数控加工中心。项目覆盖知识文档入库、中文文本分块、多检索基线、报警码映射、规则推理、冲突检测、风险提示、证据引用、未知输入拒答、独立 holdout 评测、黄金证据评测、公开 AI4I 传感器失败风险评测、可选智谱模型生成、SQLite 设备/工单/会话数据、多轮追问、受约束 function calling、白名单工具编排、FastAPI/Docker 交付和可复现模型行为评测。

项目中的设备资料、故障规则和评测案例均为**自建脱敏仿真数据**。它们用于展示完整的工业知识库和 RAG 应用方法，不代表任何真实工厂、品牌或机床型号的维修手册。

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
- 提供固定白名单工具编排器：报警码查询、知识检索、SQLite 设备状态查询、维修工单历史查询；记录参数、结果摘要、耗时、错误类型、引用 ID 和人工接管状态
- 提供 SQLite 仿真业务库，参数化查询设备、报警事件、工单、会话和消息；数据库在容器 outputs 卷内自动初始化，不提交二进制库文件
- 支持跨请求会话持久化和“它/该报警/第二步”等短追问的确定性上下文补全，并在响应中返回查询改写记录
- 提供可选的模型 function-calling 规划适配：模型只能生成已声明工具的调用请求，本地仍执行白名单、参数、超时、证据检索和报警安全护栏；失败自动回退确定性规划
- 提供 FastAPI `/health`、`/diagnose`、`/agent/diagnose`、`/sessions`、`/sessions/{session_id}`、`/metrics`，包含请求 ID、参数校验、统一错误结构和访问日志
- 统计 Recall@k、MRR、故障 Top-1/Top-3、黄金证据 Recall/Precision、安全提示 F1、OOD 拒答、模型格式/引用/行为指标、工具成功率和重复延迟
- 比较向量检索、词面检索、BM25 和混合检索的消融结果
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

> **为什么目录还叫 `v0.5.0`：** 带 `.git` 提交历史、GitHub 远端和已推送版本的工作目录是 `industrial_equipment_diagnosis_v0.5.0`；最初解压的 `v0.6.0` 目录只是源码副本，没有 Git 历史。因此开发和提交保留在 `v0.5.0` 文件夹内，但 `pyproject.toml`、FastAPI 版本、Docker 镜像标签和发布 ZIP 均使用当前版本号。文件夹名是历史工作区名称，不代表软件版本。

## 升级版运行方式

项目 0.7.0 包含可选智谱模型生成、SQLite 仿真业务库、多轮会话、受控 function calling、固定白名单工具编排、FastAPI 接口、Docker 交付和模型行为评测。密钥只从环境变量读取，不写入源码、README、测试产物、日志或压缩包。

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
- `POST /sessions`：创建 SQLite 持久化会话
- `GET /sessions/{session_id}`：读取会话上下文和历史消息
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

Agent 只能调用 `lookup_alarm_code`、`search_equipment_knowledge`、`get_equipment_status` 和 `query_maintenance_history`。默认使用本地确定性规划器；设置 `AGENT_TOOL_PLANNER=function_calling` 或 CLI 参数 `--function-calling` 且启用在线模型后，模型可以生成符合 schema 的工具调用请求，但工具名、参数、SQL 只读查询、超时、报警冲突、证据检索和安全拒答仍由本地代码控制。非法工具请求会被拒绝，模型规划失败时回退确定性规划。它不是任意代码执行、可写数据库或无限制自主 Agent。

SQLite 数据库默认位于 `outputs/equipment_operations.db`，可用 `EQUIPMENT_DATABASE_PATH` 覆盖。库内设备、报警和工单均为仿真种子数据；会话消息只保存诊断问题、回答摘要和工具状态，不保存 API Key。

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
docker build -t industrial-equipment-diagnosis:0.7.0 .
docker run --rm -p 8000:8000 industrial-equipment-diagnosis:0.7.0
```

需要模型生成和持久化 outputs 时：

```powershell
docker run --rm -p 8000:8000 `
  -e ZHIPU_API_KEY=$env:ZHIPU_API_KEY `
  -e ZHIPU_MODEL=glm-5.4 `
  -e LLM_ENABLED=1 `
  -e AGENT_TOOL_PLANNER=deterministic `
  -v "${PWD}/outputs:/app/outputs" `
  industrial-equipment-diagnosis:0.7.0
```

容器默认启动 `--agent`，但不会在未提供 Key 时强制启用 LLM；无 Key 时仍可运行确定性规则和工具接口。GitHub Actions 的 `docker-smoke` 任务会在标准 Linux Runner 上实际执行镜像构建、容器启动、`/health` 轮询、`/agent/diagnose` POST 冒烟和多轮会话冒烟。v0.7.0 本机 Docker 复验记录见 `outputs/v0.7.0-verification.md`，完整接口响应见 `outputs/v0.7.0-docker-smoke.json`。

## 运行方式

```bash
# 进入解压或克隆后的项目根目录；历史压缩包目录名可能是 v0.5.0/v0.6.0。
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

0.7.0 本地离线测试为 `35 passed, 1 skipped`；跳过项是需要显式环境变量和真实 Key 的在线测试。新增测试覆盖 SQLite 参数化查询、SQL 注入输入、工单历史、function schema、非法工具调用拒绝、规划失败回退、会话持久化和多轮 HTTP API。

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
- 消融实验比较四种检索模式

## 公开传感器评测

默认运行会读取 `data/public/ai4i2020.csv`，按 UID 顺序划分 70% 训练、15% 验证和 15% 测试。模型只使用温度、转速、扭矩、刀具磨损和产品类型，不使用故障模式列。输出包含 Logistic Regression 与 Random Forest 的 ROC-AUC、Average Precision、F1、Brier 分数和验证集调节后的阈值。

## 重要限制

- 知识库是自建仿真资料，不能用于真实机床维修决策
- 故障规则是可解释的工程规则，不能替代经过验证的维修手册和安全规程
- 文本知识库仍需现场设备数据复核。项目同时提供公开 AI4I 传感器失败风险评测，但该数据集本身是公开的合成预测性维护数据
- 默认运行不调用外部大模型；只有显式 `--llm`、`--model-eval-online` 或 `LLM_ENABLED=1` 且提供有效 Key 时才发起在线请求
- Agent 是固定白名单工具编排和审计轨迹，不是模型自主规划、任意代码执行或真实工业控制系统接入
- 自动安全检查只能识别少量明确短语和否定语境，不能替代人工安全审查；`manual_review_count` 表示需要结合上下文复核，不等于已确认危险建议
- 本地延迟指标代表进程内检索与规则计算；在线模型延迟受网络、模型负载、推理 token 数和账户限流影响，不代表生产 SLA
- Holdout 和黄金证据标注仍是人工构造的回归数据，需要设备工程师复核
- 真实部署需要补充设备型号、控制器版本、维修权限、报警日志和现场验证流程

