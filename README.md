# 工业设备知识库与故障辅助诊断系统

这是一个可运行的工业设备知识库与可解释故障辅助诊断原型，面向数控加工中心。项目覆盖知识文档入库、中文文本分块、多检索基线、报警码映射、规则推理、冲突检测、风险提示、证据引用、未知输入拒答、独立 holdout 评测、黄金证据评测、公开 AI4I 传感器失败风险评测和可视化报告。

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
- 生成带证据片段和安全约束的 grounded prompt，后续可接入兼容 Chat Completions 的本地或企业模型
- 统计 Recall@k、MRR、故障 Top-1/Top-3、黄金证据 Recall/Precision、安全提示 F1、OOD 拒答和重复延迟
- 比较向量检索、词面检索、BM25 和混合检索的消融结果
- 通过 holdout、OOD 和黄金证据标注评估未见表达、拒答和引用质量
- 生成 Markdown 报告、CSV 指标和 PNG 图表
- 提供命令行演示，可直接输入中文故障描述

## 项目结构

```text
industrial_equipment_diagnosis/
├── README.md
├── CHANGELOG.md
├── requirements-lock.txt
├── DATA_CARD.md
├── RESUME_BULLETS.md
├── INTERVIEW_NOTES.md
├── requirements.txt
├── pyproject.toml
├── run_project.py
├── data/
│   ├── documents.jsonl
│   ├── fault_rules.json
│   ├── evaluation_cases.jsonl
│   ├── holdout_cases.jsonl
│   ├── evidence_annotations.jsonl
│   └── ood_cases.jsonl
├── src/industrial_diagnosis/
│   ├── __init__.py
│   ├── schemas.py
│   ├── ingestion.py
│   ├── retrieval.py
│   ├── diagnosis.py
│   ├── assistant.py
│   ├── api.py
│   ├── evaluate.py
│   └── report.py
├── tests/test_system.py
└── outputs/
    ├── chunks.jsonl
    ├── eval_case_results.csv
    ├── holdout_case_results.csv
    ├── ood_case_results.csv
    ├── gold_evidence_results.csv
    ├── data_quality.json
    ├── latency_benchmark.json
    ├── retrieval_metrics.csv
    ├── ablation_metrics.csv
    ├── sample_answers.json
    ├── prompt_examples.json
    ├── report.md
    ├── public_sensor_metrics.csv
    ├── public_sensor_predictions.csv
    ├── public_sensor_summary.json
    └── figures/
```

## 升级版运行方式

项目 0.6.0 增加了可选的智谱大模型生成、白名单工具 Agent、FastAPI 接口、Docker 交付和模型行为评测。密钥只从环境变量读取，项目文件和输出不会保存密钥。

离线规则诊断：

```bash
python run_project.py --query "主轴高速运行十分钟后温度报警"
```

启用智谱生成：

```bash
# Windows PowerShell
$env:ZHIPU_API_KEY = "你的智谱API密钥"
python run_project.py --query "主轴高速运行十分钟后温度报警" --llm --json
```

启动带 Agent 端点的服务：

```bash
python run_project.py --serve --agent --host 0.0.0.0 --port 8000
```

- `GET /health`：服务健康检查
- `POST /diagnose`：规则诊断，可选开启大模型生成
- `POST /agent/diagnose`：执行白名单工具 Agent，返回 `agent_trace`
- `GET /metrics`：返回基础服务状态

运行 mock 模型行为评测：

```bash
python run_project.py --model-eval --model-eval-max-cases 10
```

使用智谱运行在线评测：

```bash
python run_project.py --model-eval-online --model-eval-max-cases 10
```

在线评测会写出 `outputs/model_behavior_case_results.jsonl` 和 `outputs/model_behavior_summary.json`。评测指标只代表当前仿真资料和案例集上的模型行为，不能代表真实工厂安全认证或生产效果。

Docker：

```bash
docker build -t industrial-diagnosis:0.6.0 .
docker run --rm -p 8000:8000 industrial-diagnosis:0.6.0
```

若需要模型生成，使用 `-e ZHIPU_API_KEY=... -e LLM_ENABLED=1` 传入环境变量。

## 运行方式

```bash
cd industrial_equipment_diagnosis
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

启动本地 JSON API：

```bash
python run_project.py --serve --host 127.0.0.1 --port 8000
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
- 平均响应时延和 p95 响应时延
- 消融实验比较四种检索模式

## 公开传感器评测

默认运行会读取 `data/public/ai4i2020.csv`，按 UID 顺序划分 70% 训练、15% 验证和 15% 测试。模型只使用温度、转速、扭矩、刀具磨损和产品类型，不使用故障模式列。输出包含 Logistic Regression 与 Random Forest 的 ROC-AUC、Average Precision、F1、Brier 分数和验证集调节后的阈值。

## 重要限制

- 知识库是自建仿真资料，不能用于真实机床维修决策
- 故障规则是可解释的工程规则，不能替代经过验证的维修手册和安全规程
- 文本知识库仍需现场设备数据复核。项目同时提供公开 AI4I 传感器失败风险评测，但该数据集本身是公开的合成预测性维护数据
- 当前版本没有调用外部大模型，生成的是规则约束回答和 grounded prompt
- 延迟指标只代表本地进程内存检索与规则计算，不代表生产服务延迟
- Holdout 和黄金证据标注仍是人工构造的回归数据，需要设备工程师复核
- 真实部署需要补充设备型号、控制器版本、维修权限、报警日志和现场验证流程

## 简历项目表述

> 面向数控加工中心设备手册、点检标准和报警代码分散的问题，使用 Python 构建设备知识库与故障辅助诊断系统。完成文档分块、多检索基线、子系统过滤、故障规则排序、冲突检测、未知输入拒答和证据引用。基于回归、holdout、OOD 和黄金证据标注集评估检索、故障排序、安全兜底和引用质量。

所有简历指标应以 `outputs/` 中的实际运行结果为准，并保留代码和评测集。
启动时会校验文档、规则、评测标签和黄金证据片段之间的引用关系。查询接口限制输入长度和 top-k 范围，避免把演示服务当成无限制生产接口。PROJECT_AUDIT.md 记录了证据边界、上线前置条件和简历表述边界。
