# 公开数据来源与使用边界

## 1. NASA Milling Wear（真实铣削实验测量）

- 数据页面：<https://catalog.data.gov/dataset/milling-wear>
- NASA 镜像：<https://data.nasa.gov/dataset/milling-wear>
- PHM Society 镜像：<https://data.phmsociety.org/nasa/>
- 原始压缩包：<https://data.nasa.gov/docs/legacy/mill.zip>
- 来源署名：A. Agogino and K. Goebel (2007), BEST Lab, UC Berkeley；NASA Prognostics Data Repository。
- 许可：NASA/美国政府公开数据目录，按美国政府作品与公开数据条款使用；详见 <https://www.usa.gov/government-works>。
- 原始内容：167 次铣削走刀，包含 `case`、`run`、`VB` 刀具后刀面磨损量、切深、进给、材料以及电流、振动、声发射等波形。
- 仓库内派生文件：`data/public/nasa_milling_wear_features.csv`，经核对为 167 行，仅保留工况、VB 磨损量和每路信号的 RMS/最大绝对值统计，避免提交原始高频波形。
- 应用边界：`vb_wear_mm` 是真实实验测量值；“达到阈值后建议换刀/检查”是本项目设置的演示规则，不是 NASA 提供的维修工单、报警码或强制换刀标准。数据来自铣削实验，不代表某台真实 CNC 加工中心的在线 MES/PLC 数据。

## 2. AI4I 2020 Predictive Maintenance Dataset（公开合成基准）

- UCI 页面：<https://archive.ics.uci.edu/dataset/601/ai4i>
- DOI：<https://doi.org/10.24432/C5HS5C>
- 论文：S. Matzka, “Explainable Artificial Intelligence for Predictive Maintenance Applications,” 2020.
- 许可：CC BY 4.0。
- 仓库文件：`data/public/ai4i2020.csv`，经核对为 10,000 行、14 列。
- 边界：UCI 明确说明该数据是反映真实预测性维护场景的**合成数据集**。它用于传感器失败风险模型基准，不能表述为真实工厂采集数据。

## 3. 应用运行时数据

以下数据由系统初始化、测试或用户会话产生，不是外部公开历史数据：

- `chat_sessions`、`chat_messages`：用户与 Agent 的运行时会话。
- `agent_runs`、`tool_call_audit`：Agent 执行和工具调用审计。
- `SIM-CNC-001`、`ALM-420`、`ALM-510`、`WO-SIM-*`：为保持离线诊断、规则检索和自动化测试可复现而保留的演示夹具；字段中已标明演示用途。
- 数据库中的 NASA 记录：由公开 CSV 经 ETL 写入 `public_records`，保留来源和派生标签。

## 4. 未接入的数据

当前没有接入真实 MES、PLC、SCADA、设备厂商报警手册、工厂工单系统或真实用户日志。PostgreSQL/MySQL/Redis 是可替换的基础设施与缓存层，不代表已经拥有真实生产数据库或线上流量。
