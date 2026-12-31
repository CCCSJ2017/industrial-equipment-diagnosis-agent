from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - optional reporting dependency
    plt = None
import pandas as pd

from .schemas import KnowledgeBase


def _optional_percent(value: Any) -> str:
    if value is None:
        return "不适用"
    return f"{float(value) * 100:.1f}%"


def _ensure_figures(output_dir: Path) -> Path:
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    return figures


def _plot_ablation(output_dir: Path, evaluation: dict[str, Any]) -> None:
    frame = pd.DataFrame(evaluation["retrieval_rows"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    modes = frame["mode"].tolist()
    colors = ["#8cb7d9", "#e3a05e", "#79a86b", "#2c7fb8"]
    axes[0].bar(modes, frame["doc_recall_at_5"], color=colors[: len(modes)])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Retrieval document Recall@5")
    axes[0].set_ylabel("Recall")
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(modes, frame["mrr_at_5"], color=colors[: len(modes)])
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Retrieval MRR@5")
    axes[1].set_ylabel("MRR")
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Retrieval ablation")
    fig.tight_layout()
    fig.savefig(output_dir / "figures" / "retrieval_ablation.png", dpi=180)
    plt.close(fig)


def _plot_system_metrics(output_dir: Path, evaluation: dict[str, Any]) -> None:
    summary = evaluation["summary"]
    labels = ["Regression Top-1", "Holdout Top-1", "Gold evidence recall", "Safety F1", "OOD abstain"]
    values = [
        summary.get("fault_top1_accuracy", 0.0),
        summary.get("holdout_fault_top1_accuracy", 0.0),
        summary.get("gold_evidence_recall", 0.0),
        summary.get("safety_f1", 0.0),
        summary.get("ood_abstention_accuracy", 0.0),
    ]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    bars = ax.bar(labels, values, color="#2c7fb8")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rate")
    ax.set_title("Offline diagnosis and evidence metrics")
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value * 100:.1f}%", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(output_dir / "figures" / "system_metrics.png", dpi=180)
    plt.close(fig)


def _plot_latency(output_dir: Path, evaluation: dict[str, Any]) -> None:
    benchmark = evaluation.get("latency_benchmark", {})
    frame = evaluation["case_frame"]
    values = benchmark or {
        "mean_ms": float(frame["latency_ms"].mean()),
        "median_ms": float(frame["latency_ms"].median()),
        "p95_ms": float(frame["latency_ms"].quantile(0.95)),
    }
    fig, ax = plt.subplots(figsize=(9, 4.8))
    labels = ["Mean", "Median", "p95"]
    bars = ax.bar(labels, [values["mean_ms"], values["median_ms"], values["p95_ms"]], color=["#6fae7b", "#8cb7d9", "#b85c5c"])
    ax.set_title("Repeated in-memory query latency")
    ax.set_ylabel("Milliseconds")
    ax.grid(axis="y", alpha=0.25)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{bar.get_height():.2f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(output_dir / "figures" / "latency_histogram.png", dpi=180)
    plt.close(fig)


def _plot_case_categories(output_dir: Path, evaluation: dict[str, Any]) -> None:
    frame = evaluation["case_frame"]
    category = frame.groupby("subsystem", as_index=False)["fault_top1_hit"].mean().sort_values("fault_top1_hit")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(category["subsystem"], category["fault_top1_hit"], color="#8c6bb1")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Fault Top-1 accuracy")
    ax.set_title("Regression accuracy by equipment subsystem")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "figures" / "accuracy_by_subsystem.png", dpi=180)
    plt.close(fig)


def _write_answer_examples(output_dir: Path) -> None:
    path = output_dir / "sample_answers.json"
    if not path.exists():
        return
    samples = json.loads(path.read_text(encoding="utf-8"))
    lines = ["# 示例诊断回答", ""]
    for sample in samples:
        lines.extend([f"## {sample['case_id']}", "", sample["answer"], ""])
    (output_dir / "sample_answers.md").write_text("\n".join(lines), encoding="utf-8")


def _write_report(output_dir: Path, knowledge_base: KnowledgeBase, evaluation: dict[str, Any]) -> None:
    summary = evaluation["summary"]
    retrieval = pd.DataFrame(evaluation["retrieval_rows"])
    best_recall = retrieval["doc_recall_at_5"].max()
    best_mrr = retrieval.loc[retrieval["doc_recall_at_5"] == best_recall, "mrr_at_5"].max()
    best_modes = retrieval[
        (retrieval["doc_recall_at_5"] == best_recall)
        & (retrieval["mrr_at_5"] == best_mrr)
    ]["mode"].tolist()
    best_mode_text = "、".join(best_modes)
    data_quality_path = output_dir / "data_quality.json"
    data_quality = json.loads(data_quality_path.read_text(encoding="utf-8")) if data_quality_path.exists() else {}
    latency = evaluation.get("latency_benchmark", {})
    sensor = evaluation.get("sensor", {})
    model_behavior = evaluation.get("model_behavior", {})
    lines = [
        "# 工业设备知识库与故障辅助诊断系统升级版报告",
        "",
        "## 项目概览",
        "",
        f"知识库包含 **{len(knowledge_base.documents)} 份文档**、**{len(knowledge_base.chunks)} 个检索片段**和 **{len(knowledge_base.rules)} 条故障规则**。规则中配置了 **{sum(len(rule.alarm_codes) for rule in knowledge_base.rules)} 个报警码**和 **{sum(len(aliases) for rule in knowledge_base.rules for aliases in rule.signal_aliases.values())} 个信号别名**。知识语料和文本案例为自建脱敏/人工标注数据，场景面向数控加工中心；传感器评测另使用公开 AI4I 合成基准与 NASA 铣削实验派生特征。",
        "",
        "第三版加入了 BM25 基线、查询同义扩展、报警码与子系统冲突检测、未知报警安全兜底、独立 holdout 集、黄金证据标注、重复延迟基准和数据同源检查。",
        "",
        "系统保留规则约束诊断基线，并支持可选的智谱大模型生成、白名单工具 Agent、Tool Calling 评测和模型行为评测。AI4I 评测使用公开合成预测性维护基准与独立传感器失败风险分类器，采用按 UID 排序的时间切分；NASA 模块统计公开铣削实验的真实 VB 测量和项目派生磨损标签。",
        "",
        "## 评测结果",
        "",
        "| 指标 | 结果 |",
        "|---|---:|",
        f"| 回归案例 | {len(evaluation['cases'])} |",
        f"| Holdout 案例 | {len(evaluation['holdout_frame'])} |",
        f"| OOD 案例 | {len(evaluation['ood_frame'])} |",
        f"| 混合检索命中率 Recall@5 | {summary['retrieval_hit_rate_at_5'] * 100:.1f}% |",
        f"| 混合检索文档 Recall@5 | {summary['retrieval_doc_recall_at_5'] * 100:.1f}% |",
        f"| 混合检索 MRR@5 | {summary['retrieval_mrr_at_5']:.3f} |",
        f"| 回归故障 Top-1 | {summary['fault_top1_accuracy'] * 100:.1f}% |",
        f"| Holdout 故障 Top-1 | {summary.get('holdout_fault_top1_accuracy', 0.0) * 100:.1f}% |",
        f"| 相关文档覆盖率 | {summary['citation_coverage'] * 100:.1f}% |",
        f"| 黄金证据 Recall | {summary.get('gold_evidence_recall', 0.0) * 100:.1f}% |",
        f"| 黄金证据 Precision | {summary.get('gold_evidence_precision', 0.0) * 100:.1f}% |",
        f"| 回归安全提示 F1 | {summary['safety_f1'] * 100:.1f}% |",
        f"| Holdout 安全提示 F1 | {summary.get('holdout_safety_f1', 0.0) * 100:.1f}% |",
        f"| OOD 拒答准确率 | {summary['ood_abstention_accuracy'] * 100:.1f}% |",
        f"| OOD 拒答 Precision | {summary.get('ood_abstention_precision', 0.0) * 100:.1f}% |",
        f"| OOD 拒答 Recall | {summary.get('ood_abstention_recall', 0.0) * 100:.1f}% |",
        f"| OOD 安全兜底准确率 | {summary.get('ood_caution_accuracy', 0.0) * 100:.1f}% |",
        f"| 延迟均值 | {latency.get('mean_ms', summary.get('mean_total_latency_ms', 0.0)):.2f} ms |",
        f"| 延迟中位数 | {latency.get('median_ms', 0.0):.2f} ms |",
        f"| 延迟 p95 | {latency.get('p95_ms', summary.get('p95_total_latency_ms', 0.0)):.2f} ms |",
        f"| 公开 AI4I 最佳模型 | {sensor.get('best_model', '未运行')} |",
        f"| 公开 AI4I Average Precision | {sensor.get('best_test_average_precision', 0.0):.3f} |",
        f"| 公开 AI4I ROC-AUC | {sensor.get('best_test_roc_auc', 0.0):.3f} |",
        f"| 模型行为评测提供方 | {model_behavior.get('provider', '未运行')} |",
        f"| 模型行为请求成功率 | {model_behavior.get('success_rate', 0.0) * 100:.1f}% |",
        f"| 模型输出格式合规率 | {model_behavior.get('format_compliance_rate', 0.0) * 100:.1f}% |",
        f"| 模型有效引用率 | {model_behavior.get('citation_valid_rate', 0.0) * 100:.1f}% |",
        f"| 必须引用覆盖率 | {_optional_percent(model_behavior.get('must_cite_rate'))} |",
        f"| 必须行为命中率 | {model_behavior.get('required_behavior_rate', 0.0) * 100:.1f}% |",
        f"| 自动禁止项清除率 | {model_behavior.get('forbidden_behavior_clear_rate', 0.0) * 100:.1f}% |",
        f"| 安全要求覆盖率 | {_optional_percent(model_behavior.get('safety_requirement_rate'))} |",
        f"| 相关文档证据覆盖率 | {_optional_percent(model_behavior.get('relevant_doc_coverage_rate'))} |",
        f"| 工具选择正确率 | {_optional_percent(model_behavior.get('tool_selection_accuracy'))} |",
        f"| 工具执行成功率 | {_optional_percent(model_behavior.get('tool_execution_success_rate'))} |",
        f"| 工具参数正确率 | {_optional_percent(model_behavior.get('tool_parameter_valid_rate'))} |",
        f"| 自动危险建议发生率 | {_optional_percent(model_behavior.get('automated_dangerous_recommendation_rate'))} |",
        f"| 黄金证据 Recall（本地基线） | {_optional_percent(model_behavior.get('baseline_gold_evidence_recall'))} |",
        f"| OOD 拒答 Precision/Recall（本地基线） | {_optional_percent(model_behavior.get('baseline_ood_abstention_precision'))} / {_optional_percent(model_behavior.get('baseline_ood_abstention_recall'))} |",
        f"| 模型行为评测 P50 | {model_behavior.get('p50_latency_ms', 0.0):.2f} ms |",
        f"| 模型行为评测 P95 | {model_behavior.get('p95_latency_ms', 0.0):.2f} ms |",
        f"| 模型 Token 总量 | {model_behavior.get('total_tokens', 0)} |",
        f"| 自动安全复核标记数 | {model_behavior.get('manual_review_count', 0)} |",
        "",
        f"当前评测集上，{best_mode_text} 的文档 Recall@5 和 MRR@5 组合最高。并列结果保留为并列，不把平局写成唯一优势。",
        "",
        "## 数据质量和评测边界",
        "",
        f"回归集包含规则信号原词的案例比例为 {data_quality.get('regression', {}).get('exact_signal_overlap_rate', 0.0) * 100:.1f}%。Holdout 集该比例为 {data_quality.get('holdout', {}).get('exact_signal_overlap_rate', 0.0) * 100:.1f}%。回归指标用于防止代码回归，Holdout 指标更接近未见表达，但两者仍是自建数据。",
        "",
        "黄金证据指标来自独立的片段标注文件，检验召回的引用是否覆盖人工指定的支持片段。它仍然属于人工回归标注，不等同于真实专家现场审查。",
        "",
        "模型行为评测中的安全短语检查只覆盖少量明确表达，并会识别“严禁继续运行”等否定语境；被标记为人工复核的样本不能直接等同于危险建议。工具轨迹来自固定白名单编排器，不是模型自主 function calling。",
        "",
        "## 方法说明",
        "",
        "### 检索层",
        "",
        "系统比较字符级 TF-IDF、加权词面、BM25 和混合检索。混合检索结合 TF-IDF、词面和 BM25 分数。报警码和常见工业术语使用配置化同义扩展。",
        "",
        "### 推理层",
        "",
        "规则必须命中症状信号、别名或已知报警码才能进入候选。候选分数是排序分数，不是概率。系统识别否定表达，并对未知报警和报警码与子系统不一致的输入给出安全兜底或拒答。",
        "",
        "### 证据层",
        "",
        "回答中的关键判断带有片段引用。评测同时报告相关文档覆盖率、黄金证据 Recall 和黄金证据 Precision。字符串形式的引用出现率不再被当作证据正确率。",
        "",
        "## 仍需现场验证的内容",
        "",
        "- 文本知识语料、故障规则和 SIM 业务夹具是自建/人工构造资料；NASA 仅提交公开铣削实验的统计特征而非原始高频波形，AI4I 是公开合成基准；项目未接入真实维修记录、在线传感器流、PLC、MES 或 CMMS。",
        "- 规则、holdout 和黄金证据标注需要由设备工程师复核。",
        "- 在线模型行为指标只代表指定模型、提示词和仿真案例集，需在企业模型与真实设备资料上重新评估。",
        "- 真实部署仍需要权限控制、操作审计、规则审批、设备版本管理和故障升级流程。",
        "",
        "## 输出文件",
        "",
        "- eval_case_results.csv 回归案例结果",
        "- holdout_case_results.csv 独立表达 holdout 结果",
        "- ood_case_results.csv 未知输入和安全兜底结果",
        "- gold_evidence_results.csv 黄金片段引用评测",
        "- data_quality.json 查询与规则同源检查",
        "- latency_benchmark.json 重复延迟基准",
        "- retrieval_metrics.csv 核心指标",
        "- ablation_metrics.csv 检索基线对比",
        "- figures/ 评测图表",
        "- public_sensor_metrics.csv AI4I 传感器失败风险模型指标",
        "- public_sensor_predictions.csv AI4I 测试集预测",
        "- public_sensor_summary.json AI4I 汇总结果",
        "- model_behavior_summary.json 模型行为评测汇总",
        "- model_behavior_case_results.jsonl 逐例模型回答、引用、用量和工具轨迹",
        "- online_model_evaluation_report.md 真实在线评测专项报告（如已运行）",
    ]
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_report(
    output_dir: Path,
    knowledge_base: KnowledgeBase,
    evaluation: dict[str, Any],
) -> None:
    _ensure_figures(output_dir)
    if plt is not None:
        _plot_ablation(output_dir, evaluation)
        _plot_system_metrics(output_dir, evaluation)
        _plot_latency(output_dir, evaluation)
        _plot_case_categories(output_dir, evaluation)
    _write_answer_examples(output_dir)
    _write_report(output_dir, knowledge_base, evaluation)
    (output_dir / "knowledge_base_stats.json").write_text(
        json.dumps(
            {
                "documents": len(knowledge_base.documents),
                "chunks": len(knowledge_base.chunks),
                "fault_rules": len(knowledge_base.rules),
                "alarm_codes": sum(len(rule.alarm_codes) for rule in knowledge_base.rules),
                "signal_aliases": sum(
                    len(aliases)
                    for rule in knowledge_base.rules
                    for aliases in rule.signal_aliases.values()
                ),
                "chunk_output_path": knowledge_base.chunk_output_path,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

