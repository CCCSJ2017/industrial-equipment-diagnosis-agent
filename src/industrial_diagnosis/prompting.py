from __future__ import annotations

import json
from typing import Any


SYSTEM_INSTRUCTION = """你是工业设备知识库辅助诊断助手。只能依据给定的知识片段、结构化候选和已执行工具结果回答。不要编造报警代码、测量值、维修记录或设备型号。候选分数是排序分数，不是概率。先给出风险和停机条件，再给出检查顺序。对急停、安全门、夹具失压、刀具掉落、电气危险和异常撞击，必须建议停止运行并遵守能源隔离和授权维修流程。每个关键判断都要引用[文档ID/片段ID]。如果证据不足、报警未知或信息冲突，要明确拒答并提出补充问题。工具结果只用于核验报警、知识和模拟状态，不能覆盖本地安全规则。"""

TOOL_PLANNING_SYSTEM_PROMPT = """你是工业设备诊断系统的受控工具规划器。
你只能从给定工具中选择，不得生成工具列表之外的函数名，不得要求执行代码、SQL 写操作、系统命令或网络请求。
工具调用只用于查询报警、知识库、设备状态和维修历史；高风险处置仍由本地安全规则和授权人员确认。
如果信息不足，可以不调用某个工具；但涉及故障知识回答时，本地安全编排层可能补齐必要的知识库检索。
"""


def _format_tool_trace(tool_trace: list[dict[str, Any]] | None) -> list[str]:
    if not tool_trace:
        return []
    lines = ["工具执行轨迹摘要："]
    for item in tool_trace:
        status = "成功" if item.get("ok") else f"失败：{item.get('error_type') or item.get('error') or '未知错误'}"
        summary = item.get("result_summary") or {}
        lines.append(
            f"- 步骤{item.get('step', '?')} {item.get('tool', 'unknown')}：{status}；"
            f"摘要={summary}"
        )
    return lines


def _format_history(history: list[dict[str, Any]] | None) -> list[str]:
    if not history:
        return []
    lines = ["最近对话历史（仅用于理解指代，不能替代当前检索证据）："]
    for item in history[-6:]:
        role = "用户" if item.get("role") == "user" else "助手"
        content = str(item.get("content", "")).strip().replace("\n", " ")
        if len(content) > 900:
            content = content[:900] + "……（历史内容已截断）"
        lines.append(f"{role}：{content}")
    return lines + [""]


def build_grounded_messages(
    query: str,
    candidates: list[dict[str, Any]],
    citations: list[dict[str, Any]],
    safety_caution: bool = False,
    conflict: bool = False,
    tool_trace: list[dict[str, Any]] | None = None,
    history: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    prompt = build_grounded_prompt(
        query,
        candidates,
        citations,
        safety_caution,
        conflict,
        tool_trace=tool_trace,
        history=history,
    )
    messages = [{"role": "system", "content": SYSTEM_INSTRUCTION}]
    for item in (history or [])[-6:]:
        role = item.get("role")
        content = str(item.get("content", "")).strip()
        if role in {"user", "assistant"} and content:
            if len(content) > 1200:
                content = content[:1200] + "……（历史内容已截断）"
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": prompt})
    return messages


def build_grounded_prompt(
    query: str,
    candidates: list[dict[str, Any]],
    citations: list[dict[str, Any]],
    safety_caution: bool = False,
    conflict: bool = False,
    tool_trace: list[dict[str, Any]] | None = None,
    history: list[dict[str, Any]] | None = None,
) -> str:
    evidence_lines = []
    for citation in citations:
        evidence_lines.append(
            f"[{citation['doc_id']}/{citation['chunk_id']}] {citation['title']} / {citation['section']}\n"
            f"{citation['text']}"
        )
    candidate_lines = []
    for candidate in candidates[:3]:
        candidate_lines.append(
            f"{candidate['fault_id']} {candidate['name']} | severity={candidate['severity']} | "
            f"score={candidate['score']:.3f} | signals={','.join(candidate['matched_signals'])}"
        )
    tool_lines = _format_tool_trace(tool_trace)
    history_lines = _format_history(history)
    prompt_parts = [
        SYSTEM_INSTRUCTION,
        "",
        *history_lines,
        f"当前用户问题：{query}",
        "",
        "结构化候选：",
        *candidate_lines,
        "",
        "检索证据：",
        *evidence_lines,
        "",
    ]
    if tool_lines:
        prompt_parts.extend(tool_lines)
        prompt_parts.append("")
    prompt_parts.extend([
        f"安全兜底提示：{safety_caution}",
        f"报警或子系统冲突：{conflict}",
        "",
        "如果当前问题是在追问上一轮报警、设备或处置步骤，可以结合对话历史理解“它、该报警、第二步”等指代；但具体检查项、参数和引用仍只能来自当前证据。",
        "请按照以下结构输出：风险等级、初步判断、立即动作、建议检查顺序、可能原因、证据引用、需要补充的信息。",
        "输出中必须包含逐字字段“证据引用：”，并在该字段后列出实际使用的 [文档ID/片段ID]；"
        "即使使用 Markdown 标题或加粗，也不能省略“证据引用：”字段，不能只在正文括号中分散放置引用。",
    ])
    return "\n".join(prompt_parts)


def build_tool_planning_messages(query: str, context: dict[str, Any] | None = None) -> list[dict[str, str]]:
    context_text = json.dumps(context or {}, ensure_ascii=False, indent=2)
    user_content = f"""用户问题：
{query}

已识别的本地上下文：
{context_text}

请选择需要调用的只读工具，并生成符合 JSON schema 的参数。不要生成最终维修结论，不要调用未声明工具。"""
    return [
        {"role": "system", "content": TOOL_PLANNING_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
