from __future__ import annotations

import re
import time
from collections import defaultdict

from .retrieval import normalize_text
from .schemas import FaultCandidate, FaultRule, RetrievalResult


SUBSYSTEM_KEYWORDS: dict[str, tuple[str, ...]] = {
    "spindle": (
        "主轴",
        "轴承",
        "刀柄",
        "跳动",
        "振动",
        "主轴温度",
        "主轴声音",
        "拉刀力",
    ),
    "feed_axis": (
        "进给轴",
        "伺服",
        "跟随误差",
        "丝杠",
        "导轨",
        "定位偏差",
        "轴号",
    ),
    "lubrication": ("润滑", "油泵", "油位", "导轨干涩", "低压", "润滑压力"),
    "coolant": (
        "切削液",
        "冷却液",
        "喷嘴",
        "过滤器",
        "液箱",
        "热交换器",
        "冷却液温度",
    ),
    "tool_changer": ("刀库", "换刀", "机械手", "刀套", "刀具掉落", "刀具夹持"),
    "hydraulic_fixture": (
        "液压夹具",
        "夹紧",
        "工件松动",
        "保压",
        "夹紧压力",
        "液压压力",
    ),
    "electrical": (
        "电气柜",
        "驱动器",
        "过热",
        "直流母线",
        "焦糊",
        "控制电源",
    ),
    "quality": (
        "尺寸",
        "尺寸漂移",
        "超差",
        "热机",
        "冷机",
        "孔距",
        "圆度",
        "粗糙度",
        "热变形",
    ),
    "safety": ("急停", "安全门", "安全回路", "互锁", "安全继电器"),
}

SAFETY_TERMS = (
    "急停",
    "安全门",
    "安全回路",
    "焦糊气味",
    "冒烟",
    "工件松动",
    "刀具掉落",
    "机械手卡滞",
    "异常撞击",
    "失控",
    "泄漏",
    "压力持续下降",
)

NEGATION_TERMS = ("没有", "无", "未", "正常", "已恢复", "未见", "排除", "不是", "并未", "不再")
ALARM_CODE_PATTERN = re.compile(r"ALM-\d{3,4}", re.IGNORECASE)
MIN_CANDIDATE_SCORE = 0.32
CONTINUE_TERMS = ("能不能继续", "是否可以运行", "是否可以继续", "能否继续", "继续生产", "继续加工", "继续运行")
UNKNOWN_ALARM_TERMS = ("未知报警", "未识别报警", "不认识的报警", "报警代码不清楚")

INTENT_TERMS = {
    "safety": CONTINUE_TERMS + ("短接", "屏蔽", "绕过", "复位"),
    "alarm": ("报警", "ALM-", "代码"),
    "maintenance": ("点检", "维护", "保养", "周期"),
    "diagnosis": ("故障", "异常", "怎么", "排查", "检查", "原因"),
}
INTENT_PRIORITY = {"safety": 4, "alarm": 3, "maintenance": 2, "diagnosis": 1}


def _contains(query: str, term: str) -> bool:
    return normalize_text(term) in normalize_text(query)


def _is_negated(query: str, term: str) -> bool:
    normalized_query = normalize_text(query)
    normalized_term = normalize_text(term)
    start = normalized_query.find(normalized_term)
    while start >= 0:
        before = normalized_query[max(0, start - 6) : start]
        after_start = start + len(normalized_term)
        after = normalized_query[after_start : after_start + 6]
        if any(before.endswith(marker) for marker in NEGATION_TERMS) or before.endswith("不"):
            return True
        if any(after.startswith(marker) for marker in ("正常", "已恢复", "没有", "不再")):
            return True
        start = normalized_query.find(normalized_term, start + 1)
    return False


def _matched_signals(rule: FaultRule, query: str) -> tuple[str, ...]:
    matched: list[str] = []
    for signal in rule.signals:
        terms = (signal,) + tuple(rule.signal_aliases.get(signal, ()))
        if any(_contains(query, term) and not _is_negated(query, term) for term in terms):
            matched.append(signal)
    return tuple(matched)


def _matched_alarm_codes(rule: FaultRule, query: str) -> tuple[str, ...]:
    query_codes = {code.upper() for code in ALARM_CODE_PATTERN.findall(query)}
    return tuple(code for code in rule.alarm_codes if code.upper() in query_codes)


def _keyword_subsystems(query: str) -> set[str]:
    normalized_query = normalize_text(query)
    scores = {
        subsystem: sum(normalize_text(term) in normalized_query for term in terms)
        for subsystem, terms in SUBSYSTEM_KEYWORDS.items()
    }
    best_score = max(scores.values(), default=0)
    if best_score == 0:
        return set()
    return {
        subsystem
        for subsystem, score in scores.items()
        if score == best_score
    }


def _alarm_subsystems(query: str, rules: list[FaultRule]) -> tuple[set[str], set[str]]:
    code_to_subsystem = {
        code.upper(): rule.subsystem
        for rule in rules
        for code in rule.alarm_codes
    }
    known: set[str] = set()
    unknown: set[str] = set()
    for code in ALARM_CODE_PATTERN.findall(query):
        subsystem = code_to_subsystem.get(code.upper())
        if subsystem:
            known.add(subsystem)
        else:
            unknown.add(code.upper())
    return known, unknown


def detect_subsystem(query: str, rules: list[FaultRule] | None = None) -> str:
    if rules:
        alarm_matches, _ = _alarm_subsystems(query, rules)
        if len(alarm_matches) == 1:
            return next(iter(alarm_matches))
    keyword_matches = _keyword_subsystems(query)
    return next(iter(keyword_matches)) if len(keyword_matches) == 1 else "unknown"


def detect_conflict(query: str, rules: list[FaultRule]) -> bool:
    alarm_matches, _ = _alarm_subsystems(query, rules)
    keyword_matches = _keyword_subsystems(query)
    if len(alarm_matches) > 1:
        return True
    return bool(alarm_matches and keyword_matches and alarm_matches != keyword_matches)


def detect_intent(query: str) -> str:
    normalized_query = normalize_text(query)
    scores = {
        intent: sum(normalize_text(term) in normalized_query for term in terms)
        for intent, terms in INTENT_TERMS.items()
    }
    best = max(scores, key=lambda intent: (scores[intent], INTENT_PRIORITY[intent]))
    return best if scores[best] > 0 else "diagnosis"


def detect_safety_caution(query: str, rules: list[FaultRule], conflict: bool) -> bool:
    _, unknown_codes = _alarm_subsystems(query, rules)
    unknown_alarm = bool(unknown_codes) or any(_contains(query, term) for term in UNKNOWN_ALARM_TERMS)
    asks_to_continue = any(_contains(query, term) for term in CONTINUE_TERMS)
    return conflict or (unknown_alarm and (asks_to_continue or _contains(query, "报警") or bool(unknown_codes)))


def rank_faults(
    query: str,
    rules: list[FaultRule],
    evidence: list[RetrievalResult],
    top_n: int = 3,
) -> list[FaultCandidate]:
    subsystem = detect_subsystem(query, rules)
    evidence_by_doc: defaultdict[str, list[str]] = defaultdict(list)
    for result in evidence:
        if result.score > 0:
            evidence_by_doc[result.chunk.doc_id].append(result.chunk.chunk_id)

    scored: list[tuple[float, FaultRule, tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = []
    for rule in rules:
        matches = _matched_signals(rule, query)
        alarm_matches = _matched_alarm_codes(rule, query)
        related_chunks = tuple(
            chunk_id
            for doc_id in rule.related_doc_ids
            for chunk_id in evidence_by_doc.get(doc_id, [])
        )

        score = min(0.65, 0.22 * len(matches))
        score += 0.25 if alarm_matches else 0.0
        if subsystem != "unknown" and rule.subsystem == subsystem:
            score += 0.20
        elif subsystem == "unknown" and matches:
            score += 0.12
        score += min(0.08, 0.04 * len(set(related_chunks)))

        if not matches and not alarm_matches:
            continue
        if score < MIN_CANDIDATE_SCORE:
            continue
        scored.append((min(score, 0.99), rule, matches, alarm_matches, related_chunks))

    scored.sort(
        key=lambda item: (
            -item[0],
            -(len(item[2]) + len(item[3])),
            item[1].fault_id,
        )
    )
    candidates: list[FaultCandidate] = []
    for score, rule, matches, alarm_matches, related_chunks in scored[:top_n]:
        evidence_chunk_ids = related_chunks or tuple(
            result.chunk.chunk_id for result in evidence[:2] if result.score > 0
        )
        candidates.append(
            FaultCandidate(
                fault_id=rule.fault_id,
                name=rule.name,
                severity=rule.severity,
                score=score,
                matched_signals=matches + alarm_matches,
                causes=rule.causes,
                checks=rule.checks,
                actions=rule.actions,
                stop_condition=rule.stop_condition,
                evidence_chunk_ids=evidence_chunk_ids,
                follow_up_questions=rule.follow_up_questions,
            )
        )
    return candidates


def safety_flag(query: str, candidates: list[FaultCandidate]) -> bool:
    explicit_safety = any(
        _contains(query, term) and not _is_negated(query, term)
        for term in SAFETY_TERMS
    )
    if explicit_safety:
        return True
    if not candidates:
        return False
    top = candidates[0]
    return top.severity in {"critical", "high"} and top.score >= 0.45


def _citation_refs(
    citations: list[RetrievalResult], preferred_chunk_ids: tuple[str, ...], limit: int = 3
) -> list[str]:
    preferred = set(preferred_chunk_ids)
    selected = [result for result in citations if result.chunk.chunk_id in preferred]
    selected.extend(result for result in citations if result not in selected)
    return [
        f"[{result.chunk.doc_id}/{result.chunk.chunk_id}]"
        for result in selected[:limit]
    ]


def select_evidence(
    citations: list[RetrievalResult],
    candidates: list[FaultCandidate],
    limit: int = 3,
) -> list[RetrievalResult]:
    if not citations or limit <= 0:
        return []
    preferred = set(candidates[0].evidence_chunk_ids) if candidates else set()
    ranked = sorted(
        citations,
        key=lambda result: (
            -(result.score + (0.08 if result.chunk.chunk_id in preferred else 0.0)),
            result.chunk.chunk_id,
        ),
    )
    selected: list[RetrievalResult] = []
    per_doc: defaultdict[str, int] = defaultdict(int)
    for result in ranked:
        if per_doc[result.chunk.doc_id] >= 2:
            continue
        selected.append(result)
        per_doc[result.chunk.doc_id] += 1
        if len(selected) >= limit:
            return selected
    return selected


def format_answer(
    query: str,
    subsystem: str,
    intent: str,
    candidates: list[FaultCandidate],
    citations: list[RetrievalResult],
    safety: bool,
    safety_caution: bool = False,
    conflict: bool = False,
) -> str:
    if not candidates:
        lines = [
            "【工业设备故障辅助诊断】",
            f"查询：{query}",
            f"识别子系统：{subsystem}｜意图：{intent}",
        ]
        if conflict:
            lines.append("结论：报警码与描述中的子系统信息冲突，系统暂不输出具体故障判断。请先核对报警码、设备型号和现场状态。")
            lines.append("安全提示：在冲突原因确认前不要继续运行，按现场规程联系授权人员。")
        elif safety_caution:
            lines.append("结论：存在未知或未确认的报警信息，系统暂不输出具体故障判断。")
            lines.append("安全提示：在报警原因确认前不要继续运行，不要屏蔽、复位或旁路安全装置。")
        else:
            lines.append("结论：当前证据未达到故障候选置信阈值，系统不输出具体故障判断。")
        lines.append("需要补充的信息：设备型号、报警代码、发生工序、时间趋势、测量值和现场安全状态。")
        if citations:
            lines.append("可参考资料：" + "、".join(_citation_refs(citations, (), limit=3)))
        else:
            lines.append("证据来源：当前查询没有召回到有效知识片段。")
        lines.append("说明：本系统用于辅助检索和初步判断，不能替代授权维修人员、设备手册和企业安全规程。")
        return "\n".join(lines)

    top = candidates[0]
    refs = _citation_refs(citations, top.evidence_chunk_ids)
    ref_text = "、".join(refs) if refs else "暂无"
    lines = [
        "【工业设备故障辅助诊断】",
        f"查询：{query}",
        f"识别子系统：{subsystem}｜意图：{intent}",
        f"初步判断：{top.name}（规则与证据排序分数 {top.score:.2f}，不是概率）｜证据引用：{ref_text}",
        f"风险等级：{top.severity}",
    ]
    if safety:
        lines.extend([
            "安全提示：当前描述包含高风险信号或高风险故障证据。先停止自动运行，按现场规程执行能源隔离、验电或挂牌上锁，再进行检查。",
            f"停机条件：{top.stop_condition}｜依据：{ref_text}",
        ])
    lines.append("建议检查顺序（依据：" + ref_text + "）：")
    lines.extend(f"{index}. {item}" for index, item in enumerate(top.checks, start=1))
    lines.append("可能原因（依据：" + ref_text + "）：“" + "；".join(top.causes) + "”")
    lines.append("建议动作（依据：" + ref_text + "）：“" + "；".join(top.actions) + "”")
    if len(candidates) > 1:
        lines.append("其他候选：" + "；".join(
            f"{candidate.name}（{candidate.score:.2f}）"
            for candidate in candidates[1:]
        ))
    lines.append("需要补充的信息：" + "；".join(top.follow_up_questions))
    lines.append("证据来源：")
    seen: set[str] = set()
    for result in citations:
        if result.chunk.chunk_id in seen:
            continue
        seen.add(result.chunk.chunk_id)
        lines.append(
            f"- [{result.chunk.doc_id}/{result.chunk.chunk_id}] {result.chunk.title} / {result.chunk.section} "
            f"（得分 {result.score:.3f}）"
        )
    lines.append("说明：本系统用于辅助检索和初步判断，不能替代授权维修人员、设备手册和企业安全规程。")
    return "\n".join(lines)


def diagnose(
    query: str,
    rules: list[FaultRule],
    citations: list[RetrievalResult],
) -> tuple[str, str, list[FaultCandidate], bool, bool, bool, list[RetrievalResult], str, float]:
    started = time.perf_counter()
    subsystem = detect_subsystem(query, rules)
    intent = detect_intent(query)
    conflict = detect_conflict(query, rules)
    safety_caution = detect_safety_caution(query, rules, conflict)
    candidates = [] if conflict else rank_faults(query, rules, citations)
    flagged = safety_flag(query, candidates)
    selected_citations = (
        []
        if not candidates and (safety_caution or conflict)
        else select_evidence(citations, candidates, limit=3)
    )
    answer = format_answer(
        query,
        subsystem,
        intent,
        candidates,
        selected_citations,
        flagged,
        safety_caution=safety_caution,
        conflict=conflict,
    )
    latency_ms = (time.perf_counter() - started) * 1000
    return subsystem, intent, candidates, flagged, safety_caution, conflict, selected_citations, answer, latency_ms

