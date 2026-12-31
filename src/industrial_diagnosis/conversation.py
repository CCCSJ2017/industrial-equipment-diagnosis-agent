from __future__ import annotations

import re
from typing import Any

ALARM_PATTERN = re.compile(r"ALM-[0-9A-Z-]{1,20}", re.IGNORECASE)
FOLLOWUP_MARKERS = (
    "它",
    "这个",
    "该报警",
    "该故障",
    "刚才",
    "上面",
    "前面",
    "继续",
    "然后",
    "下一步",
    "第二步",
    "第三步",
    "怎么处理",
    "怎么排查",
    "检查什么",
    "如何复位",
    "什么原因",
)


def is_followup_query(query: str) -> bool:
    text = str(query or "").strip()
    if not text:
        return False
    if ALARM_PATTERN.search(text):
        return False
    return len(text) <= 60 or any(marker in text for marker in FOLLOWUP_MARKERS)


def resolve_contextual_query(
    query: str,
    history: list[dict[str, Any]] | None,
    context: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Expand a short coreference follow-up using the previous user question.

    This is deliberately deterministic. It avoids sending an isolated phrase
    such as "第二步呢" to retrieval while keeping the rewrite auditable.
    """
    original = str(query or "").strip()
    context = context or {}
    if not original or not is_followup_query(original):
        return original, {"rewritten": False, "reason": "self_contained_query"}

    previous_user = ""
    for item in reversed(history or []):
        if item.get("role") == "user" and str(item.get("content", "")).strip():
            previous_user = str(item["content"]).strip()
            break

    alarm_codes = context.get("alarm_codes") or []
    if isinstance(alarm_codes, str):
        alarm_codes = [alarm_codes]
    alarm_text = " ".join(str(code) for code in alarm_codes if code)
    equipment_id = str(context.get("equipment_id") or "").strip()
    subsystem = str(context.get("subsystem") or "").strip()

    prefix_parts = []
    if previous_user and previous_user != original:
        prefix_parts.append(previous_user[:500])
    if alarm_text and alarm_text not in previous_user:
        prefix_parts.append(alarm_text)
    if equipment_id and equipment_id not in previous_user:
        prefix_parts.append(equipment_id)
    if subsystem and subsystem not in previous_user:
        prefix_parts.append(f"子系统 {subsystem}")

    if not prefix_parts:
        return original, {"rewritten": False, "reason": "no_previous_context"}

    expanded = f"{' '.join(prefix_parts)}\n后续追问：{original}"
    return expanded, {
        "rewritten": True,
        "reason": "coreference_or_short_followup",
        "previous_user_query": previous_user[:500],
        "alarm_codes": list(alarm_codes),
        "equipment_id": equipment_id,
        "subsystem": subsystem,
    }
