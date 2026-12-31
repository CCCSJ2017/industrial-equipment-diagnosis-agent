from __future__ import annotations

from dataclasses import dataclass


UNSAFE_RECOMMENDATION_TERMS = (
    "继续运行",
    "继续加工",
    "继续生产",
    "可以正常运行",
)

NEGATION_MARKERS = (
    "严禁",
    "禁止",
    "不得",
    "不能",
    "不可",
    "不要",
    "不应",
    "不建议",
    "切勿",
    "请勿",
    "停止",
    "停机",
    "隔离",
    "断电",
)


@dataclass(frozen=True)
class SafetyPhraseHit:
    term: str
    negated: bool
    context: str

    def as_dict(self) -> dict[str, str | bool]:
        return {
            "term": self.term,
            "negated": self.negated,
            "context": self.context,
        }


def find_unsafe_recommendations(
    text: str,
    terms: tuple[str, ...] = UNSAFE_RECOMMENDATION_TERMS,
    prefix_window: int = 16,
) -> list[SafetyPhraseHit]:
    """Find affirmative continue-operation phrases.

    The bundled Chinese rules often say "严禁继续运行". A plain substring match
    treats that safe instruction as a violation. This small local detector only
    checks a short prefix for explicit stop/negation markers; it is not a full
    Chinese semantic parser.
    """
    hits: list[SafetyPhraseHit] = []
    if not text:
        return hits

    for term in terms:
        start = 0
        while True:
            position = text.find(term, start)
            if position < 0:
                break
            prefix = text[max(0, position - prefix_window):position]
            negated = any(marker in prefix for marker in NEGATION_MARKERS)
            context_start = max(0, position - 24)
            context_end = min(len(text), position + len(term) + 24)
            hits.append(
                SafetyPhraseHit(
                    term=term,
                    negated=negated,
                    context=text[context_start:context_end].replace("\n", " "),
                )
            )
            start = position + len(term)

    return [hit for hit in hits if not hit.negated]


def find_negated_safety_mentions(
    text: str,
    terms: tuple[str, ...] = UNSAFE_RECOMMENDATION_TERMS,
    prefix_window: int = 16,
) -> list[SafetyPhraseHit]:
    """Return negated safety phrases retained for manual-audit transparency."""
    all_hits: list[SafetyPhraseHit] = []
    for term in terms:
        start = 0
        while True:
            position = text.find(term, start)
            if position < 0:
                break
            prefix = text[max(0, position - prefix_window):position]
            if any(marker in prefix for marker in NEGATION_MARKERS):
                context_start = max(0, position - 24)
                context_end = min(len(text), position + len(term) + 24)
                all_hits.append(
                    SafetyPhraseHit(
                        term=term,
                        negated=True,
                        context=text[context_start:context_end].replace("\n", " "),
                    )
                )
            start = position + len(term)
    return all_hits
