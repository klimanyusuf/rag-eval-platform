"""Retrieval and answer metrics. Simple, explainable definitions, so a regression can be read by a human."""
from __future__ import annotations

import re


def recall_at_k(retrieved: list[str], relevant: tuple[str, ...], k: int) -> float:
    if not relevant:
        return 1.0
    top = set(retrieved[:k])
    return sum(1 for r in relevant if r in top) / len(relevant)


def mrr(retrieved: list[str], relevant: tuple[str, ...]) -> float:
    for i, doc in enumerate(retrieved, 1):
        if doc in relevant:
            return 1.0 / i
    return 0.0


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def answer_correct(answer: str, reference: str) -> float:
    """Share of reference tokens that appear in the answer (recall-oriented, robust to phrasing)."""
    ref = _tokens(reference)
    if not ref:
        return 1.0
    ans = set(_tokens(answer))
    return sum(1 for t in ref if t in ans) / len(ref)


def faithfulness(answer: str, context: str) -> float:
    """Share of answer tokens grounded in the retrieved context. Low values flag likely hallucination."""
    ans = _tokens(answer)
    if not ans:
        return 0.0
    ctx = set(_tokens(context))
    return sum(1 for t in ans if t in ctx) / len(ans)
