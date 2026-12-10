"""A small keyword-retrieval system used as the system under test in the demo and in CI.

Replace it with your real RAG pipeline: any object with retrieve() and answer() works.
"""
from __future__ import annotations

import re


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


class KeywordRAG:
    def __init__(self, corpus: dict[str, str]) -> None:
        self.corpus = corpus

    def retrieve(self, question: str) -> list[str]:
        q = _tokens(question)
        scored = sorted(self.corpus, key=lambda d: -len(q & _tokens(self.corpus[d])))
        return scored

    def answer(self, question: str, doc_ids: list[str]) -> tuple[str, str]:
        context = " ".join(self.corpus[d] for d in doc_ids)
        q = _tokens(question)
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", context) if s]
        best = max(sentences, key=lambda s: len(q & _tokens(s)), default="")
        return best, context
