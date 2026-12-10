"""Run a system under test against a dataset and aggregate metrics.

A system is anything with `retrieve(question) -> [doc_id]` and `answer(question, doc_ids) -> (text, context)`.
"""
from __future__ import annotations

import statistics
from typing import Protocol

from .dataset import Dataset
from .metrics import answer_correct, faithfulness, mrr, recall_at_k


class SystemUnderTest(Protocol):
    def retrieve(self, question: str) -> list[str]: ...

    def answer(self, question: str, doc_ids: list[str]) -> tuple[str, str]: ...


def run_eval(dataset: Dataset, system: SystemUnderTest, corpus: dict[str, str], k: int = 3) -> dict:
    rows = []
    for case in dataset.cases:
        retrieved = system.retrieve(case.question)
        text, context = system.answer(case.question, retrieved[:k])
        rows.append({
            "id": case.id,
            "recall_at_k": recall_at_k(retrieved, case.relevant_doc_ids, k),
            "mrr": mrr(retrieved, case.relevant_doc_ids),
            "answer_correct": answer_correct(text, case.reference_answer),
            "faithfulness": faithfulness(text, context),
            "answer": text,
        })
    metrics = {m: round(statistics.fmean(r[m] for r in rows), 4)
               for m in ("recall_at_k", "mrr", "answer_correct", "faithfulness")}
    return {"dataset": dataset.name, "dataset_version": dataset.version, "k": k,
            "metrics": metrics, "cases": rows}
