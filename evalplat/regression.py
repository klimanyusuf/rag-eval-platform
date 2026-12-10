"""Compare a run against a stored baseline. A metric dropping more than its tolerance is a regression."""
from __future__ import annotations

DEFAULT_TOLERANCE = {"recall_at_k": 0.02, "mrr": 0.02, "answer_correct": 0.03, "faithfulness": 0.03}


def compare(current: dict, baseline: dict, tolerance: dict[str, float] | None = None) -> list[dict]:
    tol = {**DEFAULT_TOLERANCE, **(tolerance or {})}
    if current["dataset_version"] != baseline["dataset_version"]:
        raise ValueError("dataset changed since baseline; re-baseline before comparing")
    regressions = []
    for metric, allowed in tol.items():
        before, after = baseline["metrics"][metric], current["metrics"][metric]
        if before - after > allowed:
            regressions.append({"metric": metric, "baseline": before, "current": after,
                                "drop": round(before - after, 4), "tolerance": allowed})
    return regressions
