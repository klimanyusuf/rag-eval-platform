"""Versioned eval datasets. The version is a content hash, so a changed question set is always a new version."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    relevant_doc_ids: tuple[str, ...]
    reference_answer: str


@dataclass(frozen=True)
class Dataset:
    name: str
    version: str
    cases: tuple[Case, ...]


class DatasetError(ValueError):
    pass


def load_dataset(path: str | Path) -> Dataset:
    p = Path(path)
    raw = p.read_text(encoding="utf-8")
    cases: list[Case] = []
    seen: set[str] = set()
    for n, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        for field in ("id", "question", "relevant_doc_ids", "reference_answer"):
            if field not in row:
                raise DatasetError(f"{p.name}:{n} missing '{field}'")
        if row["id"] in seen:
            raise DatasetError(f"{p.name}:{n} duplicate id {row['id']}")
        seen.add(row["id"])
        cases.append(Case(row["id"], row["question"], tuple(row["relevant_doc_ids"]), row["reference_answer"]))
    if not cases:
        raise DatasetError("dataset is empty")
    version = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return Dataset(p.stem, version, tuple(cases))
