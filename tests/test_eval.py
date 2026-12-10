import json
from pathlib import Path

import pytest

from evalplat.cli import main
from evalplat.dataset import DatasetError, load_dataset
from evalplat.metrics import answer_correct, faithfulness, mrr, recall_at_k
from evalplat.regression import compare

DATA = Path(__file__).resolve().parent.parent / "data"


def test_recall_and_mrr():
    rel = ("a",)
    assert recall_at_k(["x", "a"], rel, k=1) == 0.0
    assert recall_at_k(["x", "a"], rel, k=2) == 1.0
    assert mrr(["x", "a"], rel) == 0.5
    assert mrr(["x"], rel) == 0.0


def test_answer_and_faithfulness_bounds():
    assert answer_correct("within 14 days", "14 days") == 1.0
    assert answer_correct("no idea", "14 days") == 0.0
    assert faithfulness("refunds in 14 days", "refunds are issued in 14 days") == 1.0
    assert faithfulness("sunshine and rainbows", "refunds are issued in 14 days") == 0.0


def test_dataset_version_is_content_hash(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text('{"id":"1","question":"q","relevant_doc_ids":["d"],"reference_answer":"a"}\n', encoding="utf-8")
    v1 = load_dataset(p).version
    p.write_text('{"id":"1","question":"q2","relevant_doc_ids":["d"],"reference_answer":"a"}\n', encoding="utf-8")
    assert load_dataset(p).version != v1


def test_dataset_rejects_duplicates_and_missing_fields(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"id":"1","question":"q"}\n', encoding="utf-8")
    with pytest.raises(DatasetError):
        load_dataset(p)
    p.write_text('{"id":"1","question":"q","relevant_doc_ids":[],"reference_answer":"a"}\n'
                 '{"id":"1","question":"q","relevant_doc_ids":[],"reference_answer":"a"}\n', encoding="utf-8")
    with pytest.raises(DatasetError):
        load_dataset(p)


def test_cli_baseline_then_no_regression(tmp_path):
    base = tmp_path / "base.json"
    args = ["run", "--dataset", str(DATA / "cases.jsonl"), "--corpus", str(DATA / "corpus.json"),
            "--baseline", str(base), "--report", str(tmp_path / "r.md")]
    assert main(args) == 0  # first run writes the baseline
    assert main(args) == 0  # identical run: no regression
    assert "Regressions" in (tmp_path / "r.md").read_text(encoding="utf-8")


def test_cli_detects_regression_when_a_document_goes_missing(tmp_path):
    # Baseline on the full corpus, then a "release" whose index lost the refund policy.
    base = tmp_path / "base.json"
    good = ["run", "--dataset", str(DATA / "cases.jsonl"), "--corpus", str(DATA / "corpus.json"),
            "--baseline", str(base), "--report", str(tmp_path / "r.md")]
    assert main(good) == 0
    corpus = json.loads((DATA / "corpus.json").read_text(encoding="utf-8"))
    corpus.pop("refund-policy")
    broken_corpus = tmp_path / "corpus.json"
    broken_corpus.write_text(json.dumps(corpus), encoding="utf-8")
    bad = ["run", "--dataset", str(DATA / "cases.jsonl"), "--corpus", str(broken_corpus),
           "--baseline", str(base), "--report", str(tmp_path / "r.md")]
    assert main(bad) == 1


def test_compare_flags_drop_beyond_tolerance():
    base = {"dataset_version": "v", "metrics": {"recall_at_k": 1.0, "mrr": 1.0, "answer_correct": 1.0, "faithfulness": 1.0}}
    cur = {"dataset_version": "v", "metrics": {"recall_at_k": 0.5, "mrr": 1.0, "answer_correct": 0.99, "faithfulness": 1.0}}
    flagged = {r["metric"] for r in compare(cur, base)}
    assert flagged == {"recall_at_k"}  # 0.01 drop on answer_correct is within its 0.03 tolerance


def test_compare_refuses_when_dataset_changed():
    a = {"dataset_version": "x", "metrics": {"recall_at_k": 1, "mrr": 1, "answer_correct": 1, "faithfulness": 1}}
    b = {"dataset_version": "y", "metrics": a["metrics"]}
    with pytest.raises(ValueError):
        compare(a, b)
