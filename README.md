# rag-eval-platform

A CI gate for RAG systems. It runs a versioned question set against your pipeline, computes retrieval and answer metrics, compares them with a stored baseline, and fails the build when quality drops.

## Why it exists

Teams change chunking, embeddings and prompts and find out weeks later that answers got worse. Evals that live in a notebook do not stop merges. This tool makes quality a gate, the same way tests are.

## Metrics

| Metric | Measures | Note |
|---|---|---|
| recall@k | Relevant docs in the top k | Retrieval |
| MRR | Rank of the first relevant doc | Retrieval |
| answer_correct | Share of reference tokens in the answer | Recall-oriented, phrasing-tolerant |
| faithfulness | Share of answer tokens found in the retrieved context | Low values flag hallucination |

These are deliberately simple and explainable. They are not a replacement for human review or an LLM judge. They catch regressions cheaply and in CI.

## Run

```bash
pip install -r requirements.txt
pytest -q
python -m evalplat.cli run --dataset data/cases.jsonl --corpus data/corpus.json \
  --baseline baselines/main.json --report eval-report.md
```

Exit codes: `0` no regression, `1` regression, `2` dataset or usage error.

To accept a new level of quality, run with `--update-baseline` and commit the baseline in the same pull request as the change, so reviewers see the trade-off.

## Plugging in your system

Implement two methods, `retrieve(question)` and `answer(question, doc_ids)`, and pass the object to `run_eval`. `evalplat/reference_system.py` is a worked example.

## Design decisions

- **Dataset version is a content hash.** A baseline can only be compared with the dataset it was measured on. Changing the questions forces a re-baseline.
- **Tolerances per metric.** Small noise should not fail a build, but a real drop should.

## Limits

- The reference system is keyword-based. Its scores show the harness works; they say nothing about a real model.
- Token-overlap faithfulness misses paraphrased hallucinations. An LLM-as-judge or NLI check would be the next step.
- The dataset here is six questions. A real suite needs hundreds, drawn from production queries.
