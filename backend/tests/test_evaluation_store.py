"""Evaluation persistence (Slide 13, stage 7 -> D2).

The harness writes JSON unconditionally; Postgres is a best-effort mirror.
These tests pin the flattening contract and the degraded-mode behaviour.
"""

import eval_store


PAYLOAD = {
    "top_k": 3,
    "split": "test",
    "model_available": True,
    "context_capable": True,
    "on": {
        "n": 15,
        "exact_match": 14,
        "bleu": {"bleu": 88.7},
        "rougeL": {"rougeL_f1_mean": 0.9867},
    },
    "off": {
        "n": 15,
        "exact_match": 14,
        "bleu": {"bleu": 88.7},
        "rougeL": {"rougeL_f1_mean": 0.9867},
    },
    "paired_bleu": {"mean_delta": 0.0},
}


def test_summarise_flattens_metrics():
    row = eval_store.summarise(
        PAYLOAD, "rag_ablation", "eval/results/rag_ablation.json"
    )
    assert row["run_name"] == "rag_ablation"
    assert row["split"] == "test"
    assert row["top_k"] == 3
    assert row["n"] == 15
    assert row["model_available"] is True
    assert row["context_capable"] is True
    assert row["exact_match_on"] == 14
    assert row["exact_match_off"] == 14
    assert row["bleu_on"] == 88.7
    assert row["bleu_off"] == 88.7
    assert row["rouge_on"] == 0.9867
    assert row["rouge_off"] == 0.9867
    assert row["delta_bleu"] == 0.0
    assert row["artifact_path"].endswith("rag_ablation.json")
    assert row["payload"] is PAYLOAD


def test_summarise_tolerates_missing_blocks():
    row = eval_store.summarise({}, "unit")
    assert row["n"] is None
    assert row["bleu_on"] is None
    assert row["rouge_on"] is None
    assert row["delta_bleu"] is None
    assert row["payload"] == {}


def test_persist_run_returns_false_when_db_down():
    # conftest points DATABASE_URL at 127.0.0.1:1, so the insert must fail
    # without raising into the caller.
    assert eval_store.persist_run_sync(PAYLOAD, "unit") is False


def test_persist_run_respects_disable(monkeypatch):
    monkeypatch.setenv("ISL_EVAL_PERSIST", "0")
    assert eval_store.persist_run_sync(PAYLOAD, "unit") is False


def test_evaluation_runs_endpoint_reports_unavailable_db(client):
    response = client.get("/api/evaluation/runs")
    assert response.status_code == 200
    body = response.json()
    assert body["runs"] == []
    assert body["total"] == 0
    assert "error" in body or "note" in body
