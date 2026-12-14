"""
tests/test_finance_pilot.py — Automated AI/ML Evaluation & Security Test Suite (v1.0)

Run anytime with:
    pytest -v

What this verifies automatically (zero paid API calls required!):
1. SQLite CRUD & model_runs experiment logging
2. Copilot SQL safety guardrails (blocks DELETE, DROP, INSERT, UPDATE, PRAGMA, ;)
3. Supervised ML quality gate (accuracy >= 65%, macro-F1 >= 60%, sanity predictions)
4. Unsupervised Isolation Forest & Price-Spike detection accuracy
5. Time-Series Forecaster beating the Naive Baseline MAE on unseen future weeks
6. FastAPI ML serving endpoints (/health, /predict-category, /anomalies, /forecast)
"""

from pathlib import Path
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import db
from api.main import app as fastapi_app
from copilot import agent
from ml import anomalies, categorizer, forecaster

DATA_DIR = Path(__file__).parent.parent / "data"
SAMPLE_HISTORY_PATH = DATA_DIR / "sample_history.csv"


def test_sqlite_crud_and_model_runs(tmp_path, monkeypatch):
    """Verify database initialization, insert, read, delete, and model run logging."""
    test_db = tmp_path / "test_finance.db"
    monkeypatch.setattr(db, "DB_PATH", test_db)

    db.init_db()
    db.add_transaction("2026-12-01", "Test Roasters", "Flat White", 5.25, "Dining", "manual")
    df = db.get_all_transactions()
    assert len(df) == 1
    assert df.iloc[0]["merchant"] == "Test Roasters"

    tx_id = int(df.iloc[0]["id"])
    db.delete_transaction(tx_id)
    assert db.get_all_transactions().empty

    db.log_model_run("categorizer", accuracy=0.81, macro_f1=0.79, training_rows=100, test_rows=25)
    runs = db.get_model_runs()
    assert len(runs) == 1
    assert runs.iloc[0]["model_name"] == "categorizer"


@pytest.mark.parametrize(
    "unsafe_sql",
    [
        "DELETE FROM transactions",
        "DROP TABLE transactions",
        "INSERT INTO transactions (date, merchant, item, amount, category) VALUES ('2026-01-01','x','y',1,'Other')",
        "UPDATE transactions SET amount = 0",
        "PRAGMA table_info(transactions)",
        "SELECT * FROM transactions; DROP TABLE transactions",
    ],
)
def test_copilot_sql_guardrails_block_writes(unsafe_sql, tmp_path, monkeypatch):
    """Defense-in-depth: Copilot SQL tool MUST block all write & multi-statement queries."""
    test_db = tmp_path / "ro_test.db"
    monkeypatch.setattr(db, "DB_PATH", test_db)
    db.init_db()
    db.add_transaction("2026-12-01", "Store", "Milk", 5.0, "Groceries", "manual")

    res = agent.run_readonly_sql(unsafe_sql)
    assert "error" in res
    assert len(db.get_all_transactions()) == 1


def test_copilot_sql_allows_valid_select(tmp_path, monkeypatch):
    """Valid read-only SELECT aggregations must return exact numbers."""
    test_db = tmp_path / "select_test.db"
    monkeypatch.setattr(db, "DB_PATH", test_db)
    db.init_db()
    db.add_transaction("2026-12-01", "Cafe", "Latte", 6.00, "Dining", "manual")
    db.add_transaction("2026-12-02", "Cafe", "Mocha", 6.50, "Dining", "manual")

    res = agent.run_readonly_sql("SELECT ROUND(SUM(amount), 2) AS total FROM transactions")
    assert "error" not in res
    assert res["rows"][0]["total"] == 12.50


def test_supervised_categorizer_quality_gate(tmp_path, monkeypatch):
    """ML quality gate: held-out Accuracy >= 65%, Macro-F1 >= 60%, and sanity checks."""
    monkeypatch.setattr(categorizer, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(categorizer, "MODEL_PATH", tmp_path / "categorizer.joblib")
    monkeypatch.setattr(categorizer, "METRICS_PATH", tmp_path / "categorizer_metrics.json")

    metrics = categorizer.train_categorizer()
    assert metrics["accuracy"] >= 0.65, f"Accuracy dropped below gate: {metrics['accuracy']}"
    assert metrics["macro_f1"] >= 0.60, f"Macro-F1 dropped below gate: {metrics['macro_f1']}"

    pred_dining, _, _ = categorizer.predict_category("SQ *STARBUCKS #4021", "Iced Coffee", 5.75)
    pred_transport, _, _ = categorizer.predict_category("SHELL OIL 5744", "Unleaded Gas", 44.00)
    pred_groceries, _, _ = categorizer.predict_category("TRADER JOES #105", "Organic Milk", 5.49)

    assert pred_dining == "Dining"
    assert pred_transport == "Transport"
    assert pred_groceries == "Groceries"


def test_anomalies_and_price_spikes_eval():
    """Verify price-inflation tracker and Isolation Forest catch known injected spikes."""
    df = pd.read_csv(SAMPLE_HISTORY_PATH)

    spikes = anomalies.detect_price_spikes(df, min_pct_increase=10.0)
    assert not spikes.empty
    assert any("milk" in item.lower() for item in spikes["item"])
    assert float(spikes.iloc[0]["increase_pct"]) >= 10.0

    outliers = anomalies.detect_spending_anomalies(df, contamination=0.05)
    assert not outliers.empty
    top_items = set(outliers.head(5)["item"].tolist())
    assert "Emergency Brake & Tire Repair" in top_items
    assert "Holiday Party Catering Haul" in top_items
    assert "Noise Cancelling Headphones" in top_items


def test_time_series_forecaster_beats_baseline():
    """Chronological backtest gate: Gradient Boosted model must beat Naive Rolling Baseline."""
    df = pd.read_csv(SAMPLE_HISTORY_PATH)
    res = forecaster.forecast_spending(df, horizon_weeks=4)

    assert res["ready"] is True
    assert res["beats_baseline"] is True
    assert res["ml_mae"] < res["baseline_mae"]
    assert res["projected_30d"] > 0
    assert len(res["forecast_df"]) == 4


def test_fastapi_ml_serving_endpoints(tmp_path, monkeypatch):
    """Verify production FastAPI endpoints return 200 OK with expected schemas."""
    test_db = tmp_path / "api_test.db"
    monkeypatch.setattr(db, "DB_PATH", test_db)
    monkeypatch.setattr(categorizer, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(categorizer, "MODEL_PATH", tmp_path / "categorizer.joblib")
    monkeypatch.setattr(categorizer, "METRICS_PATH", tmp_path / "categorizer_metrics.json")

    client = TestClient(fastapi_app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    pred = client.post(
        "/predict-category",
        json={"merchant": "Blue Bottle Coffee", "item": "Iced Latte", "amount": 6.25},
    )
    assert pred.status_code == 200
    body = pred.json()
    assert body["predicted_category"] == "Dining"
    assert len(body["top_3"]) == 3

    anom = client.get("/anomalies")
    assert anom.status_code == 200
    assert "price_spikes" in anom.json()

    fcst = client.get("/forecast")
    assert fcst.status_code == 200
    assert "ready" in fcst.json()
