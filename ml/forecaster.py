"""
ml/forecaster.py — Time-Series Spending Forecaster (v0.4)

Concepts you will learn here:
1. Time-Series Aggregation: turning irregular daily receipts into regular weekly buckets
2. Lag & Rolling Features (with .shift(1) so we NEVER peek at the current week!)
3. Strict Time-Based Train/Test Split (chronological split — NO random shuffling,
   preventing data leakage!)
4. Baseline Benchmarking: comparing our ML model's MAE against a simple Naive Baseline
   (real ML engineers always check if ML actually beats a simple rule!)
5. Recursive Multi-Step Forecasting: predicting the next 4 weeks (~1 month) ahead
"""

from typing import Any
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error


def _build_weekly_series(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate raw transactions into continuous Monday-start weekly spending totals."""
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce")
    work = work.dropna(subset=["date", "amount"])

    # Group by Monday-start week and fill missing weeks with 0.0
    weekly = (
        work.set_index("date")["amount"]
        .resample("W-MON", label="left", closed="left")
        .sum()
        .reset_index()
        .rename(columns={"date": "week_start", "amount": "weekly_spend"})
    )
    return weekly.sort_values("week_start").reset_index(drop=True)


def _add_time_features(weekly: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer lag, rolling, and calendar features.
    IMPORTANT: .shift(1) ensures rolling averages only use PAST weeks (zero leakage!).
    """
    feat = weekly.copy()
    s = feat["weekly_spend"]

    feat["lag_1"] = s.shift(1)
    feat["lag_2"] = s.shift(2)
    feat["lag_4"] = s.shift(4)
    feat["rolling_mean_4"] = s.shift(1).rolling(window=4, min_periods=1).mean()
    feat["rolling_std_4"] = s.shift(1).rolling(window=4, min_periods=1).std().fillna(0.0)
    feat["week_of_month"] = ((feat["week_start"].dt.day - 1) // 7) + 1
    feat["is_start_of_month"] = (feat["week_start"].dt.day <= 7).astype(int)
    feat["week_index"] = np.arange(len(feat))
    return feat


FEATURE_COLS = [
    "lag_1",
    "lag_2",
    "lag_4",
    "rolling_mean_4",
    "rolling_std_4",
    "week_of_month",
    "is_start_of_month",
    "week_index",
]


def forecast_spending(df: pd.DataFrame, horizon_weeks: int = 4) -> dict[str, Any]:
    """
    Evaluate a Gradient Boosted Time-Series Forecaster using a strict chronological
    train/test split, compare against a Naive Rolling Baseline, and forecast the next
    `horizon_weeks` weeks.
    """
    weekly = _build_weekly_series(df)
    if len(weekly) < 10:
        return {
            "ready": False,
            "weeks_available": len(weekly),
            "weeks_needed": 10,
            "message": (
                f"Need at least 10 weeks of transaction history for honest time-series "
                f"forecasting (currently have {len(weekly)} weeks)."
            ),
        }

    feat_df = _add_time_features(weekly)
    # Drop the first 4 warmup weeks where lag_4 is NaN
    model_df = feat_df.dropna(subset=["lag_1", "lag_2", "lag_4"]).reset_index(drop=True)

    # 1. STRICT CHRONOLOGICAL SPLIT (never shuffle time-series!)
    test_size = max(3, int(round(len(model_df) * 0.25)))
    train_df = model_df.iloc[:-test_size]
    test_df = model_df.iloc[-test_size:]

    X_train, y_train = train_df[FEATURE_COLS], train_df["weekly_spend"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["weekly_spend"]

    # 2. TRAIN GRADIENT BOOSTING REGRESSOR
    eval_model = GradientBoostingRegressor(
        n_estimators=80,
        max_depth=3,
        learning_rate=0.06,
        random_state=42,
    )
    eval_model.fit(X_train, y_train)
    y_pred = np.clip(eval_model.predict(X_test), 0.0, None)

    # 3. BASELINE COMPARISON: Predict each week using the prior 4-week rolling mean
    baseline_pred = test_df["rolling_mean_4"].values

    ml_mae = float(mean_absolute_error(y_test, y_pred))
    baseline_mae = float(mean_absolute_error(y_test, baseline_pred))

    nonzero_mask = y_test.values > 0
    if nonzero_mask.any():
        ml_mape = float(
            np.mean(np.abs((y_test.values[nonzero_mask] - y_pred[nonzero_mask]) / y_test.values[nonzero_mask]))
            * 100.0
        )
    else:
        ml_mape = 0.0

    backtest_df = pd.DataFrame(
        {
            "week_start": test_df["week_start"].dt.strftime("%Y-%m-%d").values,
            "actual_spend": np.round(y_test.values, 2),
            "ml_predicted": np.round(y_pred, 2),
            "baseline_predicted": np.round(baseline_pred, 2),
        }
    )

    # 4. FINAL MODEL: Refit on 100% of available historical weeks and forecast ahead
    final_model = GradientBoostingRegressor(
        n_estimators=80,
        max_depth=3,
        learning_rate=0.06,
        random_state=42,
    )
    final_model.fit(model_df[FEATURE_COLS], model_df["weekly_spend"])

    history = weekly.copy()
    future_rows = []
    for _ in range(horizon_weeks):
        next_week = history["week_start"].iloc[-1] + pd.Timedelta(days=7)
        past_vals = history["weekly_spend"].values
        row_features = pd.DataFrame(
            [
                {
                    "lag_1": float(past_vals[-1]),
                    "lag_2": float(past_vals[-2]),
                    "lag_4": float(past_vals[-4]),
                    "rolling_mean_4": float(np.mean(past_vals[-4:])),
                    "rolling_std_4": float(np.std(past_vals[-4:], ddof=1)) if len(past_vals) >= 2 else 0.0,
                    "week_of_month": int(((next_week.day - 1) // 7) + 1),
                    "is_start_of_month": int(next_week.day <= 7),
                    "week_index": int(len(history)),
                }
            ]
        )
        pred_val = float(np.clip(final_model.predict(row_features)[0], 0.0, None))
        low_band = round(max(0.0, pred_val - ml_mae), 2)
        high_band = round(pred_val + ml_mae, 2)

        future_rows.append(
            {
                "week_start": next_week.strftime("%Y-%m-%d"),
                "predicted_spend": round(pred_val, 2),
                "low_estimate": low_band,
                "high_estimate": high_band,
            }
        )
        history = pd.concat(
            [history, pd.DataFrame([{"week_start": next_week, "weekly_spend": pred_val}])],
            ignore_index=True,
        )

    forecast_df = pd.DataFrame(future_rows)
    projected_30d = round(float(forecast_df["predicted_spend"].sum()), 2)
    band_30d = round(float(ml_mae * np.sqrt(horizon_weeks)), 2)

    # Category-level monthly projection (based on recent 8-week share * projected_30d)
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce")
    recent_cutoff = work["date"].max() - pd.Timedelta(days=56)
    recent = work[work["date"] >= recent_cutoff]
    cat_totals = recent.groupby("category")["amount"].sum()
    cat_sum = float(cat_totals.sum()) or 1.0
    category_forecast = (
        pd.DataFrame(
            [
                {
                    "Category": cat,
                    "Recent Share (%)": round((val / cat_sum) * 100.0, 1),
                    "Projected Next 30d ($)": round((val / cat_sum) * projected_30d, 2),
                }
                for cat, val in cat_totals.sort_values(ascending=False).items()
            ]
        )
        .reset_index(drop=True)
    )

    return {
        "ready": True,
        "weeks_available": len(weekly),
        "train_weeks": len(train_df),
        "test_weeks": len(test_df),
        "ml_mae": round(ml_mae, 2),
        "baseline_mae": round(baseline_mae, 2),
        "ml_mape": round(ml_mape, 1),
        "beats_baseline": ml_mae <= baseline_mae,
        "projected_30d": projected_30d,
        "band_30d": band_30d,
        "weekly_history": weekly,
        "backtest_df": backtest_df,
        "forecast_df": forecast_df,
        "category_forecast": category_forecast,
    }
