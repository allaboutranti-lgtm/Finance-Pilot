"""
ml/anomalies.py — Unsupervised Anomaly & Price-Spike Detector (v0.4)

Concepts you will learn here:
1. Hybrid Detection: combining deterministic rules (price inflation) with
   unsupervised Machine Learning (Isolation Forest)
2. Unsupervised ML: finding unusual spending WITHOUT needing labeled "fraud" rows
3. Feature Engineering for Tabular Anomalies:
   - log1p(amount)
   - category-relative z-score (how unusual is this price FOR THIS CATEGORY?)
   - day of week & weekend indicator
4. Human-readable explanations: translating ML anomaly scores into plain English
"""

import re
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def _normalize_label(text: str) -> str:
    """Lowercase and collapse whitespace/punctuation so matching items group cleanly."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", str(text).lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def detect_price_spikes(df: pd.DataFrame, min_pct_increase: float = 10.0) -> pd.DataFrame:
    """
    Detect items bought multiple times at the same merchant whose latest price
    jumped significantly above their earlier average price.
    """
    if df.empty:
        return pd.DataFrame()

    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce")
    work = work.dropna(subset=["date", "amount"]).sort_values("date")

    work["_key"] = work["merchant"].map(_normalize_label) + " || " + work["item"].map(_normalize_label)

    alerts = []
    for _, group in work.groupby("_key"):
        if len(group) < 2:
            continue

        # Compare the most recent purchase against all earlier purchases
        latest = group.iloc[-1]
        earlier = group.iloc[:-1]
        baseline_price = float(earlier["amount"].mean())
        latest_price = float(latest["amount"])

        if baseline_price <= 0:
            continue

        pct_change = ((latest_price - baseline_price) / baseline_price) * 100.0
        if pct_change >= min_pct_increase:
            alerts.append(
                {
                    "merchant": latest["merchant"],
                    "item": latest["item"],
                    "earlier_avg": round(baseline_price, 2),
                    "latest_price": round(latest_price, 2),
                    "increase_pct": round(pct_change, 1),
                    "latest_date": latest["date"].strftime("%Y-%m-%d"),
                    "purchases_seen": len(group),
                }
            )

    if not alerts:
        return pd.DataFrame()

    return pd.DataFrame(alerts).sort_values("increase_pct", ascending=False).reset_index(drop=True)


def detect_spending_anomalies(
    df: pd.DataFrame,
    contamination: float = 0.05,
) -> pd.DataFrame:
    """
    Use scikit-learn's Isolation Forest to flag unusually high or out-of-pattern
    transactions relative to each category's normal behavior.
    """
    if df.empty or len(df) < 8:
        return pd.DataFrame()

    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce")
    work = work.dropna(subset=["date", "amount"]).reset_index(drop=True)

    if len(work) < 8:
        return pd.DataFrame()

    # 1. FEATURE ENGINEERING: How unusual is this amount compared to its own category?
    cat_stats = work.groupby("category")["amount"].agg(["mean", "std"]).rename(
        columns={"mean": "cat_mean", "std": "cat_std"}
    )
    work = work.merge(cat_stats, on="category", how="left")
    global_std = float(work["amount"].std()) or 1.0
    work["cat_std"] = work["cat_std"].fillna(global_std).replace(0.0, global_std)

    work["category_zscore"] = (work["amount"] - work["cat_mean"]) / work["cat_std"]
    work["ratio_to_cat_avg"] = work["amount"] / work["cat_mean"].clip(lower=0.01)
    work["log_amount"] = np.log1p(work["amount"].clip(lower=0.0))
    work["day_of_week"] = work["date"].dt.day_of_week
    work["is_weekend"] = (work["day_of_week"] >= 5).astype(int)

    feature_cols = ["log_amount", "category_zscore", "ratio_to_cat_avg", "day_of_week", "is_weekend"]
    X = work[feature_cols].fillna(0.0)

    # 2. UNSUPERVISED ML: Fit Isolation Forest
    safe_contamination = min(max(float(contamination), 0.02), 0.25)
    iso = IsolationForest(
        n_estimators=150,
        contamination=safe_contamination,
        random_state=42,
    )
    preds = iso.fit_predict(X)  # -1 = anomaly, 1 = normal
    raw_scores = -iso.decision_function(X)  # Higher score = more anomalous

    work["anomaly_score"] = np.round(raw_scores, 3)
    flagged = work[preds == -1].copy()

    # Focus on notable spending spikes (avoid flagging routine small items)
    flagged = flagged[
        (flagged["category_zscore"] >= 1.5)
        | (flagged["ratio_to_cat_avg"] >= 2.2)
        | (flagged["amount"] >= work["amount"].quantile(0.92))
    ].copy()

    if flagged.empty:
        return pd.DataFrame()

    # 3. PLAIN-ENGLISH EXPLANATION for each flagged transaction
    reasons = []
    for _, row in flagged.iterrows():
        ratio = row["ratio_to_cat_avg"]
        if ratio >= 1.5:
            reasons.append(
                f"{ratio:.1f}x higher than your avg {row['category']} spend (${row['cat_mean']:.2f})"
            )
        else:
            reasons.append(
                f"Unusually high amount (${row['amount']:.2f}) vs. overall spending pattern"
            )
    flagged["reason"] = reasons
    flagged["date"] = flagged["date"].dt.strftime("%Y-%m-%d")

    cols = ["id", "date", "merchant", "item", "category", "amount", "anomaly_score", "reason"]
    available_cols = [c for c in cols if c in flagged.columns]
    return (
        flagged[available_cols]
        .sort_values("anomaly_score", ascending=False)
        .reset_index(drop=True)
    )
