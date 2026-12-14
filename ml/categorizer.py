"""
ml/categorizer.py — Local Supervised Machine Learning Auto-Categorizer (v0.3)

Concepts you will learn here:
1. Feature Engineering:
   - Turning text ("merchant + item") into numerical vectors with TF-IDF
   - Scaling dollar amounts with log1p + StandardScaler (handles $3 vs $150 cleanly)
2. Scikit-learn Pipeline + ColumnTransformer:
   - Bundles preprocessing + model together so training & prediction never mismatch
3. Honest Evaluation:
   - Stratified Train (80%) / Test (20%) split
   - Accuracy, Macro-F1 score, per-category Precision/Recall, and Confusion Matrix
4. Explainability:
   - Inspecting learned Logistic Regression weights to see which words predict each category
5. Model Persistence:
   - Saving and loading the trained model with joblib (fast, free local inference!)
"""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

PROJECT_ROOT = Path(__file__).parent.parent
SEED_DATA_PATH = PROJECT_ROOT / "data" / "training_seed.csv"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "categorizer.joblib"
METRICS_PATH = MODELS_DIR / "categorizer_metrics.json"


def _prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create the exact feature columns expected by our ML pipeline."""
    out = pd.DataFrame()
    merchant = df["merchant"].fillna("").astype(str).str.strip()
    item = df["item"].fillna("").astype(str).str.strip()
    out["text"] = (merchant + " " + item).str.lower()
    out["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0).clip(lower=0.0)
    return out


def build_training_dataframe(user_df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, int, int]:
    """
    Combine our starter seed dataset with the user's real SQLite transactions.
    Returns (combined_df, seed_count, user_count).
    """
    seed_df = pd.read_csv(SEED_DATA_PATH)[["merchant", "item", "amount", "category"]]
    seed_count = len(seed_df)

    user_count = 0
    if user_df is not None and not user_df.empty:
        clean_user = (
            user_df[["merchant", "item", "amount", "category"]]
            .dropna(subset=["merchant", "item", "amount", "category"])
            .copy()
        )
        user_count = len(clean_user)
        combined = pd.concat([seed_df, clean_user], ignore_index=True)
    else:
        combined = seed_df.copy()

    combined["category"] = combined["category"].astype(str).str.strip()
    return combined, seed_count, user_count


def _build_pipeline() -> Pipeline:
    """Build a scikit-learn Pipeline combining TF-IDF text + scaled log(amount)."""
    numeric_transformer = Pipeline(
        steps=[
            ("log1p", FunctionTransformer(np.log1p, validate=False)),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "text",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    lowercase=True,
                    sublinear_tf=True,
                    min_df=1,
                ),
                "text",
            ),
            ("amount", numeric_transformer, ["amount"]),
        ],
        transformer_weights={"text": 2.0, "amount": 0.5},
    )

    return Pipeline(
        steps=[
            ("features", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    alpha=0.4,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def train_categorizer(user_df: pd.DataFrame | None = None) -> dict[str, Any]:
    """
    Train, evaluate, and save the local transaction auto-categorizer.
    Returns a dictionary with metrics, per-category report, confusion matrix,
    and top learned keywords per category.
    """
    df, seed_count, user_count = build_training_dataframe(user_df)

    # Filter out rare classes with < 2 samples so stratified splitting always succeeds
    class_counts = df["category"].value_counts()
    valid_classes = class_counts[class_counts >= 2].index
    df = df[df["category"].isin(valid_classes)].reset_index(drop=True)

    X = _prepare_features(df)
    y = df["category"]

    # 1. HONEST EVALUATION: Hold out 20% of transactions as unseen test data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    eval_pipeline = _build_pipeline()
    eval_pipeline.fit(X_train, y_train)
    y_pred = eval_pipeline.predict(X_test)

    accuracy = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    labels = sorted(y.unique().tolist())
    report_dict = classification_report(
        y_test, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    per_class = [
        {
            "category": lbl,
            "precision": round(report_dict[lbl]["precision"], 3),
            "recall": round(report_dict[lbl]["recall"], 3),
            "f1_score": round(report_dict[lbl]["f1-score"], 3),
            "test_samples": int(report_dict[lbl]["support"]),
        }
        for lbl in labels
    ]

    cm = confusion_matrix(y_test, y_pred, labels=labels).tolist()

    # 2. FINAL MODEL: Retrain on 100% of available data for best live predictions!
    final_pipeline = _build_pipeline()
    final_pipeline.fit(X, y)

    # 3. EXPLAINABILITY: Extract top learned words for each category
    top_words = _extract_top_words(final_pipeline, top_k=6)

    # 4. SAVE ARTIFACTS TO DISK
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, MODEL_PATH)

    metrics = {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "total_rows": len(df),
        "seed_rows": seed_count,
        "user_rows": user_count,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "labels": labels,
        "per_class": per_class,
        "confusion_matrix": cm,
        "top_words": top_words,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def _extract_top_words(pipeline: Pipeline, top_k: int = 6) -> dict[str, list[str]]:
    """Inspect Logistic Regression weights to show the strongest words per category."""
    preprocessor: ColumnTransformer = pipeline.named_steps["features"]
    tfidf: TfidfVectorizer = preprocessor.named_transformers_["text"]
    clf: LogisticRegression = pipeline.named_steps["classifier"]

    feature_names = tfidf.get_feature_names_out()
    n_text_features = len(feature_names)

    top_by_class: dict[str, list[str]] = {}
    for class_idx, class_name in enumerate(clf.classes_):
        text_weights = clf.coef_[class_idx][:n_text_features]
        top_indices = np.argsort(text_weights)[-top_k:][::-1]
        top_by_class[str(class_name)] = [str(feature_names[i]) for i in top_indices]
    return top_by_class


def model_exists() -> bool:
    """Check whether a trained categorizer model exists on disk."""
    return MODEL_PATH.exists()


def load_saved_metrics() -> dict[str, Any] | None:
    """Load the most recent evaluation report if available."""
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def predict_category(
    merchant: str,
    item: str,
    amount: float = 10.0,
    top_k: int = 3,
) -> tuple[str, float, list[tuple[str, float]]]:
    """
    Predict the spending category for a transaction using the saved local ML model.
    Returns (best_category, best_confidence, [(category, probability), ...]).
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "No trained model found yet. Train the ML Categorizer first!"
        )

    pipeline: Pipeline = joblib.load(MODEL_PATH)
    sample_df = _prepare_features(
        pd.DataFrame([{"merchant": merchant, "item": item, "amount": amount}])
    )

    probs = pipeline.predict_proba(sample_df)[0]
    classes = pipeline.classes_
    ranked = sorted(
        [(str(c), float(p)) for c, p in zip(classes, probs)],
        key=lambda pair: pair[1],
        reverse=True,
    )
    best_cat, best_prob = ranked[0]
    return best_cat, best_prob, ranked[:top_k]
