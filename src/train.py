"""Train a TF-IDF + LogisticRegression classifier on disaster tweets."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocess import clean_text, ensure_nltk_resources

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "train.csv"
DEFAULT_MODEL = ROOT / "models" / "model.joblib"
DEFAULT_METRICS = ROOT / "models" / "metrics.json"


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[["text", "target"]].dropna(subset=["text", "target"]).copy()
    df["target"] = df["target"].astype(int)
    return df


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                    max_features=20000,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=1.0,
                    max_iter=1000,
                    class_weight="balanced",
                    solver="liblinear",
                ),
            ),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--metrics-out", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    ensure_nltk_resources()

    print(f"Loading data from {args.data}")
    df = load_data(args.data)
    print(f"Loaded {len(df)} rows. Class balance:\n{df['target'].value_counts().to_dict()}")

    print("Cleaning text...")
    df["clean"] = df["text"].map(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"].values,
        df["target"].values,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=df["target"].values,
    )

    pipe = build_pipeline()
    print("Fitting pipeline...")
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds)),
        "recall": float(recall_score(y_test, preds)),
        "f1": float(f1_score(y_test, preds)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    print("\n=== Test metrics ===")
    for k, v in metrics.items():
        print(f"{k}: {v}")
    print("\n=== Classification report ===")
    print(classification_report(y_test, preds, digits=4))

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, args.model_out)
    with open(args.metrics_out, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved model -> {args.model_out}")
    print(f"Saved metrics -> {args.metrics_out}")


if __name__ == "__main__":
    main()
