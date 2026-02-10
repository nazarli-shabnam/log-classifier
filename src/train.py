"""
Train the log classifier: load data, split, fit, evaluate, save.
Reports accuracy, F1, per-class metrics, and confusion matrix.
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split

from .data_loader import load_labeled_logs
from .model import build_pipeline, save_pipeline


def main(
    csv_path: Path | str | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> None:
    df = load_labeled_logs(csv_path)
    X = df["message"].astype(str)
    y = df["category"]

    # Use stratify only if every class has at least 2 samples (required for split)
    n_per_class = y.value_counts()
    use_stratify = (n_per_class >= 2).all()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if use_stratify else None,
    )

    pipeline = build_pipeline(random_state=random_state)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    f1_micro = f1_score(y_test, y_pred, average="micro", zero_division=0)

    print("=== Log classifier – training results ===\n")
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
    print(f"Accuracy:  {acc:.4f}")
    print(f"F1 (macro): {f1_macro:.4f}")
    print(f"F1 (micro): {f1_micro:.4f}\n")
    print("Per-class metrics:")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("Confusion matrix:")
    labels = sorted(y.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    print("Rows=true, Cols=pred")
    print(pd.DataFrame(cm, index=labels, columns=labels).to_string())

    out_path = save_pipeline(pipeline)
    print(f"\nModel saved to: {out_path}")


if __name__ == "__main__":
    main()
