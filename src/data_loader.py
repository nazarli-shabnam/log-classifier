"""Load labeled log dataset from CSV."""

from pathlib import Path

import pandas as pd


def get_data_path() -> Path:
    """Path to the default labeled logs CSV (project data dir)."""
    return Path(__file__).resolve().parent.parent / "data" / "labeled_logs.csv"


def get_loghub_labeled_path() -> Path:
    """Path to the rule-labeled loghub CSV (optional)."""
    return Path(__file__).resolve().parent.parent / "data" / "loghub_labeled.csv"


def _load_one_csv(path: Path) -> pd.DataFrame:
    """Load a single CSV with columns message, category (and optionally source)."""
    df = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")
    if "message" not in df.columns or "category" not in df.columns:
        raise ValueError(f"CSV must have columns 'message' and 'category': {path}")
    return df[["message", "category"]].dropna(subset=["message", "category"]).reset_index(drop=True)


def load_labeled_logs(csv_path: Path | str | None = None) -> pd.DataFrame:
    """
    Load labeled log messages from CSV(s).

    - If csv_path is None: loads data/labeled_logs.csv and, if present,
      data/loghub_labeled.csv, then merges them. Curated rows are kept on
      duplicate messages (curated wins).
    - If csv_path is set: loads only that file.

    Expected columns: message, category.
    """
    if csv_path is not None:
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        return _load_one_csv(path)

    curated_path = get_data_path()
    if not curated_path.exists():
        raise FileNotFoundError(f"Dataset not found: {curated_path}")

    df = _load_one_csv(curated_path)
    loghub_path = get_loghub_labeled_path()

    if loghub_path.exists():
        loghub_df = _load_one_csv(loghub_path)
        df = pd.concat([df, loghub_df], ignore_index=True)
        # Dedupe by message: keep first (curated) when same message appears in both
        df = df.drop_duplicates(subset=["message"], keep="first").reset_index(drop=True)

    return df
