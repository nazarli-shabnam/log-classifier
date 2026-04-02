"""Model definition: TF-IDF + classifier pipeline."""

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

CATEGORIES = [
    "auth",
    "timeout",
    "config",
    "bug",
    "dependency",
    "rate-limit",
]


def build_pipeline(
    *,
    max_features: int = 10_000,
    ngram_range: tuple[int, int] = (1, 2),
    max_df: float = 0.95,
    min_df: int = 1,
    C: float = 1.0,
    random_state: int = 42,
) -> Pipeline:
    """Build a TF-IDF + LogisticRegression pipeline for log classification."""
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        max_df=max_df,
        min_df=min_df,
        strip_accents="unicode",
        lowercase=True,
        sublinear_tf=True,
    )
    clf = LogisticRegression(
        C=C,
        max_iter=1000,
        random_state=random_state,
        class_weight="balanced",
    )
    return Pipeline(
        [
            ("tfidf", vectorizer),
            ("clf", clf),
        ]
    )


def get_models_dir() -> Path:
    """Directory where trained pipeline is saved."""
    return Path(__file__).resolve().parent.parent / "models"


def save_pipeline(pipeline: Pipeline, path: Path | None = None) -> Path:
    """Save the fitted pipeline to disk (joblib)."""
    import joblib

    path = path or get_models_dir() / "log_classifier.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return path


def load_pipeline(path: Path | str | None = None) -> Pipeline:
    """Load a saved pipeline from disk."""
    import joblib

    path = Path(path) if path else get_models_dir() / "log_classifier.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}. Run training first.")
    return joblib.load(path)
