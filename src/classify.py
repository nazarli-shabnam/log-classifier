"""
Classify a single log/error line: returns suggested category and confidence.
Usage: python -m src.classify "your log message here"
"""

import sys
from pathlib import Path

import numpy as np

from .model import load_pipeline


def predict_with_confidence(message: str, pipeline=None):
    """
    Predict category and confidence for a log message.
    Returns (category, confidence float in [0,1]).
    """
    if pipeline is None:
        pipeline = load_pipeline()
    message = message.strip()
    if not message:
        return None, 0.0
    probs = pipeline.predict_proba([message])[0]
    classes = pipeline.classes_
    idx = np.argmax(probs)
    return classes[idx], float(probs[idx])


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m src.classify \"<log line>\"", file=sys.stderr)
        sys.exit(1)
    message = " ".join(sys.argv[1:])
    try:
        pipeline = load_pipeline()
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        print("Run: python -m src.train", file=sys.stderr)
        sys.exit(1)
    category, confidence = predict_with_confidence(message, pipeline)
    print(f"category: {category}")
    print(f"confidence: {confidence:.4f}")


if __name__ == "__main__":
    main()
