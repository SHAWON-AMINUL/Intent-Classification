"""LLM-free router: does a question go to the fee/scholarship tool or to RAG?

A TF-IDF + LogisticRegression model (scikit-learn) trained on Bangla, Banglish
and English questions. Predicting takes well under a millisecond, versus a
full model round-trip for an LLM router.

    "tool" -> fee / cost / taka / scholarship / waiver amount (the calculator)
    "rag"  -> everything else (admission process, hostel, transport, policy...)

Retrain after editing app/router/data/seed.csv:

    python scripts/train_router.py

Try a question from the shell:

    python -m app.router.intent_router "cse porte koto taka lagbe"
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re
import sys
from typing import Literal

MODEL_PATH = Path(__file__).with_name("intent_router.joblib")

Route = Literal["tool", "rag"]

_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def normalize(text: str) -> str:
    """Same cleaning at train and predict time.

    Lowercase, Bangla digits to ASCII, every number to one token (the model
    should learn "a GPA was given", not the GPA itself), squeeze spaces.
    """
    text = text.translate(_DIGITS).lower()
    text = re.sub(r"\d+(?:\.\d+)?", " 0 ", text)
    text = re.sub(r"[^\w\s\u0980-\u09ff?]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def build_pipeline():
    """Word n-grams catch phrases ("koto taka"); char n-grams catch typos
    ("scolarship", "khoroc", "tution") and Bangla suffixes ("ফি-এর")."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, Pipeline

    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=1,
                                     token_pattern=r"(?u)\b\w+\b")),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=1)),
        ]
    )
    return Pipeline(
        [
            ("features", features),
            ("clf", LogisticRegression(C=8.0, class_weight="balanced", max_iter=2000)),
        ]
    )


@lru_cache(maxsize=1)
def _model():
    """Loaded once per process; None when the model file was never trained."""
    if not MODEL_PATH.exists():
        return None
    import joblib

    return joblib.load(MODEL_PATH)


def tool_probability(question: str) -> float | None:
    """P(question belongs to the tool), or None if no trained model exists."""
    model = _model()
    # No letters at all ("2025", "4.8"): an answer to a follow-up, not an
    # intent. Leave it to the history rules rather than guess.
    if model is None or not re.search(r"[^\W\d_]", question):
        return None
    classes = list(model.classes_)
    return float(model.predict_proba([normalize(question)])[0][classes.index("tool")])


def route(question: str, *, high: float = 0.6, low: float = 0.4) -> Route | None:
    """"tool" or "rag" when the model is confident; None in the grey zone
    (or without a model), so the caller can fall back to its keyword rules."""
    p = tool_probability(question)
    if p is None:
        return None
    if p >= high:
        return "tool"
    if p <= low:
        return "rag"
    return None


if __name__ == "__main__":
    for q in sys.argv[1:] or ["cse porte koto taka lagbe", "hostel ase?"]:
        p = tool_probability(q)
        print(f"{route(q) or 'unsure':>6}  p(tool)={p if p is None else round(p, 3)}  {q}")
