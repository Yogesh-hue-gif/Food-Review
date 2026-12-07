"""Theme and sentiment classification for TiffinRocket reviews, and weekly report generation."""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

THEMES = ("late_delivery", "cold_food", "wrong_item", "rude_staff", "price", "app_issue", "other")
SENTIMENTS = ("positive", "negative", "neutral")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "reviews.csv"
MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"

_MODELS: dict | None = None


def load_reviews(path: str | Path = DATA) -> list[dict]:
    """Load every row of reviews.csv as a dict of strings."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _clean_text(text: str) -> str:
    text = text.lower().strip()
    return re.sub(r"\s+", " ", text)


def _build_pipeline() -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
    ])
    clf = LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced", random_state=42)
    return Pipeline([("vec", features), ("clf", clf)])


def train_and_save(data_path: str | Path = DATA, model_path: str | Path = MODEL_PATH) -> dict:
    """Train theme and sentiment classifiers on labelled reviews and persist to disk."""
    rows = [
        r for r in load_reviews(data_path)
        if r.get("theme") in THEMES and r.get("sentiment") in SENTIMENTS and r.get("text", "").strip()
    ]
    texts = [_clean_text(r["text"]) for r in rows]
    themes = [r["theme"] for r in rows]
    sentiments = [r["sentiment"] for r in rows]

    theme_model = _build_pipeline().fit(texts, themes)
    sentiment_model = _build_pipeline().fit(texts, sentiments)

    bundle = {"theme": theme_model, "sentiment": sentiment_model}
    joblib.dump(bundle, model_path)
    return bundle


def _get_models() -> dict:
    global _MODELS
    if _MODELS is not None:
        return _MODELS
    if MODEL_PATH.exists():
        _MODELS = joblib.load(MODEL_PATH)
    elif DATA.exists():
        _MODELS = train_and_save(DATA, MODEL_PATH)
    else:
        raise RuntimeError("Neither trained model.joblib nor data/reviews.csv found.")
    return _MODELS


# Domain cues covering English, Hinglish terms from the dataset, and sarcasm
_THEME_RULES: list[tuple[str, re.Pattern]] = [
    ("cold_food", re.compile(r"\b(cold|thanda|thandi|lukewarm|freezing|ice cold|not hot|garam nahi)\b")),
    ("late_delivery", re.compile(r"\b(late|delay|delayed|slow|hours?|mins?|minutes|der|wait|waiting|waited)\b")),
    ("wrong_item", re.compile(r"\b(wrong|missing|forgot|missed|instead|diff(erent)? item|nahi bheja|gaayab)\b")),
    ("rude_staff", re.compile(r"\b(rude|shout|shouted|yell|yelled|arrogant|misbehav|badtameez|attitud)\b")),
    ("app_issue", re.compile(r"\b(app|crash|payment|deducted|refund|coupon|promo|glitch|otp|login|checkout)\b")),
    ("price", re.compile(r"\b(price|expensive|overpriced|costly|charge|charges|fee|fees|mehenga|not worth)\b")),
]

_SARCASM_NEGATIVE = re.compile(
    r"(great|awesome|love|amazing|wah|brilliant|nice).{0,25}\b(late|cold|thanda|wrong|missing|rude|crash|hours?|mins?)\b"
)

_STRONG_POSITIVE = re.compile(
    r"\b(delicious|yummy|tasty|superb|fantastic|excellent|loved|amazing|awesome|fresh|mouthwatering|mast|badhiya|lazeez)\b"
)

_NEGATION_OR_COMPLAINT = re.compile(
    r"\b(not|no|never|bad|worst|late|cold|thanda|rude|wrong|missing|crash|slow|delay|expensive|stale|bland|tasteless|bekaar)\b"
)


def _apply_guardrails(raw_text: str, pred_theme: str, pred_sentiment: str) -> tuple[str, str]:
    clean = _clean_text(raw_text)
    if not clean:
        return "other", "neutral"

    earliest_pos = len(clean) + 1
    matched_theme = None
    for theme, pattern in _THEME_RULES:
        match = pattern.search(clean)
        if match and match.start() < earliest_pos:
            earliest_pos = match.start()
            matched_theme = theme

    # Only override 'other' on unambiguous high-precision phrases
    if pred_theme == "other" and re.search(r"\b(ice cold|thanda|app crash|payment deducted|shouted at me)\b", clean):
        pred_theme = matched_theme or pred_theme

    # Sarcasm override: positive praise words + complaint cue -> negative
    if _SARCASM_NEGATIVE.search(clean):
        pred_sentiment = "negative"
    # Positive praise override when no negation or complaint cues are present
    elif pred_sentiment == "neutral" and _STRONG_POSITIVE.search(clean) and not _NEGATION_OR_COMPLAINT.search(clean):
        pred_sentiment = "positive"

    return pred_theme, pred_sentiment


def classify(texts: list[str]) -> list[dict]:
    """Return one {"theme": str, "sentiment": str} dict per input text in the same order."""
    if not texts:
        return []

    models = _get_models()
    cleaned = [_clean_text(t) for t in texts]

    pred_themes = models["theme"].predict(cleaned)
    pred_sentiments = models["sentiment"].predict(cleaned)

    results = []
    for raw, th, se in zip(texts, pred_themes, pred_sentiments):
        final_th, final_se = _apply_guardrails(raw, str(th), str(se))
        results.append({"theme": final_th, "sentiment": final_se})
    return results


def weekly_report(reviews: list[dict], week_start: str) -> list[dict]:
    """Return the top 3 negative complaint themes in [week_start, week_start + 6 days]."""
    start_dt = datetime.strptime(week_start, "%Y-%m-%d").date()
    end_dt = start_dt + timedelta(days=6)

    in_week: list[tuple[int, str, dict]] = []
    to_classify_indices: list[int] = []
    to_classify_texts: list[str] = []

    for idx, rev in enumerate(reviews):
        rev_date = datetime.strptime(rev["date"], "%Y-%m-%d").date()
        if start_dt <= rev_date <= end_dt:
            item = dict(rev)
            in_week.append((idx, rev["date"], item))
            if not (item.get("theme") and item.get("sentiment")):
                to_classify_indices.append(len(in_week) - 1)
                to_classify_texts.append(item.get("text", ""))

    if to_classify_texts:
        preds = classify(to_classify_texts)
        for pos, pred in zip(to_classify_indices, preds):
            in_week[pos][2]["theme"] = pred["theme"]
            in_week[pos][2]["sentiment"] = pred["sentiment"]

    grouped: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    for orig_idx, date_str, item in in_week:
        theme = item.get("theme", "")
        sentiment = item.get("sentiment", "")
        if sentiment == "negative" and theme in THEMES and theme != "other":
            grouped[theme].append((date_str, orig_idx, item.get("text", "")))

    summary = []
    for theme, entries in grouped.items():
        entries.sort(key=lambda x: (x[0], x[1]))
        summary.append({
            "theme": theme,
            "count": len(entries),
            "example": entries[0][2],
        })

    summary.sort(key=lambda x: (-x["count"], x["theme"]))
    return summary[:3]
