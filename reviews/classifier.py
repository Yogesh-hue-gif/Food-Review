"""Theme and sentiment classification for TiffinRocket reviews, and weekly report generation."""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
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


def _extract_first_complaint_clause(text: str) -> str:
    """Return the first clause containing an actionable complaint cue (first-and-most rule)."""
    clauses = [c.strip() for c in re.split(r"[.!?]+|\b(?:but|also|however|and)\b", text) if c.strip()]
    for clause in clauses:
        if any(pat.search(clause) for _, pat in _THEME_RULES):
            return clause
    return clauses[0] if clauses else text


def _build_pipeline() -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
    ])
    clf = LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced", random_state=42)
    return Pipeline([("vec", features), ("clf", clf)])


def train_and_save(
    data_path: str | Path = DATA,
    model_path: str | Path = MODEL_PATH,
    use_pseudo_labels: bool = True,
    pseudo_threshold: float = 0.88,
) -> dict:
    """Train theme and sentiment classifiers with optional confidence-filtered pseudo-labeling."""
    all_rows = load_reviews(data_path)
    labelled = [
        r for r in all_rows
        if r.get("theme") in THEMES and r.get("sentiment") in SENTIMENTS and r.get("text", "").strip()
    ]
    unlabelled = [
        _clean_text(r["text"]) for r in all_rows
        if (not r.get("theme") or not r.get("sentiment")) and r.get("text", "").strip()
    ]

    texts = [_clean_text(r["text"]) for r in labelled]
    themes = [r["theme"] for r in labelled]
    sentiments = [r["sentiment"] for r in labelled]

    theme_model = _build_pipeline().fit(texts, themes)
    sentiment_model = _build_pipeline().fit(texts, sentiments)

    if use_pseudo_labels and unlabelled:
        th_probs = theme_model.predict_proba(unlabelled)
        se_probs = sentiment_model.predict_proba(unlabelled)
        th_classes = theme_model.classes_
        se_classes = sentiment_model.classes_

        aug_th_texts, aug_th_labels = list(texts), list(themes)
        aug_se_texts, aug_se_labels = list(texts), list(sentiments)

        for txt, tp, sp in zip(unlabelled, th_probs, se_probs):
            if float(np.max(tp)) >= pseudo_threshold:
                aug_th_texts.append(txt)
                aug_th_labels.append(str(th_classes[int(np.argmax(tp))]))
            if float(np.max(sp)) >= pseudo_threshold:
                aug_se_texts.append(txt)
                aug_se_labels.append(str(se_classes[int(np.argmax(sp))]))

        theme_model = _build_pipeline().fit(aug_th_texts, aug_th_labels)
        sentiment_model = _build_pipeline().fit(aug_se_texts, aug_se_labels)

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


_THEME_RULES: list[tuple[str, re.Pattern]] = [
    ("cold_food", re.compile(r"\b(cold|thanda|thandi|lukewarm|freezing|ice cold|not hot|garam nahi)\b")),
    ("late_delivery", re.compile(r"\b(late|delay|delayed|slow|hours?|mins?|minutes|der|wait|waiting|waited)\b")),
    ("wrong_item", re.compile(r"\b(wrong|missing|forgot|missed|instead|diff(erent)? item|nahi bheja|gaayab)\b")),
    ("rude_staff", re.compile(r"\b(rude|shout|shouted|yell|yelled|arrogant|misbehav|badtameez|attitud)\b")),
    ("app_issue", re.compile(r"\b(app|crash|payment|deducted|refund|coupon|promo|glitch|otp|login|checkout)\b")),
    ("price", re.compile(r"\b(price|expensive|overpriced|costly|charge|charges|fee|fees|mehenga|not worth)\b")),
]

_PRAISE_CUE = re.compile(
    r"\b(great|awesome|love|loved|amazing|wah|brilliant|nice|delicious|yummy|tasty|superb|fantastic|excellent|fresh|mast|badhiya)\b"
)

_FAILURE_CUE = re.compile(
    r"\b(late|cold|thanda|wrong|missing|rude|crash|hours?|mins?|delay|delayed|deducted|stale|bland|tasteless|bekaar|worst)\b"
)

_NEGATED_PRAISE = re.compile(
    r"\b(not|never|hardly|barely)\s+(fresh|hot|warm|good|great|tasty|delicious|worth)\b"
)


def _apply_guardrails(raw_text: str, pred_theme: str, pred_sentiment: str) -> tuple[str, str]:
    clean = _clean_text(raw_text)
    if not clean:
        return "other", "neutral"

    # Unambiguous high-precision domain phrase recovery if model predicted 'other'
    if pred_theme == "other":
        if re.search(r"\b(ice cold|thanda)\b", clean):
            pred_theme = "cold_food"
        elif re.search(r"\b(app crash|payment deducted)\b", clean):
            pred_theme = "app_issue"
        elif re.search(r"\b(shouted at me|badtameez)\b", clean):
            pred_theme = "rude_staff"

    # Bidirectional sarcasm check: praise word + failure cue anywhere in the review -> negative
    if _PRAISE_CUE.search(clean) and _FAILURE_CUE.search(clean):
        pred_sentiment = "negative"
    elif _NEGATED_PRAISE.search(clean):
        pred_sentiment = "negative"
    elif pred_sentiment == "neutral" and _PRAISE_CUE.search(clean) and not re.search(r"\b(not|no|never|bad)\b", clean):
        pred_sentiment = "positive"

    return pred_theme, pred_sentiment


def classify(texts: list[str]) -> list[dict]:
    """Return one {"theme": str, "sentiment": str} dict per input text in the same order."""
    if not texts:
        return []

    models = _get_models()
    cleaned = [_clean_text(t) for t in texts]
    first_clauses = [_extract_first_complaint_clause(c) for c in cleaned]

    # Blend first-complaint clause (65%) and full-review context (35%) for multi-problem priority
    full_th_probs = models["theme"].predict_proba(cleaned)
    clause_th_probs = models["theme"].predict_proba(first_clauses)
    blended_th_probs = 0.65 * clause_th_probs + 0.35 * full_th_probs
    th_classes = models["theme"].classes_

    pred_themes = [str(th_classes[int(np.argmax(row))]) for row in blended_th_probs]
    pred_sentiments = models["sentiment"].predict(cleaned)

    results = []
    for raw, th, se in zip(texts, pred_themes, pred_sentiments):
        final_th, final_se = _apply_guardrails(raw, th, str(se))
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
