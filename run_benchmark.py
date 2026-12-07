"""Evaluate classification methods for RESEARCH.md, train the final model, and print weekly reports."""
import time
from datetime import datetime, timedelta
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from reviews.classifier import (
    DATA, MODEL_PATH, SENTIMENTS, THEMES,
    _THEME_RULES, _apply_guardrails, _build_pipeline, _clean_text,
    load_reviews, train_and_save, weekly_report,
)


def rule_only_predict(texts: list[str]) -> tuple[list[str], list[str]]:
    themes, sents = [], []
    neg_words = ("bad", "worst", "late", "cold", "thanda", "rude", "wrong", "missing", "crash", "expensive", "not", "never")
    pos_words = ("good", "great", "love", "loved", "tasty", "fast", "awesome", "best", "nice", "yum")
    for t in texts:
        c = _clean_text(t)
        th = "other"
        for cand, pat in _THEME_RULES:
            if pat.search(c):
                th = cand
                break
        if any(w in c for w in neg_words):
            se = "negative"
        elif any(w in c for w in pos_words):
            se = "positive"
        else:
            se = "neutral"
        themes.append(th)
        sents.append(se)
    return themes, sents


def main():
    rows = [r for r in load_reviews(DATA) if r["theme"] in THEMES and r["sentiment"] in SENTIMENTS]
    train_rows, val_rows = train_test_split(rows, test_size=0.2, random_state=42, stratify=[r["theme"] for r in rows])

    val_texts = [r["text"] for r in val_rows]
    y_th_true = [r["theme"] for r in val_rows]
    y_se_true = [r["sentiment"] for r in val_rows]

    t0 = time.perf_counter()
    r_th, r_se = rule_only_predict(val_texts)
    t_rules = (time.perf_counter() - t0) / len(val_texts) * 1000
    print(f"[Rules]  Theme Acc: {accuracy_score(y_th_true, r_th):.2%} | Sent Acc: {accuracy_score(y_se_true, r_se):.2%} | {t_rules:.4f}s / 1k")

    tr_clean = [_clean_text(r["text"]) for r in train_rows]
    va_clean = [_clean_text(t) for t in val_texts]
    m_th = _build_pipeline().fit(tr_clean, [r["theme"] for r in train_rows])
    m_se = _build_pipeline().fit(tr_clean, [r["sentiment"] for r in train_rows])

    t0 = time.perf_counter()
    ml_th = m_th.predict(va_clean)
    ml_se = m_se.predict(va_clean)
    t_ml = (time.perf_counter() - t0) / len(val_texts) * 1000
    print(f"[TF-IDF] Theme Acc: {accuracy_score(y_th_true, ml_th):.2%} | Sent Acc: {accuracy_score(y_se_true, ml_se):.2%} | {t_ml:.4f}s / 1k")

    t0 = time.perf_counter()
    hyb = [_apply_guardrails(raw, th, se) for raw, th, se in zip(val_texts, ml_th, ml_se)]
    t_hyb = (time.perf_counter() - t0) / len(val_texts) * 1000 + t_ml
    print(f"[Hybrid] Theme Acc: {accuracy_score(y_th_true, [x[0] for x in hyb]):.2%} | Sent Acc: {accuracy_score(y_se_true, [x[1] for x in hyb]):.2%} | {t_hyb:.4f}s / 1k")

    train_and_save(DATA, MODEL_PATH)
    print(f"\nSaved full model to {MODEL_PATH}")

    all_rows = load_reviews(DATA)
    dates = sorted({r["date"] for r in all_rows})
    cur = datetime.strptime(dates[0], "%Y-%m-%d").date()
    last = datetime.strptime(dates[-1], "%Y-%m-%d").date()
    while cur <= last:
        ws = cur.strftime("%Y-%m-%d")
        print(f"\n=== Week starting {ws} ===")
        for item in weekly_report(all_rows, ws):
            print(f"  {item['theme']:15s} | count={item['count']:3d} | example={item['example']!r}")
        cur += timedelta(days=7)


if __name__ == "__main__":
    main()
