"""FastAPI Operations Command Center for TiffinRocket Review Intelligence."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from reviews import THEMES, classify, load_reviews, weekly_report
from reviews.classifier import _clean_text, _extract_first_complaint_clause, _get_models

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "reviews.csv"
STATIC_DIR = ROOT / "static"

app = FastAPI(title="TiffinRocket Operations Command Center")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class ClassifyRequest(BaseModel):
    texts: list[str]


def _enriched_rows() -> list[dict]:
    if not DATA_PATH.exists():
        raise HTTPException(status_code=404, detail="Dataset not found. Run data/generate.py first.")
    rows = load_reviews(DATA_PATH)
    unlabelled_idx = [i for i, r in enumerate(rows) if not (r.get("theme") and r.get("sentiment"))]
    if unlabelled_idx:
        preds = classify([rows[i]["text"] for i in unlabelled_idx])
        for i, pr in zip(unlabelled_idx, preds):
            rows[i] = {**rows[i], "theme": pr["theme"], "sentiment": pr["sentiment"]}
    return rows


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/classify")
def api_classify(req: ClassifyRequest) -> dict:
    clean_inputs = [t.strip() for t in req.texts if t.strip()]
    if not clean_inputs:
        return {"results": []}

    preds = classify(clean_inputs)
    models = _get_models()
    cleaned = [_clean_text(t) for t in clean_inputs]
    clauses = [_extract_first_complaint_clause(c) for c in cleaned]
    blended = 0.65 * models["theme"].predict_proba(clauses) + 0.35 * models["theme"].predict_proba(cleaned)
    confs = [round(float(np.max(row)) * 100) for row in blended]

    return {
        "results": [
            {
                "text": txt,
                "theme": pr["theme"],
                "sentiment": pr["sentiment"],
                "confidence": conf,
            }
            for txt, pr, conf in zip(clean_inputs, preds, confs)
        ]
    }


@app.get("/api/overview")
def api_overview() -> dict:
    rows = _enriched_rows()
    dates = sorted({r["date"] for r in rows if r.get("date")})
    if not dates:
        return {"weeks": [], "timeline": []}

    cur = datetime.strptime(dates[0], "%Y-%m-%d").date()
    last = datetime.strptime(dates[-1], "%Y-%m-%d").date()
    weeks_data = []

    while cur <= last:
        ws = cur.strftime("%Y-%m-%d")
        we = cur + timedelta(days=6)
        w_rows = [r for r in rows if cur <= datetime.strptime(r["date"], "%Y-%m-%d").date() <= we]
        neg_rows = [
            r for r in w_rows
            if r.get("sentiment") == "negative" and r.get("theme") in THEMES and r.get("theme") != "other"
        ]
        sent_counts = Counter(r.get("sentiment", "neutral") for r in w_rows)
        theme_counts = Counter(r["theme"] for r in neg_rows)

        breakdown = [
            {"theme": th, "count": theme_counts.get(th, 0)}
            for th in THEMES if th != "other"
        ]
        breakdown.sort(key=lambda x: (-x["count"], x["theme"]))

        weeks_data.append({
            "week_start": ws,
            "week_end": we.strftime("%Y-%m-%d"),
            "total_reviews": len(w_rows),
            "negative_reviews": len(neg_rows),
            "sentiments": {
                "positive": sent_counts.get("positive", 0),
                "negative": sent_counts.get("negative", 0),
                "neutral": sent_counts.get("neutral", 0),
            },
            "top3": weekly_report(rows, ws),
            "breakdown": breakdown,
            "samples": w_rows[:40],
        })
        cur += timedelta(days=7)

    return {"weeks": weeks_data}
