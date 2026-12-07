"""FastAPI operations dashboard serving TiffinRocket review classification and weekly reports."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from reviews import THEMES, classify, load_reviews, weekly_report

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "reviews.csv"
STATIC_DIR = ROOT / "static"

app = FastAPI(title="TiffinRocket Review Intelligence")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class ClassifyRequest(BaseModel):
    texts: list[str]


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/classify")
def api_classify(req: ClassifyRequest) -> dict:
    clean_inputs = [t.strip() for t in req.texts if t.strip()]
    preds = classify(clean_inputs)
    return {
        "results": [
            {"text": txt, "theme": pr["theme"], "sentiment": pr["sentiment"]}
            for txt, pr in zip(clean_inputs, preds)
        ]
    }


@app.get("/api/weeks")
def api_weeks() -> dict:
    if not DATA_PATH.exists():
        return {"weeks": []}
    rows = load_reviews(DATA_PATH)
    dates = sorted({r["date"] for r in rows if r.get("date")})
    if not dates:
        return {"weeks": []}
    cur = datetime.strptime(dates[0], "%Y-%m-%d").date()
    last = datetime.strptime(dates[-1], "%Y-%m-%d").date()
    weeks = []
    while cur <= last:
        weeks.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=7)
    return {"weeks": weeks}


@app.get("/api/weekly-report")
def api_weekly_report(week_start: str) -> dict:
    if not DATA_PATH.exists():
        raise HTTPException(status_code=404, detail="Dataset not generated yet. Run data/generate.py first.")
    rows = load_reviews(DATA_PATH)
    start_dt = datetime.strptime(week_start, "%Y-%m-%d").date()
    end_dt = start_dt + timedelta(days=6)

    week_rows = [
        r for r in rows
        if start_dt <= datetime.strptime(r["date"], "%Y-%m-%d").date() <= end_dt
    ]
    unlabelled_idx = [i for i, r in enumerate(week_rows) if not (r.get("theme") and r.get("sentiment"))]
    if unlabelled_idx:
        preds = classify([week_rows[i]["text"] for i in unlabelled_idx])
        for i, pr in zip(unlabelled_idx, preds):
            week_rows[i] = {**week_rows[i], "theme": pr["theme"], "sentiment": pr["sentiment"]}

    neg_counts = Counter(
        r["theme"] for r in week_rows
        if r.get("sentiment") == "negative" and r.get("theme") in THEMES and r.get("theme") != "other"
    )
    breakdown = [
        {"theme": th, "count": neg_counts.get(th, 0)}
        for th in THEMES if th != "other"
    ]
    breakdown.sort(key=lambda x: (-x["count"], x["theme"]))

    return {
        "week_start": week_start,
        "total_reviews": len(week_rows),
        "report": weekly_report(rows, week_start),
        "breakdown": breakdown,
    }
