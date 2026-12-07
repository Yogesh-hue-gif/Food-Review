"""Lightweight FastAPI dashboard serving the TiffinRocket review classifier and weekly report."""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from reviews import classify, load_reviews, weekly_report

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
    return {"results": classify(req.texts)}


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
    return {"week_start": week_start, "report": weekly_report(rows, week_start)}
