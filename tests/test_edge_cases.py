from reviews import classify, weekly_report


def test_hinglish_sarcasm_and_empty_inputs():
    reviews = [
        "khana bilkul thanda tha bhai",
        "great, only 90 minutes late 👏",
        "payment deducted twice but order failed",
        "",
    ]
    got = classify(reviews)
    assert [g["theme"] for g in got] == ["cold_food", "late_delivery", "app_issue", "other"]
    assert [g["sentiment"] for g in got] == ["negative", "negative", "negative", "neutral"]


def test_weekly_report_tie_breaker_and_earliest_example():
    reviews = [
        {"date": "2026-10-03", "text": "late day 3", "theme": "late_delivery", "sentiment": "negative"},
        {"date": "2026-10-01", "text": "late day 1", "theme": "late_delivery", "sentiment": "negative"},
        {"date": "2026-10-02", "text": "cold first in list", "theme": "cold_food", "sentiment": "negative"},
        {"date": "2026-10-02", "text": "cold second in list", "theme": "cold_food", "sentiment": "negative"},
    ]
    rep = weekly_report(reviews, "2026-10-01")
    assert [x["theme"] for x in rep] == ["cold_food", "late_delivery"]
    assert rep[0]["example"] == "cold first in list"
    assert rep[1]["example"] == "late day 1"
