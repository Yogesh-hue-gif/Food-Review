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


def test_reverse_sarcasm_and_negated_praise():
    reviews = [
        "waited 2 hours for delivery, brilliant service 👏",
        "delicious taste and super fresh!",
        "food was not fresh at all",
    ]
    got = classify(reviews)
    assert got[0]["theme"] == "late_delivery" and got[0]["sentiment"] == "negative"
    assert got[1]["sentiment"] == "positive"
    assert got[2]["sentiment"] == "negative"


def test_two_problems_picks_first_and_most():
    reviews = [
        "fries were ice cold and the rider was rude",
        "rider shouted at me and also the food was cold",
    ]
    got = classify(reviews)
    assert [g["theme"] for g in got] == ["cold_food", "rude_staff"]
    assert all(g["sentiment"] == "negative" for g in got)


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


def test_weekly_report_preserves_existing_labels_and_handles_empty_week():
    reviews = [
        {"date": "2026-10-05", "text": "custom prelabelled", "theme": "price", "sentiment": "negative"},
        {"date": "2026-10-06", "text": "biryani was ice cold"},
    ]
    rep = weekly_report(reviews, "2026-10-05")
    assert rep == [
        {"theme": "cold_food", "count": 1, "example": "biryani was ice cold"},
        {"theme": "price", "count": 1, "example": "custom prelabelled"},
    ]
    assert weekly_report(reviews, "2026-11-01") == []
