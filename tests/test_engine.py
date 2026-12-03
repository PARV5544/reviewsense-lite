import csv
from pathlib import Path

import pytest

from reviewsense_lite.engine import (
    analyze_csv_stream,
    analyze_review_batch,
    analyze_review_sentiment,
    clean_tokenize,
    explain_review_sentiment,
    summarize_distribution,
)

SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "sample_mobile_reviews.csv"


def test_clean_tokenize_normalizes_and_preserves_numbers():
    assert clean_tokenize("5G OLED!! Amazing, not bad-at-all.") == [
        "5g",
        "oled",
        "amazing",
        "not",
        "bad",
        "at",
        "all",
    ]
    assert clean_tokenize("") == []


def test_empty_and_whitespace_reviews_default_to_neutral():
    for empty_input in ("", "   \t\n  ", "!!!"):
        label, score, tokens = analyze_review_sentiment(empty_input)
        assert label == "Neutral"
        assert score == 0.0
        assert tokens == []

    explanation = explain_review_sentiment("   ")
    assert explanation["sentiment"] == "Neutral"
    assert explanation["notice"] is not None


def test_two_token_negation_lookback_inverts_polarity():
    # "not good" -> -0.8 * 1.2 = -0.96 -> Negative
    label, score, _ = analyze_review_sentiment("speaker volume is not good")
    assert label == "Negative"
    assert score == pytest.approx(-0.96, abs=1e-3)

    # "not bad" -> -0.8 * -1.5 = +1.2 -> Positive
    label2, score2, _ = analyze_review_sentiment("not bad at all")
    assert label2 == "Positive"
    assert score2 == pytest.approx(1.2, abs=1e-3)

    # Outside 2-token window should NOT flip
    label3, score3, _ = analyze_review_sentiment("not really a very good choice")
    assert label3 == "Positive"
    assert score3 == pytest.approx(1.2, abs=1e-3)


def test_report_table3_ten_reviews_exact_predictions_and_scores():
    with SAMPLE_CSV.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 10
    for row in rows:
        label, score, _ = analyze_review_sentiment(row["review"])
        assert label == row["expected_sentiment"], f"Mismatch on {row['id']}"
        assert score == pytest.approx(float(row["expected_score"]), abs=1e-3)


def test_batch_and_csv_streaming_distribution():
    streamed = analyze_csv_stream(SAMPLE_CSV, review_column="review")
    assert streamed["total_reviews"] == 10
    assert streamed["counts"] == {"Positive": 4, "Negative": 4, "Neutral": 2}
    assert streamed["distribution"]["Positive"]["percentage"] == 40.0
    assert streamed["distribution"]["Neutral"]["percentage"] == 20.0
    assert streamed["distribution"]["Negative"]["percentage"] == 40.0

    reviews = [r["review"] for r in streamed["records"]]
    records, dist = analyze_review_batch(reviews)
    assert len(records) == 10
    assert dist == streamed["counts"]


def test_csv_stream_missing_column_raises():
    with pytest.raises(ValueError, match="not found"):
        analyze_csv_stream(SAMPLE_CSV, review_column="nonexistent")


def test_summarize_distribution_empty():
    summary = summarize_distribution({})
    assert summary["Positive"] == {"count": 0, "percentage": 0.0}
