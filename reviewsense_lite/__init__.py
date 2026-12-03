"""ReviewSense Lite: Lightweight Negation-Aware NLP & TF-IDF Sentiment Analysis."""

from reviewsense_lite.engine import (
    NEGATIONS,
    NEG_LEXICON,
    POS_LEXICON,
    analyze_csv_stream,
    analyze_review_batch,
    analyze_review_sentiment,
    clean_tokenize,
    explain_review_sentiment,
    stream_csv_reviews,
)

__version__ = "0.1.0"

__all__ = [
    "POS_LEXICON",
    "NEG_LEXICON",
    "NEGATIONS",
    "clean_tokenize",
    "analyze_review_sentiment",
    "explain_review_sentiment",
    "analyze_review_batch",
    "stream_csv_reviews",
    "analyze_csv_stream",
]
