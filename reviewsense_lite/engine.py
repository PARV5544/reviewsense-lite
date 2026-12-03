"""Core negation-aware sentiment scoring engine for ReviewSense Lite."""

import csv
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple, Union

POS_LEXICON: Dict[str, float] = {
    "excellent": 2.0,
    "amazing": 2.0,
    "great": 1.6,
    "good": 1.2,
    "fast": 1.2,
    "smooth": 1.3,
    "crisp": 1.2,
    "bright": 1.0,
    "love": 1.8,
    "reliable": 1.4,
    "worth": 1.3,
    "superb": 2.0,
    "solid": 1.1,
    "impressive": 1.6,
    "long": 0.6,
    "clean": 1.0,
    "satisfied": 1.5,
    "best": 1.9,
    "awesome": 2.0,
    "happy": 1.4,
}

NEG_LEXICON: Dict[str, float] = {
    "bad": -1.5,
    "poor": -1.6,
    "terrible": -2.2,
    "awful": -2.2,
    "slow": -1.4,
    "laggy": -1.7,
    "heating": -1.5,
    "overheats": -1.8,
    "drain": -1.4,
    "broken": -2.0,
    "worst": -2.3,
    "disappointed": -1.8,
    "defective": -2.1,
    "waste": -2.0,
    "cheap": -1.3,
    "crash": -1.7,
    "crashes": -1.7,
    "blurry": -1.5,
    "issue": -1.1,
    "problem": -1.2,
}

NEGATIONS = {
    "not",
    "no",
    "never",
    "hardly",
    "barely",
    "neither",
    "isnt",
    "wasnt",
    "dont",
    "didnt",
}

POSITIVE_THRESHOLD = 0.6
NEGATIVE_THRESHOLD = -0.6
NEGATION_LOOKBACK_WINDOW = 2
NEGATION_MULTIPLIER = -0.8


def clean_tokenize(text: str) -> List[str]:
    """Lowercase text and extract alphanumeric tokens."""
    if not text:
        return []
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return [tok for tok in cleaned.split() if tok]


def classify_score(score: float) -> str:
    """Map continuous polarity score S(r) to Positive, Negative, or Neutral."""
    if score >= POSITIVE_THRESHOLD:
        return "Positive"
    if score <= NEGATIVE_THRESHOLD:
        return "Negative"
    return "Neutral"


def analyze_review_sentiment(text: str) -> Tuple[str, float, List[str]]:
    """Score a single product review using 2-token left lookback negation inversion.

    Returns (label, rounded_score, tokens).
    """
    tokens = clean_tokenize(text)
    if not tokens:
        return "Neutral", 0.0, tokens

    score = 0.0
    for i, tok in enumerate(tokens):
        weight = POS_LEXICON.get(tok, 0.0) + NEG_LEXICON.get(tok, 0.0)
        if weight != 0.0:
            lookback = tokens[max(0, i - NEGATION_LOOKBACK_WINDOW) : i]
            if any(neg in lookback for neg in NEGATIONS):
                weight = NEGATION_MULTIPLIER * weight
            score += weight

    return classify_score(score), round(score, 3), tokens


def explain_review_sentiment(text: str) -> Dict[str, object]:
    """Return sentiment verdict alongside per-token polarity weights and negation flips."""
    tokens = clean_tokenize(text)
    if not tokens:
        return {
            "sentiment": "Neutral",
            "score": 0.0,
            "tokens": [],
            "contributions": [],
            "negation_flips": 0,
            "notice": "Empty or whitespace-only review defaulted safely to Neutral (0.0).",
        }

    score = 0.0
    contributions: List[Dict[str, object]] = []
    flips = 0

    for i, tok in enumerate(tokens):
        base_weight = POS_LEXICON.get(tok, 0.0) + NEG_LEXICON.get(tok, 0.0)
        effective_weight = base_weight
        negated = False
        if base_weight != 0.0:
            lookback = tokens[max(0, i - NEGATION_LOOKBACK_WINDOW) : i]
            if any(neg in lookback for neg in NEGATIONS):
                effective_weight = NEGATION_MULTIPLIER * base_weight
                negated = True
                flips += 1
            score += effective_weight

        contributions.append(
            {
                "token": tok,
                "is_negation_cue": tok in NEGATIONS,
                "base_weight": round(base_weight, 3),
                "effective_weight": round(effective_weight, 3),
                "negated": negated,
            }
        )

    return {
        "sentiment": classify_score(score),
        "score": round(score, 3),
        "tokens": tokens,
        "contributions": contributions,
        "negation_flips": flips,
        "notice": None,
    }


def analyze_review_batch(
    reviews: Iterable[str],
) -> Tuple[List[Dict[str, object]], Dict[str, int]]:
    """Analyze a collection of reviews and return per-review verdicts and class counts."""
    dist: Counter = Counter()
    records: List[Dict[str, object]] = []
    for rev in reviews:
        label, score, _ = analyze_review_sentiment(rev)
        dist[label] += 1
        records.append({"review": rev, "sentiment": label, "score": score})
    return records, dict(dist)


def summarize_distribution(
    dist: Dict[str, int], total: Optional[int] = None
) -> Dict[str, Dict[str, float]]:
    """Convert raw sentiment counts into counts and percentages across all 3 classes."""
    resolved_total = total if total is not None else sum(dist.values())
    summary: Dict[str, Dict[str, float]] = {}
    for cls in ("Positive", "Neutral", "Negative"):
        count = dist.get(cls, 0)
        pct = round((count / resolved_total) * 100.0, 2) if resolved_total > 0 else 0.0
        summary[cls] = {"count": count, "percentage": pct}
    return summary


def stream_csv_reviews(
    csv_path: Union[str, Path],
    review_column: str = "review",
) -> Iterator[Tuple[int, str]]:
    """Stream reviews line-by-line from a CSV file to keep RAM usage O(1)."""
    path = Path(csv_path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or review_column not in reader.fieldnames:
            raise ValueError(
                f"Column '{review_column}' not found in {path.name}. "
                f"Available columns: {reader.fieldnames}"
            )
        for row_idx, row in enumerate(reader, start=1):
            yield row_idx, (row.get(review_column) or "")


def analyze_csv_stream(
    csv_path: Union[str, Path],
    review_column: str = "review",
) -> Dict[str, object]:
    """Stream-process a CSV file and compute individual verdicts plus distribution."""
    dist: Counter = Counter()
    records: List[Dict[str, object]] = []
    for row_idx, review_text in stream_csv_reviews(csv_path, review_column=review_column):
        label, score, _ = analyze_review_sentiment(review_text)
        dist[label] += 1
        records.append(
            {
                "row": row_idx,
                "review": review_text,
                "sentiment": label,
                "score": score,
            }
        )

    total = len(records)
    return {
        "total_reviews": total,
        "counts": dict(dist),
        "distribution": summarize_distribution(dict(dist), total=total),
        "records": records,
    }
