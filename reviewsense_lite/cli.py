"""Command-line interface for ReviewSense Lite."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

from reviewsense_lite.engine import (
    analyze_csv_stream,
    analyze_review_batch,
    explain_review_sentiment,
    summarize_distribution,
)

REPORT_BENCHMARK_SUITE = [
    ("R01", "Battery life is amazing and the OLED display is crisp and fast.", "Positive", 4.400),
    ("R02", "Phone overheats quickly, camera is blurry, and battery drain is terrible.", "Negative", -6.900),
    ("R03", "Delivered on time. Standard packaging, average sound quality.", "Neutral", 0.000),
    ("R04", "Not bad at all, performance is smooth and reliable for daily tasks.", "Positive", 3.900),
    ("R05", "Superb build quality, fast charging, and worth every rupee.", "Positive", 4.500),
    ("R06", "Worst purchase ever. Screen crashes and touch response is laggy.", "Negative", -5.700),
    ("R07", "Camera is okay for daylight; battery lasts about one day.", "Neutral", 0.000),
    ("R08", "Build feels cheap and speaker volume is not good.", "Negative", -2.260),
    ("R09", "Display brightness is impressive and software feels very clean.", "Positive", 2.600),
    ("R10", "Defective charging port out of the box, completely disappointed.", "Negative", -3.900),
]


def run_benchmark(dataset_path: Optional[Path] = None) -> int:
    """Execute the 10-review benchmark suite and verify 100% classification accuracy."""
    cases: List[tuple] = []
    if dataset_path is not None:
        with dataset_path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                cases.append(
                    (
                        row.get("id", ""),
                        row["review"],
                        row["expected_sentiment"],
                        float(row["expected_score"]),
                    )
                )
    else:
        cases = list(REPORT_BENCHMARK_SUITE)

    reviews = [c[1] for c in cases]
    start = time.perf_counter()
    records, dist = analyze_review_batch(reviews)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    correct = 0
    print(f"{'ID':<5} {'Expected':<10} {'Predicted':<10} {'Score':>8}  Review")
    print("-" * 78)
    for (rid, _, expected_label, _), rec in zip(cases, records):
        pred = rec["sentiment"]
        score = rec["score"]
        if pred == expected_label:
            correct += 1
        snippet = str(rec["review"])[:42]
        print(f"{rid:<5} {expected_label:<10} {pred:<10} {score:>+8.3f}  {snippet}")

    total = len(cases)
    accuracy = (correct / total) * 100.0 if total else 0.0
    summary = summarize_distribution(dist, total=total)
    print("-" * 78)
    print(
        f"Accuracy: {correct}/{total} ({accuracy:.1f}%) | "
        f"Pos: {summary['Positive']['count']} ({summary['Positive']['percentage']}%), "
        f"Neu: {summary['Neutral']['count']} ({summary['Neutral']['percentage']}%), "
        f"Neg: {summary['Negative']['count']} ({summary['Negative']['percentage']}%) | "
        f"Runtime: {elapsed_ms:.3f} ms"
    )
    return 0 if correct == total else 1


def _cmd_predict(text: str, as_json: bool) -> int:
    result = explain_review_sentiment(text)
    if as_json:
        print(json.dumps(result, indent=2))
        return 0

    print(f"Sentiment : {result['sentiment']} ({result['score']:+.3f})")
    print(f"Tokens    : {result['tokens']}")
    if result["negation_flips"]:
        flipped = [
            f"{c['token']} ({c['base_weight']:+.2f} -> {c['effective_weight']:+.2f})"
            for c in result["contributions"]
            if c["negated"]
        ]
        print(f"Negated   : {', '.join(flipped)}")
    if result["notice"]:
        print(f"Notice    : {result['notice']}")
    return 0


def _cmd_batch(input_path: Path, column: str, json_out: Optional[Path]) -> int:
    if input_path.suffix.lower() == ".csv":
        report: Dict[str, object] = analyze_csv_stream(input_path, review_column=column)
    else:
        lines = [line.strip() for line in input_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        records, counts = analyze_review_batch(lines)
        report = {
            "total_reviews": len(records),
            "counts": counts,
            "distribution": summarize_distribution(counts, total=len(records)),
            "records": records,
        }

    dist = report["distribution"]
    print(f"Processed {report['total_reviews']} reviews from {input_path.name}")
    for cls in ("Positive", "Neutral", "Negative"):
        entry = dist[cls]
        print(f"  {cls:<8}: {entry['count']:>4} ({entry['percentage']:>6.2f}%)")

    if json_out is not None:
        json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {json_out}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="reviewsense-lite",
        description="ReviewSense Lite — CPU-only negation-aware sentiment analyzer.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pred = sub.add_parser("predict", help="Score a single product review")
    p_pred.add_argument("text", help="Raw review text")
    p_pred.add_argument("--json", action="store_true", help="Output JSON")

    p_batch = sub.add_parser("batch", help="Analyze a CSV or line-delimited review file")
    p_batch.add_argument("--input", required=True, type=Path, help="Path to CSV or TXT file")
    p_batch.add_argument("--column", default="review", help="CSV column containing review text")
    p_batch.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")

    p_bench = sub.add_parser("benchmark", help="Run the 10-review mobile benchmark suite")
    p_bench.add_argument("--dataset", type=Path, default=None, help="Optional benchmark CSV path")

    p_serve = sub.add_parser("serve", help="Launch the ReviewSense Lite Web Dashboard")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)

    args = parser.parse_args(argv)
    if args.command == "predict":
        return _cmd_predict(args.text, as_json=args.json)
    if args.command == "batch":
        return _cmd_batch(args.input, column=args.column, json_out=args.json_out)
    if args.command == "benchmark":
        return run_benchmark(args.dataset)
    if args.command == "serve":
        from reviewsense_lite.web import serve_dashboard

        serve_dashboard(host=args.host, port=args.port)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
