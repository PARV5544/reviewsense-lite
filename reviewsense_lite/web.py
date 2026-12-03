"""Zero-dependency HTTP dashboard server for ReviewSense Lite (Fig. 4 UI)."""

import csv
import io
import json
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Tuple

from reviewsense_lite.engine import (
    analyze_review_batch,
    explain_review_sentiment,
    summarize_distribution,
)

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ReviewSense Lite — Product Review Sentiment Analyzer</title>
  <style>
    :root {
      --navy: #0f2544;
      --slate: #1e293b;
      --muted: #64748b;
      --bg: #f8fafc;
      --card: #ffffff;
      --border: #cbd5e1;
      --pos: #15803d;
      --pos-bg: #dcfce7;
      --neu: #475569;
      --neu-bg: #e2e8f0;
      --neg: #b91c1c;
      --neg-bg: #fee2e2;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--slate);
    }
    header {
      background: var(--navy);
      color: #fff;
      padding: 16px 28px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 3px solid #d4af37;
    }
    header h1 { margin: 0; font-size: 1.15rem; letter-spacing: 0.2px; }
    header span { font-size: 0.85rem; color: #cbd5e1; }
    main {
      max-width: 1120px;
      margin: 24px auto;
      padding: 0 20px;
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 20px;
    }
    @media (max-width: 820px) { main { grid-template-columns: 1fr; } }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 20px;
      box-shadow: 0 2px 8px rgba(15, 37, 68, 0.05);
    }
    .card h2 {
      margin: 0 0 12px;
      font-size: 0.9rem;
      letter-spacing: 0.6px;
      text-transform: uppercase;
      color: var(--navy);
    }
    textarea {
      width: 100%;
      min-height: 110px;
      padding: 10px 12px;
      border: 1px solid var(--border);
      border-radius: 8px;
      font: inherit;
      resize: vertical;
    }
    .row-actions {
      display: flex;
      gap: 10px;
      align-items: center;
      margin-top: 12px;
      flex-wrap: wrap;
    }
    button {
      background: var(--navy);
      color: #fff;
      border: none;
      border-radius: 7px;
      padding: 9px 16px;
      font-weight: 600;
      cursor: pointer;
    }
    button.secondary {
      background: #e2e8f0;
      color: var(--slate);
    }
    .badge {
      display: inline-block;
      padding: 7px 12px;
      border-radius: 7px;
      font-weight: 700;
      font-size: 0.9rem;
    }
    .badge.Positive { background: var(--pos-bg); color: var(--pos); border: 1px solid #86efac; }
    .badge.Neutral { background: var(--neu-bg); color: var(--neu); border: 1px solid #cbd5e1; }
    .badge.Negative { background: var(--neg-bg); color: var(--neg); border: 1px solid #fca5a5; }
    .stacked-bar {
      display: flex;
      height: 30px;
      border-radius: 7px;
      overflow: hidden;
      margin: 12px 0;
      background: #e2e8f0;
      font-size: 0.8rem;
      font-weight: 700;
      color: #fff;
    }
    .seg { display: flex; align-items: center; justify-content: center; transition: width 0.25s; }
    .seg.pos { background: var(--pos); }
    .seg.neu { background: var(--neu); }
    .seg.neg { background: var(--neg); }
    .tokens { margin-top: 12px; display: flex; flex-wrap: wrap; gap: 6px; }
    .tok {
      font-size: 0.8rem;
      padding: 3px 8px;
      border-radius: 5px;
      background: #f1f5f9;
      border: 1px solid #e2e8f0;
    }
    .tok.cue { background: #fef3c7; border-color: #f59e0b; font-weight: 600; }
    .tok.flipped { background: #ede9fe; border-color: #8b5cf6; font-weight: 600; }
    .meta { font-size: 0.84rem; color: var(--muted); margin-top: 8px; }
    table { width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 0.85rem; }
    th, td { text-align: left; padding: 8px; border-bottom: 1px solid #e2e8f0; }
    th { color: var(--navy); font-weight: 600; }
    .full-width { grid-column: 1 / -1; }
  </style>
</head>
<body>
  <header>
    <h1>ReviewSense Lite — Product Review Sentiment Analyzer (Mobile Phones)</h1>
    <span>Mode: Single + Batch CSV · 8 GB CPU-Only</span>
  </header>

  <main>
    <section class="card">
      <h2>Single Review Predictor</h2>
      <textarea id="singleInput">Not bad at all, performance is smooth and reliable for daily tasks.</textarea>
      <div class="row-actions">
        <button onclick="analyzeSingle()">Analyze Review</button>
        <span id="singleBadge" class="badge Positive">Sentiment: POSITIVE (+3.900)</span>
      </div>
      <div id="tokenBreakdown" class="tokens"></div>
      <div id="singleMeta" class="meta"></div>
    </section>

    <section class="card">
      <h2>Batch Collection Distribution (<span id="batchN">N = 10</span>)</h2>
      <div class="stacked-bar" id="distBar">
        <div class="seg pos" style="width:40%">40% Pos</div>
        <div class="seg neu" style="width:20%">20% Neu</div>
        <div class="seg neg" style="width:40%">40% Neg</div>
      </div>
      <textarea id="batchInput" placeholder="Paste one review per line, or upload a CSV below..."></textarea>
      <div class="row-actions">
        <button onclick="analyzeBatch()">Analyze Batch</button>
        <button class="secondary" onclick="loadSampleSuite()">Load 10-Review Suite</button>
        <input type="file" id="csvFile" accept=".csv" onchange="uploadCsv(event)" />
      </div>
      <div id="batchMeta" class="meta"></div>
    </section>

    <section class="card full-width" id="tableCard" style="display:none;">
      <h2>Batch Review Verdicts</h2>
      <table>
        <thead>
          <tr><th>#</th><th>Review</th><th>Sentiment</th><th>Score</th></tr>
        </thead>
        <tbody id="batchRows"></tbody>
      </table>
    </section>
  </main>

  <script>
    const SAMPLE_REVIEWS = [
      "Battery life is amazing and the OLED display is crisp and fast.",
      "Phone overheats quickly, camera is blurry, and battery drain is terrible.",
      "Delivered on time. Standard packaging, average sound quality.",
      "Not bad at all, performance is smooth and reliable for daily tasks.",
      "Superb build quality, fast charging, and worth every rupee.",
      "Worst purchase ever. Screen crashes and touch response is laggy.",
      "Camera is okay for daylight; battery lasts about one day.",
      "Build feels cheap and speaker volume is not good.",
      "Display brightness is impressive and software feels very clean.",
      "Defective charging port out of the box, completely disappointed."
    ];

    async function analyzeSingle() {
      const text = document.getElementById("singleInput").value;
      const resp = await fetch("/api/predict", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({text})
      });
      const data = await resp.json();
      const badge = document.getElementById("singleBadge");
      const sign = data.score >= 0 ? "+" : "";
      badge.className = "badge " + data.sentiment;
      badge.textContent = `Sentiment: ${data.sentiment.toUpperCase()} (${sign}${data.score.toFixed(3)})`;

      const tokDiv = document.getElementById("tokenBreakdown");
      tokDiv.innerHTML = "";
      (data.contributions || []).forEach(c => {
        const span = document.createElement("span");
        span.className = "tok" + (c.is_negation_cue ? " cue" : "") + (c.negated ? " flipped" : "");
        const w = c.effective_weight !== 0 ? ` (${c.effective_weight >= 0 ? "+" : ""}${c.effective_weight})` : "";
        span.textContent = c.token + w + (c.negated ? " [flipped]" : "");
        tokDiv.appendChild(span);
      });
      document.getElementById("singleMeta").textContent =
        data.notice || `Latency: ${data.latency_ms} ms · Negation flips: ${data.negation_flips}`;
    }

    function renderBatch(data) {
      const n = data.total_reviews;
      document.getElementById("batchN").textContent = `N = ${n}`;
      const d = data.distribution;
      const bar = document.getElementById("distBar");
      bar.innerHTML = `
        <div class="seg pos" style="width:${d.Positive.percentage}%">${d.Positive.percentage >= 10 ? Math.round(d.Positive.percentage) + '% Pos' : ''}</div>
        <div class="seg neu" style="width:${d.Neutral.percentage}%">${d.Neutral.percentage >= 10 ? Math.round(d.Neutral.percentage) + '% Neu' : ''}</div>
        <div class="seg neg" style="width:${d.Negative.percentage}%">${d.Negative.percentage >= 10 ? Math.round(d.Negative.percentage) + '% Neg' : ''}</div>
      `;
      document.getElementById("batchMeta").textContent =
        `Positive: ${d.Positive.count} (${d.Positive.percentage}%) · Neutral: ${d.Neutral.count} (${d.Neutral.percentage}%) · Negative: ${d.Negative.count} (${d.Negative.percentage}%) · Latency: ${data.latency_ms} ms`;

      const tbody = document.getElementById("batchRows");
      tbody.innerHTML = "";
      data.records.forEach((rec, i) => {
        const tr = document.createElement("tr");
        const sign = rec.score >= 0 ? "+" : "";
        tr.innerHTML = `<td>${i + 1}</td><td></td><td><span class="badge ${rec.sentiment}">${rec.sentiment}</span></td><td>${sign}${rec.score.toFixed(3)}</td>`;
        tr.children[1].textContent = rec.review;
        tbody.appendChild(tr);
      });
      document.getElementById("tableCard").style.display = n > 0 ? "block" : "none";
    }

    async function analyzeBatch() {
      const lines = document.getElementById("batchInput").value.split("\\n").map(s => s.trim()).filter(Boolean);
      const resp = await fetch("/api/batch", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({reviews: lines})
      });
      renderBatch(await resp.json());
    }

    function loadSampleSuite() {
      document.getElementById("batchInput").value = SAMPLE_REVIEWS.join("\\n");
      analyzeBatch();
    }

    async function uploadCsv(ev) {
      const file = ev.target.files[0];
      if (!file) return;
      const csvText = await file.text();
      const resp = await fetch("/api/batch-csv", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({csv_text: csvText, column: "review"})
      });
      const data = await resp.json();
      if (data.error) { alert(data.error); return; }
      renderBatch(data);
    }

    window.addEventListener("DOMContentLoaded", () => {
      analyzeSingle();
      loadSampleSuite();
    });
  </script>
</body>
</html>
"""


def parse_csv_text_reviews(csv_text: str, column: str = "review") -> List[str]:
    """Extract review strings from raw CSV payload."""
    reader = csv.DictReader(io.StringIO(csv_text))
    if reader.fieldnames is None or column not in reader.fieldnames:
        raise ValueError(f"Column '{column}' not found in CSV. Found: {reader.fieldnames}")
    return [(row.get(column) or "") for row in reader]


def handle_api_request(path: str, payload: Dict[str, object]) -> Tuple[int, Dict[str, object]]:
    """Pure request handler for /api/predict, /api/batch, and /api/batch-csv."""
    start = time.perf_counter()
    if path == "/api/predict":
        text = str(payload.get("text", ""))
        result = explain_review_sentiment(text)
        result["latency_ms"] = round((time.perf_counter() - start) * 1000.0, 3)
        return HTTPStatus.OK, result

    if path == "/api/batch":
        reviews = payload.get("reviews", [])
        if not isinstance(reviews, list):
            return HTTPStatus.BAD_REQUEST, {"error": "'reviews' must be a list of strings."}
        records, counts = analyze_review_batch([str(r) for r in reviews])
        return HTTPStatus.OK, {
            "total_reviews": len(records),
            "counts": counts,
            "distribution": summarize_distribution(counts, total=len(records)),
            "records": records,
            "latency_ms": round((time.perf_counter() - start) * 1000.0, 3),
        }

    if path == "/api/batch-csv":
        csv_text = str(payload.get("csv_text", ""))
        column = str(payload.get("column", "review"))
        try:
            reviews = parse_csv_text_reviews(csv_text, column=column)
        except ValueError as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
        records, counts = analyze_review_batch(reviews)
        return HTTPStatus.OK, {
            "total_reviews": len(records),
            "counts": counts,
            "distribution": summarize_distribution(counts, total=len(records)),
            "records": records,
            "latency_ms": round((time.perf_counter() - start) * 1000.0, 3),
        }

    return HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"}


class ReviewSenseHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the ReviewSense Lite UI and JSON APIs."""

    def _send_json(self, status: int, body: Dict[str, object]) -> None:
        raw = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/" or self.path == "/index.html":
            raw = DASHBOARD_HTML.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif self.path == "/health":
            self._send_json(HTTPStatus.OK, {"status": "ok", "service": "reviewsense-lite"})
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
            return
        status, response = handle_api_request(self.path, payload)
        self._send_json(status, response)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


def serve_dashboard(host: str = "127.0.0.1", port: int = 8080) -> None:
    """Start the local ReviewSense Lite HTTP dashboard server."""
    server = ThreadingHTTPServer((host, port), ReviewSenseHandler)
    print(f"ReviewSense Lite dashboard running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
