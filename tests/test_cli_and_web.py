import json
import threading
import urllib.request
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from pathlib import Path

from reviewsense_lite.cli import main
from reviewsense_lite.web import ReviewSenseHandler, handle_api_request, parse_csv_text_reviews

SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "sample_mobile_reviews.csv"


def test_cli_benchmark_passes(capsys):
    code = main(["benchmark"])
    assert code == 0
    out = capsys.readouterr().out
    assert "Accuracy: 10/10 (100.0%)" in out


def test_cli_benchmark_from_csv(capsys):
    code = main(["benchmark", "--dataset", str(SAMPLE_CSV)])
    assert code == 0
    assert "10/10 (100.0%)" in capsys.readouterr().out


def test_cli_predict_json(capsys):
    code = main(["predict", "Build feels cheap and speaker volume is not good.", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["sentiment"] == "Negative"
    assert payload["score"] == -2.26
    assert payload["negation_flips"] == 1


def test_cli_batch_csv_and_txt(tmp_path: Path, capsys):
    json_out = tmp_path / "out.json"
    code = main(["batch", "--input", str(SAMPLE_CSV), "--json-out", str(json_out)])
    assert code == 0
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["total_reviews"] == 10

    txt_file = tmp_path / "reviews.txt"
    txt_file.write_text("amazing screen\nterrible battery\n", encoding="utf-8")
    code2 = main(["batch", "--input", str(txt_file)])
    assert code2 == 0
    assert "Processed 2 reviews" in capsys.readouterr().out


def test_web_api_handlers():
    status, pred = handle_api_request("/api/predict", {"text": "Not bad at all"})
    assert status == HTTPStatus.OK
    assert pred["sentiment"] == "Positive"
    assert pred["negation_flips"] == 1

    status_b, batch = handle_api_request(
        "/api/batch",
        {"reviews": ["amazing screen", "overheats and laggy", "delivered on time"]},
    )
    assert status_b == HTTPStatus.OK
    assert batch["total_reviews"] == 3
    assert batch["counts"] == {"Positive": 1, "Negative": 1, "Neutral": 1}

    csv_text = "review\namazing battery\nterrible camera\n"
    assert parse_csv_text_reviews(csv_text) == ["amazing battery", "terrible camera"]
    status_c, batch_csv = handle_api_request("/api/batch-csv", {"csv_text": csv_text})
    assert status_c == HTTPStatus.OK
    assert batch_csv["total_reviews"] == 2

    status_err, _ = handle_api_request("/api/batch-csv", {"csv_text": "wrong\nval\n"})
    assert status_err == HTTPStatus.BAD_REQUEST

    status_404, _ = handle_api_request("/api/unknown", {})
    assert status_404 == HTTPStatus.NOT_FOUND


def test_live_http_dashboard_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), ReviewSenseHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "ReviewSense Lite" in html

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as resp:
            assert json.loads(resp.read().decode("utf-8"))["status"] == "ok"

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/predict",
            data=json.dumps({"text": "Amazing display"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            assert body["sentiment"] == "Positive"
    finally:
        server.shutdown()
        server.server_close()
