"""Tests for the GMH15 step-by-step web calibration console."""
from __future__ import annotations

from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_calibration_web as web  # noqa: E402


def test_web_console_serves_html_and_runs_dry_step():
    manager = web.RunnerManager()
    server = ThreadingHTTPServer(("127.0.0.1", 0), web.make_handler(manager))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        html = urllib.request.urlopen(f"{base}/", timeout=2).read().decode("utf-8")
        assert "GMH15 标定控制台" in html
        assert "tactile_baseline" in html
        assert "kin_thumb_cmc" in html

        req = urllib.request.Request(
            f"{base}/api/start",
            data=json.dumps({"step_id": "tactile_baseline", "side": "right", "dry_run": True}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        res = json.loads(urllib.request.urlopen(req, timeout=2).read().decode("utf-8"))
        assert res["ok"] is True

        # Wait for dry-run step to complete
        deadline = time.time() + 10.0
        final_status = None
        while time.time() < deadline:
            st = json.loads(urllib.request.urlopen(f"{base}/api/status?side=right", timeout=2).read().decode("utf-8"))
            final_status = st["steps"]["tactile_baseline"]["status"]
            if final_status != "running":
                break
            time.sleep(0.1)
        assert final_status == "done"
    finally:
        manager.stop()
        server.shutdown()
        server.server_close()
