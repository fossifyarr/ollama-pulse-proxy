"""Tests for the Ollama Pulse reverse proxy and PWA dashboard."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import ollama_stats_proxy as proxy  # noqa: E402


class _MockOllamaHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    in_flight_gate = threading.Event()
    in_flight_started = threading.Event()

    def log_message(self, format: str, *args) -> None:
        return

    def do_GET(self) -> None:
        if self.path == "/api/version":
            body = json.dumps({"version": "0.24.0"}).encode()
        elif self.path == "/api/ps":
            body = json.dumps({"models": [{"name": "gemma4:latest", "size_vram": 4096}]}).encode()
        else:
            body = b"Ollama is running"
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        _ = self.rfile.read(length)

        if self.path == "/api/generate":
            body = json.dumps(
                {
                    "model": "gemma4:latest",
                    "response": "Hello world",
                    "done": True,
                    "prompt_eval_count": 10,
                    "prompt_eval_duration": 100_000_000,
                    "eval_count": 20,
                    "eval_duration": 500_000_000,
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/api/chat":
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            self.in_flight_started.set()
            self.in_flight_gate.wait(timeout=3.0)

            chunks = [
                json.dumps({"model": "gemma4:latest", "message": {"content": "Hi"}, "done": False}).encode() + b"\n",
                json.dumps(
                    {
                        "model": "gemma4:latest",
                        "message": {"content": "!"},
                        "done": True,
                        "prompt_eval_count": 5,
                        "prompt_eval_duration": 50_000_000,
                        "eval_count": 30,
                        "eval_duration": 1_000_000_000,
                    }
                ).encode()
                + b"\n",
            ]
            for c in chunks:
                self.wfile.write(f"{len(c):x}\r\n".encode() + c + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            return

        if self.path == "/api/fail":
            body = json.dumps({"error": "model requires more system memory"}).encode()
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()


class TestStatsTracker(unittest.TestCase):
    """Unit tests for StatsTracker calculations and persistence."""

    def test_tracking_averages_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "stats.json"
            tracker = proxy.StatsTracker(rolling_window=3, state_file=str(state_path))

            # Polls (including HEAD / and /api/metrics/*) should not increment total_requests
            for method, path in [("GET", "/api/ps"), ("HEAD", "/"), ("GET", "/api/metrics/activity")]:
                counted = tracker.begin_request(method, path)
                self.assertFalse(counted)
                tracker.finish_request(counted=counted, path=path, status=200, latency_ms=2.0)

            # Two chat requests
            for lat, ttft, eval_cnt, eval_ns in [(100.0, 20.0, 40, 1_000_000_000), (200.0, 40.0, 60, 1_000_000_000)]:
                c = tracker.begin_request("POST", "/api/chat")
                self.assertTrue(c)
                tracker.finish_request(
                    counted=c,
                    path="/api/chat",
                    status=200,
                    latency_ms=lat,
                    ttft_ms=ttft,
                    model="gemma4:latest",
                    eval_count=eval_cnt,
                    eval_duration_ns=eval_ns,
                    prompt_eval_count=10,
                    prompt_eval_duration_ns=100_000_000,
                )

            snap = tracker.snapshot()
            self.assertEqual(snap["total_requests"], 2)
            self.assertEqual(snap["poll_requests"], 3)
            self.assertEqual(snap["chat_requests"], 2)
            self.assertEqual(snap["in_flight_requests"], 0)
            self.assertEqual(snap["avg_latency_ms"], 150.0)
            self.assertEqual(snap["avg_ttft_ms"], 30.0)
            self.assertEqual(snap["avg_tokens_per_sec"], 50.0)
            self.assertEqual(snap["total_eval_tokens"], 100)
            self.assertEqual(snap["last_model"], "gemma4:latest")

            tracker.save_state(force=True)
            reloaded = proxy.StatsTracker(rolling_window=3, state_file=str(state_path))
            rsnap = reloaded.snapshot()
            self.assertEqual(rsnap["total_requests"], 2)
            self.assertEqual(rsnap["total_eval_tokens"], 100)
            self.assertEqual(rsnap["avg_latency_ms"], 150.0)

            reloaded.reset()
            self.assertEqual(reloaded.snapshot()["total_requests"], 0)


class TestOllamaProxyServer(unittest.TestCase):
    """End-to-end proxy tests with a local mock Ollama server."""

    def setUp(self) -> None:
        _MockOllamaHandler.in_flight_gate.clear()
        _MockOllamaHandler.in_flight_started.clear()

        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), _MockOllamaHandler)
        self.upstream_port = self.upstream.server_address[1]
        self.upstream_thread = threading.Thread(target=self.upstream.serve_forever, daemon=True)
        self.upstream_thread.start()

        self.tracker = proxy.StatsTracker(rolling_window=10, state_file=None)
        self.proxy_srv = proxy.OllamaProxyServer(
            ("127.0.0.1", 0),
            upstream_url=f"http://127.0.0.1:{self.upstream_port}",
            tracker=self.tracker,
        )
        self.proxy_port = self.proxy_srv.server_address[1]
        self.proxy_thread = threading.Thread(target=self.proxy_srv.serve_forever, daemon=True)
        self.proxy_thread.start()

    def tearDown(self) -> None:
        self.proxy_srv.shutdown()
        self.proxy_srv.server_close()
        self.upstream.shutdown()
        self.upstream.server_close()

    def _url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.proxy_port}{path}"

    def test_proxy_passthrough_streaming_and_in_flight(self) -> None:
        # 1. Poll /api/version -> should not count toward total_requests
        with urllib.request.urlopen(self._url("/api/version"), timeout=3) as resp:
            self.assertEqual(json.loads(resp.read())["version"], "0.24.0")

        # 2. Non-streaming /api/generate
        req = urllib.request.Request(
            self._url("/api/generate"),
            data=json.dumps({"model": "gemma4:latest", "prompt": "hi", "stream": False}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            gen_data = json.loads(resp.read())
            self.assertEqual(gen_data["response"], "Hello world")

        # 3. Streaming /api/chat with in-flight inspection
        chat_result: list[bytes] = []

        def _run_chat() -> None:
            creq = urllib.request.Request(
                self._url("/api/chat"),
                data=json.dumps({"model": "gemma4:latest", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(creq, timeout=5) as resp:
                chat_result.append(resp.read())

        t = threading.Thread(target=_run_chat, daemon=True)
        t.start()
        self.assertTrue(_MockOllamaHandler.in_flight_started.wait(timeout=3))
        # Give proxy thread a moment to enter begin_request before reading /stats
        time.sleep(0.05)

        with urllib.request.urlopen(self._url("/stats"), timeout=3) as resp:
            mid_stats = json.loads(resp.read())
        self.assertEqual(mid_stats["in_flight_requests"], 1)
        self.assertEqual(len(mid_stats["active_requests"]), 1)
        self.assertEqual(mid_stats["active_requests"][0]["model"], "gemma4:latest")

        _MockOllamaHandler.in_flight_gate.set()
        t.join(timeout=3)
        self.assertFalse(t.is_alive())
        self.assertIn(b'"done": true', chat_result[0])

        with urllib.request.urlopen(self._url("/stats"), timeout=3) as resp:
            final_stats = json.loads(resp.read())

        self.assertEqual(final_stats["in_flight_requests"], 0)
        self.assertEqual(final_stats["active_requests"], [])
        self.assertEqual(len(final_stats["recent_requests"]), 2)
        self.assertEqual(final_stats["total_requests"], 2)
        self.assertEqual(final_stats["generate_requests"], 1)
        self.assertEqual(final_stats["chat_requests"], 1)
        self.assertEqual(final_stats["poll_requests"], 1)
        self.assertEqual(final_stats["total_eval_tokens"], 50)
        self.assertGreater(final_stats["avg_tokens_per_sec"], 30.0)

        # Prompt & response capture for both streaming /api/chat (most recent) and /api/generate
        chat_entry, gen_entry = final_stats["recent_requests"][0], final_stats["recent_requests"][1]
        self.assertEqual(chat_entry["prompt"], "[user]\nhi")
        self.assertEqual(chat_entry["response"], "Hi!")
        self.assertEqual(gen_entry["prompt"], "hi")
        self.assertEqual(gen_entry["response"], "Hello world")

        # Multimodal image stripping helper keeps base64 out of logs
        extracted = proxy._extract_request_prompt(
            {
                "system": "Be brief",
                "messages": [{"role": "user", "content": "Describe", "images": ["AAAA"]}],
            }
        )
        self.assertEqual(extracted, "[system]\nBe brief\n\n[user]\nDescribe\n[1 image(s)]")

        # Dashboard HTML served at /dashboard and browser GET /
        with urllib.request.urlopen(self._url("/dashboard"), timeout=3) as resp:
            dash_html = resp.read().decode("utf-8")
        self.assertIn("Ollama Pulse", dash_html)
        self.assertIn("/manifest.webmanifest", dash_html)
        self.assertIn("/icon-256.png", dash_html)

        browser_req = urllib.request.Request(self._url("/"), headers={"Accept": "text/html"})
        with urllib.request.urlopen(browser_req, timeout=3) as resp:
            self.assertIn("Ollama Pulse", resp.read().decode("utf-8"))

        # PWA manifest, service worker, and Ollama icon assets
        with urllib.request.urlopen(self._url("/manifest.webmanifest"), timeout=3) as resp:
            manifest = json.loads(resp.read())
        self.assertEqual(manifest["name"], "Ollama Pulse")
        self.assertEqual(manifest["display"], "standalone")

        with urllib.request.urlopen(self._url("/sw.js"), timeout=3) as resp:
            self.assertIn("ollama-pulse-v2", resp.read().decode("utf-8"))

        with urllib.request.urlopen(self._url("/icon-256.png"), timeout=3) as resp:
            self.assertTrue(resp.read().startswith(b"\x89PNG"))

        with urllib.request.urlopen(self._url("/icon-512.png"), timeout=3) as resp:
            self.assertTrue(resp.read().startswith(b"\x89PNG"))

        # API GET / still returns upstream "Ollama is running"
        with urllib.request.urlopen(self._url("/"), timeout=3) as resp:
            self.assertEqual(resp.read(), b"Ollama is running")

        # System telemetry present in /stats
        self.assertIn("system", final_stats)
        self.assertGreater(final_stats["system"]["memory_total_gib"], 0.0)
        self.assertGreaterEqual(final_stats["system"]["cpu_cores"], 1.0)
        self.assertIn("gpu_available", final_stats["system"])

        # Upstream JSON error body captured in last_error and recent_requests
        fail_req = urllib.request.Request(
            self._url("/api/fail"),
            data=json.dumps({"model": "gemma4:latest"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(fail_req, timeout=3)
        self.assertEqual(ctx.exception.code, 500)
        ctx.exception.close()

        with urllib.request.urlopen(self._url("/stats"), timeout=3) as resp:
            err_stats = json.loads(resp.read())
        self.assertEqual(err_stats["error_count"], 1)
        self.assertEqual(err_stats["last_error"], "model requires more system memory")
        self.assertEqual(err_stats["recent_requests"][0]["error"], "model requires more system memory")

        # 4. Reset via POST /stats/reset
        rreq = urllib.request.Request(self._url("/stats/reset"), data=b"", method="POST")
        with urllib.request.urlopen(rreq, timeout=3) as resp:
            reset_data = json.loads(resp.read())
        self.assertEqual(reset_data["total_requests"], 0)


if __name__ == "__main__":
    unittest.main()
