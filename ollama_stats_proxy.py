#!/usr/bin/env python3
"""Ollama Pulse — lightweight zero-dependency HTTP reverse proxy & telemetry exporter.

Sits in front of Ollama (default upstream http://127.0.0.1:11434), transparently
streams all Ollama API / OpenAI-compatible requests and responses, and exposes
real-time request counts, in-flight concurrency, latencies, TTFT, and token/s
metrics at GET /stats (and POST /stats/reset).
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import urlparse

PROXY_VERSION = "1.0.0"

_LOGGER = logging.getLogger("ollama_stats_proxy")

HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)

INFERENCE_PATHS = frozenset(
    {
        "/api/generate",
        "/api/chat",
        "/api/embed",
        "/api/embeddings",
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/embeddings",
    }
)

POLL_PATHS = frozenset(
    {
        "/",
        "/api/ps",
        "/api/tags",
        "/api/version",
        "/api/status",
        "/api/events",
        "/v1/models",
        "/favicon.ico",
        "/robots.txt",
    }
)


def _classify_endpoint(method: str, path: str) -> str:
    """Classify an HTTP request path into a metric bucket."""
    clean_path = path.split("?", 1)[0].rstrip("/") or "/"
    if method.upper() in ("GET", "HEAD") and (
        clean_path in POLL_PATHS or clean_path.startswith("/api/metrics")
    ):
        return "poll"
    if clean_path in ("/api/chat", "/v1/chat/completions"):
        return "chat"
    if clean_path in ("/api/generate", "/v1/completions"):
        return "generate"
    if clean_path in ("/api/embed", "/api/embeddings", "/v1/embeddings"):
        return "embed"
    return "other"


def _percentile(values: list[float], pct: float) -> float | None:
    """Calculate percentile from a list of numeric values."""
    if not values:
        return None
    sorted_vals = sorted(values)
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lower = int(idx)
    upper = min(lower + 1, len(sorted_vals) - 1)
    weight = idx - lower
    return sorted_vals[lower] * (1.0 - weight) + sorted_vals[upper] * weight


class StatsTracker:
    """Thread-safe metrics collector with rolling windows and JSON persistence."""

    def __init__(
        self,
        rolling_window: int = 50,
        state_file: str | None = None,
        count_polls: bool = False,
    ) -> None:
        """Initialize the tracker and load persisted counters if available."""
        self._lock = threading.Lock()
        self._start_time = time.monotonic()
        self._rolling_window = max(1, rolling_window)
        self._state_file = Path(state_file) if state_file else None
        self._count_polls = count_polls
        self._last_save_ts = 0.0

        self._in_flight_requests = 0
        self._total_requests = 0
        self._poll_requests = 0
        self._inference_requests = 0
        self._chat_requests = 0
        self._generate_requests = 0
        self._embed_requests = 0
        self._other_requests = 0
        self._success_requests = 0
        self._error_count = 0

        self._latency_sum_ms = 0.0
        self._latency_count = 0
        self._ttft_sum_ms = 0.0
        self._ttft_count = 0
        self._eval_tokens_sum = 0
        self._prompt_tokens_sum = 0
        self._eval_duration_ns_sum = 0
        self._prompt_duration_ns_sum = 0

        self._last_latency_ms: float | None = None
        self._last_ttft_ms: float | None = None
        self._last_tokens_per_sec: float | None = None
        self._last_model: str | None = None
        self._last_endpoint: str | None = None
        self._last_status: int | None = None
        self._last_request_at: str | None = None
        self._last_error: str | None = None

        self._recent_latencies_ms: deque[float] = deque(maxlen=self._rolling_window)
        self._recent_ttft_ms: deque[float] = deque(maxlen=self._rolling_window)
        self._recent_tok_s: deque[float] = deque(maxlen=self._rolling_window)
        self._request_timestamps: deque[float] = deque()
        self._recent_requests: deque[dict[str, Any]] = deque(maxlen=25)
        self._active_requests: dict[int, dict[str, Any]] = {}
        self._next_request_id = 0

        self._load_state()

    def _load_state(self) -> None:
        if not self._state_file or not self._state_file.exists():
            return
        try:
            data = json.loads(self._state_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as err:
            _LOGGER.warning("Could not load persisted stats from %s: %s", self._state_file, err)
            return

        with self._lock:
            self._total_requests = int(data.get("total_requests", 0))
            self._poll_requests = int(data.get("poll_requests", 0))
            self._inference_requests = int(data.get("inference_requests", 0))
            self._chat_requests = int(data.get("chat_requests", 0))
            self._generate_requests = int(data.get("generate_requests", 0))
            self._embed_requests = int(data.get("embed_requests", 0))
            self._other_requests = int(data.get("other_requests", 0))
            self._success_requests = int(data.get("success_requests", 0))
            self._error_count = int(data.get("error_count", 0))
            self._latency_sum_ms = float(data.get("latency_sum_ms", 0.0))
            self._latency_count = int(data.get("latency_count", 0))
            self._ttft_sum_ms = float(data.get("ttft_sum_ms", 0.0))
            self._ttft_count = int(data.get("ttft_count", 0))
            self._eval_tokens_sum = int(data.get("eval_tokens_sum", 0))
            self._prompt_tokens_sum = int(data.get("prompt_tokens_sum", 0))
            self._eval_duration_ns_sum = int(data.get("eval_duration_ns_sum", 0))
            self._prompt_duration_ns_sum = int(data.get("prompt_duration_ns_sum", 0))
            self._last_latency_ms = data.get("last_latency_ms")
            self._last_ttft_ms = data.get("last_ttft_ms")
            self._last_tokens_per_sec = data.get("last_tokens_per_sec")
            self._last_model = data.get("last_model")
            self._last_endpoint = data.get("last_endpoint")
            self._last_status = data.get("last_status")
            self._last_request_at = data.get("last_request_at")
            self._last_error = data.get("last_error")
            recent = data.get("recent_requests")
            if isinstance(recent, list):
                self._recent_requests.extend(recent[:25])

    def save_state(self, force: bool = False) -> None:
        """Persist cumulative counters atomically to disk."""
        if not self._state_file:
            return
        now = time.monotonic()
        if not force and (now - self._last_save_ts) < 5.0:
            return
        with self._lock:
            payload = {
                "total_requests": self._total_requests,
                "poll_requests": self._poll_requests,
                "inference_requests": self._inference_requests,
                "chat_requests": self._chat_requests,
                "generate_requests": self._generate_requests,
                "embed_requests": self._embed_requests,
                "other_requests": self._other_requests,
                "success_requests": self._success_requests,
                "error_count": self._error_count,
                "latency_sum_ms": self._latency_sum_ms,
                "latency_count": self._latency_count,
                "ttft_sum_ms": self._ttft_sum_ms,
                "ttft_count": self._ttft_count,
                "eval_tokens_sum": self._eval_tokens_sum,
                "prompt_tokens_sum": self._prompt_tokens_sum,
                "eval_duration_ns_sum": self._eval_duration_ns_sum,
                "prompt_duration_ns_sum": self._prompt_duration_ns_sum,
                "last_latency_ms": self._last_latency_ms,
                "last_ttft_ms": self._last_ttft_ms,
                "last_tokens_per_sec": self._last_tokens_per_sec,
                "last_model": self._last_model,
                "last_endpoint": self._last_endpoint,
                "last_status": self._last_status,
                "last_request_at": self._last_request_at,
                "last_error": self._last_error,
                "active_requests": [
                    {
                        "endpoint": info["endpoint"],
                        "model": info["model"],
                        "elapsed_ms": round((now_mono - info["started_mono"]) * 1000.0, 1),
                    }
                    for info in self._active_requests.values()
                ],
                "recent_requests": list(self._recent_requests),
            }
            self._last_save_ts = now

        try:
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self._state_file.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp_path, self._state_file)
        except OSError as err:
            _LOGGER.warning("Failed to save stats to %s: %s", self._state_file, err)

    def begin_request(
        self,
        method: str,
        path: str,
        model: str | None = None,
    ) -> int:
        """Mark request start; return request id (>0) if tracked, else 0."""
        category = _classify_endpoint(method, path)
        if category == "poll" and not self._count_polls:
            with self._lock:
                self._poll_requests += 1
            return 0

        clean_path = path.split("?", 1)[0].rstrip("/") or "/"
        with self._lock:
            self._in_flight_requests += 1
            self._next_request_id += 1
            req_id = self._next_request_id
            self._active_requests[req_id] = {
                "endpoint": clean_path,
                "model": model,
                "started_mono": time.monotonic(),
            }
        return req_id

    def finish_request(
        self,
        *,
        counted: int | bool,
        path: str,
        status: int,
        latency_ms: float,
        ttft_ms: float | None = None,
        model: str | None = None,
        eval_count: int = 0,
        eval_duration_ns: int = 0,
        prompt_eval_count: int = 0,
        prompt_eval_duration_ns: int = 0,
        error: str | None = None,
        prompt: str | None = None,
        response: str | None = None,
        thinking: str | None = None,
    ) -> None:
        """Record completed request metrics and decrement in-flight counter."""
        if not counted:
            return

        clean_path = path.split("?", 1)[0].rstrip("/") or "/"
        category = _classify_endpoint("POST", clean_path)
        is_inference = clean_path in INFERENCE_PATHS
        now_mono = time.monotonic()
        now_iso = datetime.now(timezone.utc).isoformat()

        with self._lock:
            if isinstance(counted, int) and not isinstance(counted, bool):
                self._active_requests.pop(counted, None)
            self._in_flight_requests = max(0, self._in_flight_requests - 1)
            self._total_requests += 1
            if is_inference:
                self._inference_requests += 1

            if category == "chat":
                self._chat_requests += 1
            elif category == "generate":
                self._generate_requests += 1
            elif category == "embed":
                self._embed_requests += 1
            else:
                self._other_requests += 1

            if error or status >= 400:
                self._error_count += 1
                if error:
                    self._last_error = error
                elif status >= 400:
                    self._last_error = f"HTTP {status} on {clean_path}"
            else:
                self._success_requests += 1

            self._latency_sum_ms += latency_ms
            self._latency_count += 1
            self._last_latency_ms = round(latency_ms, 2)
            self._recent_latencies_ms.append(latency_ms)

            if ttft_ms is not None and is_inference and not error and status < 400:
                self._ttft_sum_ms += ttft_ms
                self._ttft_count += 1
                self._last_ttft_ms = round(ttft_ms, 2)
                self._recent_ttft_ms.append(ttft_ms)

            if eval_count > 0:
                self._eval_tokens_sum += eval_count
            if prompt_eval_count > 0:
                self._prompt_tokens_sum += prompt_eval_count
            if eval_duration_ns > 0:
                self._eval_duration_ns_sum += eval_duration_ns
            if prompt_eval_duration_ns > 0:
                self._prompt_duration_ns_sum += prompt_eval_duration_ns

            tok_s_val: float | None = None
            if eval_count > 0 and eval_duration_ns > 0:
                tok_s = eval_count / (eval_duration_ns / 1_000_000_000.0)
                tok_s_val = round(tok_s, 2)
                self._last_tokens_per_sec = tok_s_val
                self._recent_tok_s.append(tok_s)

            if model:
                self._last_model = model
            self._last_endpoint = clean_path
            self._last_status = status
            self._last_request_at = now_iso

            self._recent_requests.appendleft(
                {
                    "timestamp": now_iso,
                    "endpoint": clean_path,
                    "model": model,
                    "status": status,
                    "latency_ms": round(latency_ms, 2),
                    "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None and is_inference else None,
                    "tokens_per_sec": tok_s_val,
                    "eval_tokens": eval_count,
                    "prompt_tokens": prompt_eval_count,
                    "error": error,
                    "prompt": prompt,
                    "response": response,
                    "thinking": thinking,
                }
            )

            self._request_timestamps.append(now_mono)
            cutoff_5m = now_mono - 300.0
            while self._request_timestamps and self._request_timestamps[0] < cutoff_5m:
                self._request_timestamps.popleft()

        self.save_state(force=False)

    def reset(self) -> None:
        """Reset all counters and rolling windows."""
        with self._lock:
            self._total_requests = 0
            self._poll_requests = 0
            self._inference_requests = 0
            self._chat_requests = 0
            self._generate_requests = 0
            self._embed_requests = 0
            self._other_requests = 0
            self._success_requests = 0
            self._error_count = 0
            self._latency_sum_ms = 0.0
            self._latency_count = 0
            self._ttft_sum_ms = 0.0
            self._ttft_count = 0
            self._eval_tokens_sum = 0
            self._prompt_tokens_sum = 0
            self._eval_duration_ns_sum = 0
            self._prompt_duration_ns_sum = 0
            self._last_latency_ms = None
            self._last_ttft_ms = None
            self._last_tokens_per_sec = None
            self._last_model = None
            self._last_endpoint = None
            self._last_status = None
            self._last_request_at = None
            self._last_error = None
            self._recent_latencies_ms.clear()
            self._recent_ttft_ms.clear()
            self._recent_tok_s.clear()
            self._request_timestamps.clear()
            self._recent_requests.clear()
        self.save_state(force=True)

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of all tracked statistics."""
        now_mono = time.monotonic()
        with self._lock:
            cutoff_5m = now_mono - 300.0
            cutoff_1m = now_mono - 60.0
            while self._request_timestamps and self._request_timestamps[0] < cutoff_5m:
                self._request_timestamps.popleft()

            req_5m = len(self._request_timestamps)
            req_1m = sum(1 for ts in self._request_timestamps if ts >= cutoff_1m)

            avg_latency_ms = (
                round(self._latency_sum_ms / self._latency_count, 2)
                if self._latency_count > 0
                else 0.0
            )
            rolling_avg_latency_ms = (
                round(sum(self._recent_latencies_ms) / len(self._recent_latencies_ms), 2)
                if self._recent_latencies_ms
                else avg_latency_ms
            )
            p95_val = _percentile(list(self._recent_latencies_ms), 95.0)

            avg_ttft_ms = (
                round(self._ttft_sum_ms / self._ttft_count, 2)
                if self._ttft_count > 0
                else 0.0
            )
            rolling_avg_ttft_ms = (
                round(sum(self._recent_ttft_ms) / len(self._recent_ttft_ms), 2)
                if self._recent_ttft_ms
                else avg_ttft_ms
            )

            avg_tok_s = (
                round(
                    self._eval_tokens_sum / (self._eval_duration_ns_sum / 1_000_000_000.0),
                    2,
                )
                if self._eval_duration_ns_sum > 0
                else 0.0
            )
            rolling_avg_tok_s = (
                round(sum(self._recent_tok_s) / len(self._recent_tok_s), 2)
                if self._recent_tok_s
                else avg_tok_s
            )
            avg_prompt_tok_s = (
                round(
                    self._prompt_tokens_sum
                    / (self._prompt_duration_ns_sum / 1_000_000_000.0),
                    2,
                )
                if self._prompt_duration_ns_sum > 0
                else 0.0
            )

            total_tokens = self._eval_tokens_sum + self._prompt_tokens_sum
            avg_tokens_per_req = (
                round(self._eval_tokens_sum / self._inference_requests, 1)
                if self._inference_requests > 0
                else 0.0
            )
            error_rate_pct = (
                round((self._error_count / self._total_requests) * 100.0, 2)
                if self._total_requests > 0
                else 0.0
            )

            return {
                "proxy_version": PROXY_VERSION,
                "uptime_seconds": int(now_mono - self._start_time),
                "in_flight_requests": self._in_flight_requests,
                "total_requests": self._total_requests,
                "poll_requests": self._poll_requests,
                "inference_requests": self._inference_requests,
                "chat_requests": self._chat_requests,
                "generate_requests": self._generate_requests,
                "embed_requests": self._embed_requests,
                "other_requests": self._other_requests,
                "success_requests": self._success_requests,
                "error_count": self._error_count,
                "error_rate_pct": error_rate_pct,
                "avg_latency_ms": avg_latency_ms,
                "rolling_avg_latency_ms": rolling_avg_latency_ms,
                "p95_latency_ms": round(p95_val, 2) if p95_val is not None else 0.0,
                "last_latency_ms": self._last_latency_ms,
                "avg_ttft_ms": avg_ttft_ms,
                "rolling_avg_ttft_ms": rolling_avg_ttft_ms,
                "last_ttft_ms": self._last_ttft_ms,
                "avg_tokens_per_sec": avg_tok_s,
                "rolling_avg_tokens_per_sec": rolling_avg_tok_s,
                "last_tokens_per_sec": self._last_tokens_per_sec,
                "avg_prompt_eval_tok_s": avg_prompt_tok_s,
                "total_prompt_tokens": self._prompt_tokens_sum,
                "total_eval_tokens": self._eval_tokens_sum,
                "total_tokens": total_tokens,
                "avg_tokens_per_request": avg_tokens_per_req,
                "requests_per_minute": float(req_1m),
                "requests_per_5min": round(req_5m / 5.0, 2),
                "rolling_window_size": self._rolling_window,
                "last_model": self._last_model,
                "last_endpoint": self._last_endpoint,
                "last_status": self._last_status,
                "last_request_at": self._last_request_at,
                "last_error": self._last_error,
                "active_requests": [
                    {
                        "endpoint": info["endpoint"],
                        "model": info["model"],
                        "elapsed_ms": round((now_mono - info["started_mono"]) * 1000.0, 1),
                    }
                    for info in self._active_requests.values()
                ],
                "recent_requests": list(self._recent_requests),
            }


def _truncate_text(text: str, max_chars: int) -> str:
    """Truncate text cleanly to max_chars."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}\n... [truncated {len(text) - max_chars} chars]"


def _append_bounded(parts: list[str], cur_len: int, text: str, max_chars: int) -> int:
    """Append text chunk to parts list without exceeding max_chars."""
    if not text or (max_chars > 0 and cur_len >= max_chars):
        return cur_len
    if max_chars > 0 and cur_len + len(text) > max_chars:
        remaining = max_chars - cur_len
        parts.append(text[:remaining] + "\n... [truncated]")
        return max_chars
    parts.append(text)
    return cur_len + len(text)


def _extract_request_prompt(req_json: dict[str, Any], max_chars: int = 4000) -> str | None:
    """Extract readable prompt/messages text from an Ollama or OpenAI request."""
    sections: list[str] = []

    if isinstance(req_json.get("system"), str) and req_json["system"].strip():
        sections.append(f"[system]\n{req_json['system']}")

    messages = req_json.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role") or "user"
            content = msg.get("content")
            text = ""
            if isinstance(content, str):
                text = content
            elif isinstance(content, list):
                text_bits = []
                img_count = 0
                for item in content:
                    if isinstance(item, dict):
                        if item.get("type") == "text" and isinstance(item.get("text"), str):
                            text_bits.append(item["text"])
                        elif item.get("type") == "image_url":
                            img_count += 1
                if img_count:
                    text_bits.append(f"[{img_count} image(s)]")
                text = "\n".join(text_bits)
            images = msg.get("images")
            if isinstance(images, list) and images:
                suffix = f"[{len(images)} image(s)]"
                text = f"{text}\n{suffix}".strip() if text else suffix
            sections.append(f"[{role}]\n{text}")
    elif isinstance(req_json.get("prompt"), str):
        text = req_json["prompt"]
        images = req_json.get("images")
        if isinstance(images, list) and images:
            text = f"{text}\n[{len(images)} image(s)]".strip()
        sections.append(text)
    elif req_json.get("input") is not None:
        inp = req_json["input"]
        if isinstance(inp, str):
            sections.append(inp)
        elif isinstance(inp, list):
            sections.append("\n".join(str(x) for x in inp[:10]))

    if not sections:
        return None
    return _truncate_text("\n\n".join(sections), max_chars)


def _extract_metrics_from_json_line(
    line_bytes: bytes,
    acc: dict[str, Any],
    max_chars: int = 4000,
    capture_content: bool = True,
) -> None:
    """Inspect a single NDJSON or SSE line from Ollama / OpenAI response."""
    line = line_bytes.strip()
    if not line:
        return
    if line.startswith(b"data:"):
        line = line[5:].strip()
    if not line or line == b"[DONE]":
        return
    try:
        obj = json.loads(line)
    except ValueError:
        return
    if not isinstance(obj, dict):
        return

    if isinstance(obj.get("model"), str) and obj["model"]:
        acc["model"] = obj["model"]
    if isinstance(obj.get("error"), str) and obj["error"]:
        acc["error"] = obj["error"]

    if capture_content:
        resp_parts: list[str] = acc.setdefault("response_parts", [])
        think_parts: list[str] = acc.setdefault("thinking_parts", [])
        resp_len = int(acc.get("response_len", 0))
        think_len = int(acc.get("thinking_len", 0))

        # Ollama /api/chat chunk or final JSON
        msg = obj.get("message")
        if isinstance(msg, dict):
            if isinstance(msg.get("content"), str) and msg["content"]:
                resp_len = _append_bounded(resp_parts, resp_len, msg["content"], max_chars)
            if isinstance(msg.get("thinking"), str) and msg["thinking"]:
                think_len = _append_bounded(think_parts, think_len, msg["thinking"], max_chars)

        # Ollama /api/generate chunk or final JSON
        if isinstance(obj.get("response"), str) and obj["response"]:
            resp_len = _append_bounded(resp_parts, resp_len, obj["response"], max_chars)
        if isinstance(obj.get("thinking"), str) and obj["thinking"]:
            think_len = _append_bounded(think_parts, think_len, obj["thinking"], max_chars)

        # OpenAI-compatible /v1/chat/completions & /v1/completions
        choices = obj.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                delta = first.get("delta")
                cmsg = first.get("message")
                if isinstance(delta, dict) and isinstance(delta.get("content"), str) and delta["content"]:
                    resp_len = _append_bounded(resp_parts, resp_len, delta["content"], max_chars)
                elif isinstance(cmsg, dict) and isinstance(cmsg.get("content"), str) and cmsg["content"]:
                    resp_len = _append_bounded(resp_parts, resp_len, cmsg["content"], max_chars)
                elif isinstance(first.get("text"), str) and first["text"]:
                    resp_len = _append_bounded(resp_parts, resp_len, first["text"], max_chars)

        acc["response_len"] = resp_len
        acc["thinking_len"] = think_len

    # Native Ollama metrics (present in final stream chunk or non-stream JSON)
    if obj.get("eval_count") is not None:
        acc["eval_count"] = int(obj["eval_count"])
    if obj.get("eval_duration") is not None:
        acc["eval_duration_ns"] = int(obj["eval_duration"])
    if obj.get("prompt_eval_count") is not None:
        acc["prompt_eval_count"] = int(obj["prompt_eval_count"])
    if obj.get("prompt_eval_duration") is not None:
        acc["prompt_eval_duration_ns"] = int(obj["prompt_eval_duration"])

    # OpenAI-compatible usage fallback
    usage = obj.get("usage")
    if isinstance(usage, dict):
        if acc.get("eval_count", 0) == 0 and usage.get("completion_tokens") is not None:
            acc["eval_count"] = int(usage["completion_tokens"])
        if acc.get("prompt_eval_count", 0) == 0 and usage.get("prompt_tokens") is not None:
            acc["prompt_eval_count"] = int(usage["prompt_tokens"])


class SystemMonitor:
    """Thread-safe Linux CPU, memory, and GPU telemetry collector."""

    def __init__(self, cache_seconds: float = 1.5) -> None:
        """Initialize monitor state and baseline CPU counters."""
        self._lock = threading.Lock()
        self._cache_seconds = cache_seconds
        self._last_sample_mono = 0.0
        self._cached: dict[str, Any] = {}
        self._prev_proc_total: int | None = None
        self._prev_proc_idle: int | None = None
        self._prev_cg_usage_usec: int | None = None
        self._prev_cg_mono: float | None = None
        self._nvidia_smi = shutil.which("nvidia-smi")

    @staticmethod
    def _read_text(path: str) -> str | None:
        try:
            return Path(path).read_text(encoding="utf-8").strip()
        except OSError:
            return None

    def _effective_cpu_count(self) -> float:
        cg_max = self._read_text("/sys/fs/cgroup/cpu.max")
        if cg_max:
            parts = cg_max.split()
            if len(parts) == 2 and parts[0] != "max":
                try:
                    quota = int(parts[0])
                    period = int(parts[1])
                    if quota > 0 and period > 0:
                        return round(quota / period, 2)
                except ValueError:
                    pass
        return float(os.cpu_count() or 1)

    def _sample_cpu_percent(self, cpu_cores: float) -> float | None:
        # Prefer cgroup v2 usage_usec when a cpu.max quota is configured
        cg_stat = self._read_text("/sys/fs/cgroup/cpu.stat")
        if cg_stat:
            for line in cg_stat.splitlines():
                if line.startswith("usage_usec "):
                    try:
                        usage_usec = int(line.split()[1])
                    except (IndexError, ValueError):
                        break
                    now_mono = time.monotonic()
                    if self._prev_cg_usage_usec is not None and self._prev_cg_mono is not None:
                        dt_usec = (now_mono - self._prev_cg_mono) * 1_000_000.0
                        du_usec = usage_usec - self._prev_cg_usage_usec
                        self._prev_cg_usage_usec = usage_usec
                        self._prev_cg_mono = now_mono
                        if dt_usec > 0 and cpu_cores > 0:
                            pct = (du_usec / (dt_usec * cpu_cores)) * 100.0
                            return round(max(0.0, min(100.0, pct)), 1)
                    else:
                        self._prev_cg_usage_usec = usage_usec
                        self._prev_cg_mono = now_mono
                    break

        proc_stat = self._read_text("/proc/stat")
        if proc_stat:
            first_line = proc_stat.splitlines()[0].split()
            if len(first_line) >= 5 and first_line[0] == "cpu":
                try:
                    vals = [int(v) for v in first_line[1:]]
                    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
                    total = sum(vals)
                    if self._prev_proc_total is not None and self._prev_proc_idle is not None:
                        dt = total - self._prev_proc_total
                        di = idle - self._prev_proc_idle
                        self._prev_proc_total = total
                        self._prev_proc_idle = idle
                        if dt > 0:
                            return round(max(0.0, min(100.0, ((dt - di) / dt) * 100.0)), 1)
                    else:
                        self._prev_proc_total = total
                        self._prev_proc_idle = idle
                except ValueError:
                    pass
        return None

    def _sample_memory(self) -> dict[str, Any]:
        meminfo_raw = self._read_text("/proc/meminfo") or ""
        mem_kb: dict[str, int] = {}
        for line in meminfo_raw.splitlines():
            if ":" not in line:
                continue
            key, rest = line.split(":", 1)
            parts = rest.strip().split()
            if parts:
                try:
                    mem_kb[key] = int(parts[0])
                except ValueError:
                    pass

        total_bytes = mem_kb.get("MemTotal", 0) * 1024
        avail_kb = mem_kb.get("MemAvailable")
        if avail_kb is None:
            avail_kb = mem_kb.get("MemFree", 0) + mem_kb.get("Buffers", 0) + mem_kb.get("Cached", 0)
        avail_bytes = avail_kb * 1024

        # Respect cgroup v2 memory.max if stricter than /proc/meminfo
        cg_mem_max = self._read_text("/sys/fs/cgroup/memory.max")
        cg_mem_cur = self._read_text("/sys/fs/cgroup/memory.current")
        if cg_mem_max and cg_mem_cur and cg_mem_max != "max":
            try:
                max_b = int(cg_mem_max)
                cur_b = int(cg_mem_cur)
                if 0 < max_b < total_bytes or total_bytes == 0:
                    total_bytes = max_b
                    avail_bytes = max(0, max_b - cur_b)
            except ValueError:
                pass

        used_bytes = max(0, total_bytes - avail_bytes)
        mem_pct = round((used_bytes / total_bytes) * 100.0, 1) if total_bytes > 0 else 0.0

        swap_total_bytes = mem_kb.get("SwapTotal", 0) * 1024
        swap_free_bytes = mem_kb.get("SwapFree", 0) * 1024
        swap_used_bytes = max(0, swap_total_bytes - swap_free_bytes)

        gib = 1024**3
        return {
            "memory_total_bytes": total_bytes,
            "memory_used_bytes": used_bytes,
            "memory_available_bytes": avail_bytes,
            "memory_total_gib": round(total_bytes / gib, 2),
            "memory_used_gib": round(used_bytes / gib, 2),
            "memory_available_gib": round(avail_bytes / gib, 2),
            "memory_percent": mem_pct,
            "swap_total_gib": round(swap_total_bytes / gib, 2),
            "swap_used_gib": round(swap_used_bytes / gib, 2),
        }

    @staticmethod
    def _parse_float(val: str) -> float | None:
        cleaned = val.strip()
        if not cleaned or cleaned.lower() in ("n/a", "[n/a]", "not supported", "[not supported]"):
            return None
        try:
            return float(cleaned)
        except ValueError:
            return None

    def _sample_gpus(self) -> list[dict[str, Any]]:
        if self._nvidia_smi:
            try:
                proc = subprocess.run(
                    [
                        self._nvidia_smi,
                        "--query-gpu=index,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                    check=False,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    gpus: list[dict[str, Any]] = []
                    for line in proc.stdout.strip().splitlines():
                        parts = [p.strip() for p in line.split(",")]
                        if len(parts) < 9:
                            continue
                        mem_used = self._parse_float(parts[4])
                        mem_total = self._parse_float(parts[5])
                        mem_pct = (
                            round((mem_used / mem_total) * 100.0, 1)
                            if mem_used is not None and mem_total and mem_total > 0
                            else None
                        )
                        gpus.append(
                            {
                                "index": int(parts[0]) if parts[0].isdigit() else 0,
                                "name": parts[1],
                                "utilization_percent": self._parse_float(parts[2]),
                                "memory_utilization_percent": self._parse_float(parts[3]),
                                "memory_used_mib": mem_used,
                                "memory_total_mib": mem_total,
                                "memory_percent": mem_pct,
                                "temperature_c": self._parse_float(parts[6]),
                                "power_w": self._parse_float(parts[7]),
                                "power_limit_w": self._parse_float(parts[8]),
                            }
                        )
                    if gpus:
                        return gpus
            except (OSError, subprocess.SubprocessError):
                pass

        # AMD ROCm / Linux DRM sysfs fallback
        drm_gpus: list[dict[str, Any]] = []
        for idx, card_dev in enumerate(sorted(Path("/sys/class/drm").glob("card[0-9]*/device"))):
            busy = self._read_text(str(card_dev / "gpu_busy_percent"))
            vram_used = self._read_text(str(card_dev / "mem_info_vram_used"))
            vram_total = self._read_text(str(card_dev / "mem_info_vram_total"))
            if busy is None and vram_total is None:
                continue
            used_mib = round(int(vram_used) / (1024**2), 1) if vram_used and vram_used.isdigit() else None
            total_mib = round(int(vram_total) / (1024**2), 1) if vram_total and vram_total.isdigit() else None
            mem_pct = round((used_mib / total_mib) * 100.0, 1) if used_mib is not None and total_mib else None
            temp_c = None
            for temp_file in sorted(card_dev.glob("hwmon/hwmon*/temp1_input")):
                raw_t = self._read_text(str(temp_file))
                if raw_t and raw_t.isdigit():
                    temp_c = round(int(raw_t) / 1000.0, 1)
                    break
            drm_gpus.append(
                {
                    "index": idx,
                    "name": self._read_text(str(card_dev / "product_name")) or f"GPU {idx}",
                    "utilization_percent": float(busy) if busy and busy.isdigit() else None,
                    "memory_utilization_percent": mem_pct,
                    "memory_used_mib": used_mib,
                    "memory_total_mib": total_mib,
                    "memory_percent": mem_pct,
                    "temperature_c": temp_c,
                    "power_w": None,
                    "power_limit_w": None,
                }
            )
        return drm_gpus

    def sample(self) -> dict[str, Any]:
        """Return cached or fresh CPU, memory, and GPU telemetry."""
        now_mono = time.monotonic()
        with self._lock:
            if self._cached and (now_mono - self._last_sample_mono) < self._cache_seconds:
                return dict(self._cached)

            cpu_cores = self._effective_cpu_count()
            cpu_pct = self._sample_cpu_percent(cpu_cores)
            mem = self._sample_memory()
            try:
                l1, l5, l15 = os.getloadavg()
            except OSError:
                l1, l5, l15 = 0.0, 0.0, 0.0

            gpus = self._sample_gpus()
            gpu_available = len(gpus) > 0
            primary_gpu = gpus[0] if gpu_available else {}

            total_gpu_mem_used = sum(g["memory_used_mib"] for g in gpus if g.get("memory_used_mib") is not None)
            total_gpu_mem_total = sum(g["memory_total_mib"] for g in gpus if g.get("memory_total_mib") is not None)
            utils = [g["utilization_percent"] for g in gpus if g.get("utilization_percent") is not None]
            temps = [g["temperature_c"] for g in gpus if g.get("temperature_c") is not None]
            powers = [g["power_w"] for g in gpus if g.get("power_w") is not None]

            result = {
                "cpu_percent": cpu_pct,
                "cpu_cores": cpu_cores,
                "load_1m": round(l1, 2),
                "load_5m": round(l5, 2),
                "load_15m": round(l15, 2),
                **mem,
                "gpu_available": gpu_available,
                "gpu_count": len(gpus),
                "gpu_name": primary_gpu.get("name"),
                "gpu_utilization_percent": round(sum(utils) / len(utils), 1) if utils else None,
                "gpu_memory_used_mib": round(total_gpu_mem_used, 1) if gpu_available and total_gpu_mem_total > 0 else None,
                "gpu_memory_total_mib": round(total_gpu_mem_total, 1) if gpu_available and total_gpu_mem_total > 0 else None,
                "gpu_memory_percent": (
                    round((total_gpu_mem_used / total_gpu_mem_total) * 100.0, 1)
                    if gpu_available and total_gpu_mem_total > 0
                    else None
                ),
                "gpu_temperature_c": round(max(temps), 1) if temps else None,
                "gpu_power_w": round(sum(powers), 1) if powers else None,
                "gpus": gpus,
            }
            self._cached = result
            self._last_sample_mono = now_mono
            return dict(result)


class OllamaProxyServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying upstream config and shared StatsTracker."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        upstream_url: str,
        tracker: StatsTracker,
        timeout_seconds: int = 600,
        system_monitor: SystemMonitor | None = None,
        log_content: bool = True,
        max_log_chars: int = 4000,
    ) -> None:
        """Initialize the proxy server."""
        parsed = urlparse(upstream_url)
        self.upstream_scheme = parsed.scheme or "http"
        self.upstream_host = parsed.hostname or "127.0.0.1"
        self.upstream_port = parsed.port or (443 if self.upstream_scheme == "https" else 11434)
        self.upstream_timeout = timeout_seconds
        self.tracker = tracker
        self.log_content = log_content
        self.max_log_chars = max_log_chars
        self.system_monitor = system_monitor or SystemMonitor()
        # Prime baseline CPU counters at startup so first /stats read has a delta
        self.system_monitor.sample()
        super().__init__(server_address, OllamaProxyHandler)


class OllamaProxyHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving /stats and streaming-proxying everything else."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        """Route HTTP access logs through Python logging at DEBUG level."""
        _LOGGER.debug("%s - %s", self.address_string(), format % args)

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        cache_control: str = "no-store",
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_control)
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        self._send_bytes(
            status,
            json.dumps(payload).encode("utf-8"),
            "application/json",
            "no-store",
        )

    def _send_dashboard(self) -> None:
        dashboard_path = Path(__file__).with_name("dashboard.html")
        if not dashboard_path.exists():
            self._send_bytes(
                404,
                b"<h1>Ollama Pulse</h1><p>dashboard.html not found alongside ollama_stats_proxy.py.</p>",
                "text/html; charset=utf-8",
            )
            return
        self._send_bytes(200, dashboard_path.read_bytes(), "text/html; charset=utf-8")

    def _send_icon(self, filename: str) -> None:
        icon_path = Path(__file__).with_name(filename)
        if not icon_path.exists():
            self._send_bytes(404, b"", "image/png")
            return
        self._send_bytes(
            200,
            icon_path.read_bytes(),
            "image/png",
            "public, max-age=86400",
        )

    def _send_manifest(self) -> None:
        manifest = {
            "name": "Ollama Pulse",
            "short_name": "Ollama Pulse",
            "description": "Local AI telemetry, GPU/CPU stats, and live prompt inspector",
            "start_url": "/dashboard",
            "scope": "/",
            "display": "standalone",
            "orientation": "any",
            "background_color": "#080d16",
            "theme_color": "#080d16",
            "icons": [
                {
                    "src": "/icon-256.png",
                    "sizes": "256x256",
                    "type": "image/png",
                    "purpose": "any maskable",
                },
                {
                    "src": "/icon-512.png",
                    "sizes": "512x512",
                    "type": "image/png",
                    "purpose": "any maskable",
                },
            ],
        }
        self._send_bytes(
            200,
            json.dumps(manifest).encode("utf-8"),
            "application/manifest+json",
            "public, max-age=3600",
        )

    def _send_sw(self) -> None:
        sw_js = (
            "const CACHE = 'ollama-pulse-v2';\n"
            "const SHELL = ['/dashboard', '/manifest.webmanifest', '/icon-256.png', '/icon-512.png'];\n"
            "self.addEventListener('install', (e) => {\n"
            "  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));\n"
            "});\n"
            "self.addEventListener('activate', (e) => {\n"
            "  e.waitUntil(\n"
            "    caches.keys().then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))\n"
            "      .then(() => self.clients.claim())\n"
            "  );\n"
            "});\n"
            "self.addEventListener('fetch', (e) => {\n"
            "  const url = new URL(e.request.url);\n"
            "  if (e.request.method !== 'GET' || url.pathname.startsWith('/stats') || url.pathname.startsWith('/api/')) {\n"
            "    return;\n"
            "  }\n"
            "  e.respondWith(fetch(e.request).catch(() => caches.match(e.request)));\n"
            "});\n"
        ).encode("utf-8")
        self._send_bytes(200, sw_js, "application/javascript; charset=utf-8", "no-cache")

    def _read_request_body(self) -> bytes:
        transfer_encoding = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in transfer_encoding:
            chunks: list[bytes] = []
            while True:
                size_line = self.rfile.readline()
                if not size_line:
                    break
                size_str = size_line.split(b";", 1)[0].strip()
                if not size_str:
                    continue
                chunk_size = int(size_str, 16)
                if chunk_size == 0:
                    # Consume trailing CRLF / headers
                    while True:
                        trailer = self.rfile.readline()
                        if not trailer or trailer in (b"\r\n", b"\n"):
                            break
                    break
                chunks.append(self.rfile.read(chunk_size))
                self.rfile.read(2)  # Consume CRLF
            return b"".join(chunks)

        content_length = int(self.headers.get("Content-Length") or 0)
        if content_length > 0:
            return self.rfile.read(content_length)
        return b""

    def _proxy_request(self) -> None:
        server: OllamaProxyServer = self.server  # type: ignore[assignment]
        clean_path = self.path.split("?", 1)[0].rstrip("/") or "/"

        accept_hdr = (self.headers.get("Accept") or "").lower()
        if self.command == "GET" and (
            clean_path in ("/dashboard", "/ui")
            or (clean_path == "/" and "text/html" in accept_hdr)
        ):
            self._send_dashboard()
            return

        if self.command == "GET" and clean_path in ("/icon-256.png", "/favicon.png", "/favicon.ico"):
            self._send_icon("icon-256.png")
            return

        if self.command == "GET" and clean_path in ("/icon-512.png", "/apple-touch-icon.png"):
            self._send_icon("icon-512.png")
            return

        if self.command == "GET" and clean_path == "/manifest.webmanifest":
            self._send_manifest()
            return

        if self.command == "GET" and clean_path == "/sw.js":
            self._send_sw()
            return

        if self.command == "GET" and clean_path in ("/stats", "/ollama_stats"):
            payload = server.tracker.snapshot()
            payload["system"] = server.system_monitor.sample()
            self._send_json(200, payload)
            return

        if self.command == "POST" and clean_path in ("/stats/reset", "/ollama_stats/reset"):
            server.tracker.reset()
            payload = {"status": "reset", **server.tracker.snapshot()}
            payload["system"] = server.system_monitor.sample()
            self._send_json(200, payload)
            return

        body = self._read_request_body()
        req_model: str | None = None
        req_prompt: str | None = None
        if body and "json" in (self.headers.get("Content-Type") or "json").lower():
            try:
                req_json = json.loads(body)
                if isinstance(req_json, dict):
                    if isinstance(req_json.get("model"), str):
                        req_model = req_json["model"]
                    if server.log_content:
                        req_prompt = _extract_request_prompt(
                            req_json, max_chars=server.max_log_chars
                        )
            except ValueError:
                pass

        counted = server.tracker.begin_request(self.command, self.path, model=req_model)
        start_ts = time.monotonic()
        first_chunk_ts: float | None = None
        status_code = 502
        error_msg: str | None = None
        metrics_acc: dict[str, Any] = {
            "model": req_model,
            "eval_count": 0,
            "eval_duration_ns": 0,
            "prompt_eval_count": 0,
            "prompt_eval_duration_ns": 0,
        }

        forward_headers = {
            k: v
            for k, v in self.headers.items()
            if k.lower() not in HOP_BY_HOP_HEADERS
            and k.lower() not in ("content-length", "accept-encoding", "host")
        }
        forward_headers["Accept-Encoding"] = "identity"
        if body:
            forward_headers["Content-Length"] = str(len(body))

        conn: http.client.HTTPConnection | None = None
        try:
            if server.upstream_scheme == "https":
                conn = http.client.HTTPSConnection(
                    server.upstream_host,
                    server.upstream_port,
                    timeout=server.upstream_timeout,
                )
            else:
                conn = http.client.HTTPConnection(
                    server.upstream_host,
                    server.upstream_port,
                    timeout=server.upstream_timeout,
                )

            conn.request(self.command, self.path, body=body or None, headers=forward_headers)
            resp = conn.getresponse()
            status_code = resp.status

            resp_content_len = resp.getheader("Content-Length")
            use_chunked = resp_content_len is None and self.command != "HEAD"

            self.send_response(resp.status, resp.reason)
            for hdr_name, hdr_val in resp.getheaders():
                lower_name = hdr_name.lower()
                if lower_name in HOP_BY_HOP_HEADERS or lower_name in ("date", "server"):
                    continue
                self.send_header(hdr_name, hdr_val)
            if use_chunked:
                self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            line_buf = b""
            while True:
                chunk = resp.read1(8192)
                if not chunk:
                    break
                if first_chunk_ts is None:
                    first_chunk_ts = time.monotonic()

                # Parse completed lines incrementally for NDJSON/SSE metrics
                line_buf += chunk
                while b"\n" in line_buf:
                    line, line_buf = line_buf.split(b"\n", 1)
                    _extract_metrics_from_json_line(
                        line,
                        metrics_acc,
                        max_chars=server.max_log_chars,
                        capture_content=server.log_content,
                    )

                if use_chunked:
                    self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                    self.wfile.write(chunk)
                    self.wfile.write(b"\r\n")
                else:
                    self.wfile.write(chunk)
                self.wfile.flush()

            if line_buf.strip():
                _extract_metrics_from_json_line(
                    line_buf,
                    metrics_acc,
                    max_chars=server.max_log_chars,
                    capture_content=server.log_content,
                )

            if use_chunked:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

        except (BrokenPipeError, ConnectionResetError) as err:
            self.close_connection = True
            error_msg = f"Client disconnected: {err}"
            _LOGGER.debug(error_msg)
        except Exception as err:
            self.close_connection = True
            error_msg = f"Upstream error: {err}"
            _LOGGER.warning(error_msg)
            try:
                self._send_json(502, {"error": str(err)})
            except OSError:
                pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            latency_ms = (time.monotonic() - start_ts) * 1000.0
            ttft_ms = (
                (first_chunk_ts - start_ts) * 1000.0
                if first_chunk_ts is not None
                else None
            )
            final_error = error_msg or metrics_acc.get("error")
            resp_parts = metrics_acc.get("response_parts") or []
            think_parts = metrics_acc.get("thinking_parts") or []
            resp_text = "".join(resp_parts) if resp_parts else None
            think_text = "".join(think_parts) if think_parts else None
            server.tracker.finish_request(
                counted=counted,
                path=self.path,
                status=status_code,
                latency_ms=latency_ms,
                ttft_ms=ttft_ms,
                model=metrics_acc.get("model"),
                eval_count=metrics_acc.get("eval_count", 0),
                eval_duration_ns=metrics_acc.get("eval_duration_ns", 0),
                prompt_eval_count=metrics_acc.get("prompt_eval_count", 0),
                prompt_eval_duration_ns=metrics_acc.get("prompt_eval_duration_ns", 0),
                error=final_error,
                prompt=req_prompt,
                response=resp_text,
                thinking=think_text,
            )

    def do_GET(self) -> None:
        self._proxy_request()

    def do_POST(self) -> None:
        self._proxy_request()

    def do_PUT(self) -> None:
        self._proxy_request()

    def do_DELETE(self) -> None:
        self._proxy_request()

    def do_HEAD(self) -> None:
        self._proxy_request()

    def do_OPTIONS(self) -> None:
        self._proxy_request()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments with environment variable fallbacks."""
    parser = argparse.ArgumentParser(
        description="Ollama Pulse lightweight reverse proxy & telemetry exporter"
    )
    parser.add_argument(
        "--listen-host",
        default=os.environ.get("OLLAMA_PROXY_HOST", "0.0.0.0"),
        help="Address to bind proxy server (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--listen-port",
        type=int,
        default=int(os.environ.get("OLLAMA_PROXY_PORT", "11435")),
        help="Port to bind proxy server (default: 11435)",
    )
    parser.add_argument(
        "--upstream",
        default=os.environ.get("OLLAMA_UPSTREAM_URL", "http://127.0.0.1:11434"),
        help="Upstream Ollama URL (default: http://127.0.0.1:11434)",
    )
    parser.add_argument(
        "--state-file",
        default=os.environ.get(
            "OLLAMA_STATS_STATE_FILE", "/var/lib/ollama-stats-proxy/stats.json"
        ),
        help="JSON file path for persistent counters",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=int(os.environ.get("OLLAMA_STATS_WINDOW", "50")),
        help="Rolling window size for averages and p95 latency (default: 50)",
    )
    parser.add_argument(
        "--count-polls",
        action="store_true",
        help="Also count GET /api/ps, /api/tags, /api/version polls in total_requests",
    )
    parser.add_argument(
        "--no-log-content",
        action="store_true",
        default=os.environ.get("OLLAMA_LOG_CONTENT", "true").lower() in ("0", "false", "no"),
        help="Disable storing prompt and response previews in recent_requests",
    )
    parser.add_argument(
        "--max-log-chars",
        type=int,
        default=int(os.environ.get("OLLAMA_LOG_MAX_CHARS", "4000")),
        help="Max characters per prompt/response preview stored (default: 4000)",
    )
    parser.add_argument(
        "--log-level",
        default=os.environ.get("OLLAMA_PROXY_LOG_LEVEL", "INFO"),
        help="Logging level (default: INFO)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the Ollama stats proxy server."""
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    tracker = StatsTracker(
        rolling_window=args.window,
        state_file=args.state_file,
        count_polls=args.count_polls,
    )
    server = OllamaProxyServer(
        (args.listen_host, args.listen_port),
        upstream_url=args.upstream,
        tracker=tracker,
        log_content=not args.no_log_content,
        max_log_chars=args.max_log_chars,
    )

    def _shutdown_handler(signum: int, _frame: Any) -> None:
        _LOGGER.info("Received signal %s, saving stats and shutting down...", signum)
        tracker.save_state(force=True)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown_handler)
    signal.signal(signal.SIGINT, _shutdown_handler)

    _LOGGER.info(
        "Ollama Stats Proxy v%s listening on http://%s:%d -> upstream %s (stats at /stats)",
        PROXY_VERSION,
        args.listen_host,
        args.listen_port,
        args.upstream,
    )

    try:
        server.serve_forever()
    finally:
        tracker.save_state(force=True)
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
