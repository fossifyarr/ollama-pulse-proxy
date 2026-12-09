# Ollama Pulse Proxy & PWA Dashboard

A lightweight, **zero-dependency Python 3** reverse proxy, telemetry collector, and mobile-friendly **PWA Web Dashboard** for your local Ollama server.

Part of the **Ollama Pulse** suite:
1. **Backend Telemetry Proxy (this repo):** [`fossifyarr/ollama-pulse-proxy`](https://github.com/fossifyarr/ollama-pulse-proxy)
2. **Home Assistant Integration:** [`fossifyarr/ollama-pulse-ha`](https://github.com/fossifyarr/ollama-pulse-ha)
3. **Home Assistant Lovelace Card:** [`fossifyarr/ollama-pulse-card`](https://github.com/fossifyarr/ollama-pulse-card)

---

## Why do you need this proxy?

Standard Ollama (`/api/ps`, `/api/tags`, `/api/version`) only tells you which model is currently loaded — it does **not** track total request counts, in-flight concurrency, tokens/second averages, time to first token (TTFT), prompt/response history, or host CPU/RAM/GPU stats.

`ollama_stats_proxy.py` sits cleanly in front of Ollama, streams every request/response with zero buffering delay, and exposes:
- **`GET /stats`** — JSON telemetry for Home Assistant (`ollama-pulse-ha`)
- **`POST /stats/reset`** — Reset counters
- **`GET /dashboard`** (and browser `GET /`) — Live mobile-friendly **PWA Dashboard** with charts and a **Prompt & Response Inspector**

![Ollama Pulse Web Dashboard](assets/dashboard-desktop.jpg)

![Prompt & Response Inspector](assets/prompt-inspector.jpg)

---

## Features

- **Zero external dependencies:** Pure Python 3 standard library (no `pip install` or virtual environments needed).
- **Live Request & Speed Metrics:** Total requests (chat, generate, embed, other), live `in_flight_requests`, rolling & overall latency, P95 latency, Time to First Token (TTFT), tokens/sec, prompt eval speed, requests/min, and error tracking.
- **Host & GPU Telemetry:** Live CPU %, load average, RAM used/available/total, plus automatic GPU detection (`nvidia-smi` for NVIDIA and Linux DRM sysfs for AMD).
- **Prompt & Response Inspector:** View the last 25 prompts, responses, and model reasoning (`thinking`) in a click-to-inspect modal (image attachments are summarized without storing base64 blobs; disable anytime with `--no-log-content`).
- **Installable PWA:** Works great on desktop and mobile phones with an offline shell and home-screen install support.
- **Persistent Counters:** Saves cumulative totals to disk so counters survive reboots.

---

## Beginner Setup Guide (Linux / Systemd)

> **What this does:** Moves Ollama's internal port to `11435` and runs `ollama-pulse-proxy` on port `11434`. That way, **all of your existing apps and Home Assistant keep connecting to port `11434` with zero URL changes!**

### Step 1: Download the repo on your Ollama machine
```bash
git clone https://github.com/fossifyarr/ollama-pulse-proxy.git
cd ollama-pulse-proxy
```

### Step 2: Run the installer (as root / sudo)
```bash
sudo bash install.sh
```
That's it! `install.sh` will:
1. Copy `ollama_stats_proxy.py`, `dashboard.html`, and the icons to `/opt/ollama-stats-proxy/`.
2. Configure Ollama (`OLLAMA_HOST=0.0.0.0:11435`) via a systemd drop-in.
3. Install and start the `ollama-stats-proxy` systemd service on `0.0.0.0:11434`.

### Step 3: Verify it works
Run these on your Ollama machine (replace `YOUR_OLLAMA_IP` with your server's LAN IP when testing from another computer):
```bash
curl http://localhost:11434/api/version
curl http://localhost:11434/stats
```
Open **`http://YOUR_OLLAMA_IP:11434/dashboard`** in any browser (or tap **Add to Home Screen** on your phone!).

---

## Alternative: Sidecar Mode (Don't change Ollama's port)

If you prefer to leave Ollama on `11434` and run the proxy on `11435`:
```bash
python3 ollama_stats_proxy.py \
  --listen-host 0.0.0.0 \
  --listen-port 11435 \
  --upstream http://127.0.0.1:11434 \
  --state-file ./stats.json
```
Then point your AI clients to `http://YOUR_OLLAMA_IP:11435`, and enter `http://YOUR_OLLAMA_IP:11435` as the **Stats Proxy URL** in the Home Assistant integration.

### CLI Flags
| Flag | Default | Description |
| --- | --- | --- |
| `--listen-host` | `0.0.0.0` | Address to bind the proxy server |
| `--listen-port` | `11435` (`11434` in systemd service) | Port to listen on |
| `--upstream` | `http://127.0.0.1:11434` | Upstream Ollama URL |
| `--state-file` | `/var/lib/ollama-stats-proxy/stats.json` | File for persistent counters |
| `--window` | `50` | Rolling window size for averages & P95 |
| `--count-polls` | `false` | Count monitoring polls (`/api/ps`, `/api/tags`, etc.) in `total_requests` |
| `--no-log-content` | `false` | Disable storing prompt/response previews |
| `--max-log-chars` | `4000` | Max characters stored per prompt/response |

---

## Next Steps
1. Install the Home Assistant integration: **[`fossifyarr/ollama-pulse-ha`](https://github.com/fossifyarr/ollama-pulse-ha)**
2. Add the Lovelace card to your dashboard: **[`fossifyarr/ollama-pulse-card`](https://github.com/fossifyarr/ollama-pulse-card)**

---

## Credits
- Created and maintained by **[@fossifyarr](https://github.com/fossifyarr)**
- Co-built with **Antigravity** (Google DeepMind AI coding assistant)
- Frontend card in the companion repo inspired by [`homeassistant-extras/adguard-card`](https://github.com/homeassistant-extras/adguard-card)
