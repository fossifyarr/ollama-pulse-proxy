#!/usr/bin/env bash
set -euo pipefail

# Installs Ollama Pulse Proxy on your local Ollama host.
# Configures Ollama to listen on 0.0.0.0:11435 and places the stats proxy on
# 0.0.0.0:11434 so existing clients keep using port 11434 while /stats and
# /dashboard are served at http://<HOST_IP>:11434/.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_DIR="/opt/ollama-stats-proxy"
STATE_DIR="/var/lib/ollama-stats-proxy"

echo "=== Installing Ollama Pulse Proxy ==="
mkdir -p "${INSTALL_DIR}" "${STATE_DIR}"
cp "${SCRIPT_DIR}/ollama_stats_proxy.py" "${INSTALL_DIR}/ollama_stats_proxy.py"
cp "${SCRIPT_DIR}/dashboard.html" "${INSTALL_DIR}/dashboard.html"
cp "${SCRIPT_DIR}/icon-256.png" "${INSTALL_DIR}/icon-256.png"
cp "${SCRIPT_DIR}/icon-512.png" "${INSTALL_DIR}/icon-512.png"
chmod +x "${INSTALL_DIR}/ollama_stats_proxy.py"

echo "=== Configuring Ollama to listen on 0.0.0.0:11435 ==="
mkdir -p /etc/systemd/system/ollama.service.d
cat <<'EOF' > /etc/systemd/system/ollama.service.d/override.conf
[Service]
Environment="OLLAMA_HOST=0.0.0.0:11435"
EOF

cp "${SCRIPT_DIR}/ollama-stats-proxy.service" /etc/systemd/system/ollama-stats-proxy.service

systemctl daemon-reload
systemctl restart ollama
systemctl enable --now ollama-stats-proxy

echo "=== Verifying ==="
sleep 1
curl -sSf http://127.0.0.1:11434/api/version
echo ""
curl -sSf http://127.0.0.1:11434/stats
echo ""
echo "=== Installation Complete ==="
