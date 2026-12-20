#!/usr/bin/env bash
# Deploy Jarvis Apex Edge Wake Client to Omarchy Laptop (`viper`, 100.121.175.59)
# Usage: bash scripts/install_laptop_edge.sh [user@viper]
set -euo pipefail

TARGET="${1:-md@100.121.175.59}"
REMOTE_DIR="/home/md/Projects/jarvis-apex"

echo "[1/3] Syncing jarvis-apex edge files & hey_jarvis ONNX models to ${TARGET}..."
ssh "${TARGET}" "mkdir -p ${REMOTE_DIR}/jarvis_audio ~/.local/share/jarvis/models/wakeword ~/.config/systemd/user"
scp /home/md/Projects/jarvis-apex/jarvis_audio/wake_arbiter.py "${TARGET}:${REMOTE_DIR}/jarvis_audio/"
scp /home/md/.local/share/jarvis/models/wakeword/*.onnx "${TARGET}:~/.local/share/jarvis/models/wakeword/"

echo "[2/3] Installing jarvis-edge.service on ${TARGET}..."
ssh "${TARGET}" "cat > ~/.config/systemd/user/jarvis-edge.service <<'UNIT'
[Unit]
Description=Jarvis Apex Edge Wake Client (viper -> serpent:8650)
After=pipewire.service tailscaled.service

[Service]
Type=simple
WorkingDirectory=${REMOTE_DIR}
ExecStart=${REMOTE_DIR}/.venv/bin/python -m jarvis_audio.wake_arbiter --edge --device-id viper --arbiter-url http://100.114.72.57:8650
Restart=on-failure
RestartSec=2

[Install]
WantedBy=default.target
UNIT
systemctl --user daemon-reload
systemctl --user enable --now jarvis-edge.service
systemctl --user is-active jarvis-edge.service"

echo "[3/3] Done! viper edge wake daemon is live and racing serpent:8650."
