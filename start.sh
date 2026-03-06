#!/bin/bash
# start.sh — Inicia el sistema de cronometraje de ciclistas
#
# Uso manual:
#   bash /home/orangepi/project/start.sh
#   bash /home/orangepi/project/start.sh --camera 3 --display
#   bash /home/orangepi/project/start.sh --no-display
#
# Instalación autostart (systemd):
#   sudo bash /home/orangepi/project/start.sh --install

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="python3"
SERVICE_NAME="cronometraje"
SERVICE_FILE="/etc/systemd/system/${SERVICE_NAME}.service"

export LD_LIBRARY_PATH=/usr/share/cix/lib:/opt/cixgpu-pro/lib/aarch64-linux-gnu:${LD_LIBRARY_PATH}

# ─── Instalar servicio systemd ────────────────────────────────────────────────
if [[ "$1" == "--install" ]]; then
  echo "Instalando servicio systemd: ${SERVICE_FILE}"
  cat > "$SERVICE_FILE" <<EOF
[Unit]
Description=Cronometraje Ciclismo NPU Zhouyi
After=network.target graphical.target
Wants=graphical.target

[Service]
Type=simple
User=orangepi
Environment="DISPLAY=:0"
Environment="LD_LIBRARY_PATH=/usr/share/cix/lib:/opt/cixgpu-pro/lib/aarch64-linux-gnu"
WorkingDirectory=${SCRIPT_DIR}
ExecStart=${PYTHON} ${SCRIPT_DIR}/main_timing.py --camera 3 --display
Restart=on-failure
RestartSec=5

[Install]
WantedBy=graphical.target
EOF
  systemctl daemon-reload
  systemctl enable "${SERVICE_NAME}.service"
  systemctl start  "${SERVICE_NAME}.service"
  echo "Servicio instalado y arrancado."
  echo "  Estado:   systemctl status ${SERVICE_NAME}"
  echo "  Logs:     journalctl -u ${SERVICE_NAME} -f"
  echo "  Detener:  systemctl stop ${SERVICE_NAME}"
  exit 0
fi

# ─── Arranque normal ──────────────────────────────────────────────────────────
exec "$PYTHON" "${SCRIPT_DIR}/main_timing.py" --camera 3 "$@"
