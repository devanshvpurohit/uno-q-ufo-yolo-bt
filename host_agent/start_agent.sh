#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PID_FILE="$APP_DIR/data/car_agent.pid"
LOG_FILE="$APP_DIR/data/car_agent.log"
UNIT_DIR="${HOME}/.config/systemd/user"
UNIT_NAME="unoq-ufo-car-agent.service"

mkdir -p "$APP_DIR/data" "$UNIT_DIR"

cp "$APP_DIR/host_agent/$UNIT_NAME" "$UNIT_DIR/$UNIT_NAME"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=${XDG_RUNTIME_DIR}/bus}"
loginctl enable-linger "${USER:-arduino}" 2>/dev/null || true

if [[ -f "$PID_FILE" ]]; then
  OLD_PID="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ -n "$OLD_PID" ]] && kill -0 "$OLD_PID" 2>/dev/null; then
    kill "$OLD_PID" 2>/dev/null || true
    sleep 0.3
  fi
fi
pkill -f '^/usr/bin/python3 .*/car_host_agent\.py' 2>/dev/null || true
pkill -f '^python3 .*/car_host_agent\.py' 2>/dev/null || true

if systemctl --user daemon-reload 2>/dev/null && systemctl --user enable --now "$UNIT_NAME" 2>/dev/null && systemctl --user restart "$UNIT_NAME" 2>/dev/null; then
  systemctl --user show -p MainPID --value "$UNIT_NAME" > "$PID_FILE" || true
  echo "unoq-ufo-car-agent.service active via systemd --user"
  exit 0
fi

nohup python3 "$APP_DIR/host_agent/car_host_agent.py" >"$LOG_FILE" 2>&1 < /dev/null &
NEW_PID=$!
echo "$NEW_PID" > "$PID_FILE"
echo "car_host_agent started pid=$NEW_PID log=$LOG_FILE"
