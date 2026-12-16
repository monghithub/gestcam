#!/usr/bin/env bash
# Para la consola web de GestoCam y, con ella, la emisión que tenga en marcha (cierre limpio:
# libera la webcam y la cámara virtual).
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

PID_FILE=".run/console.pid"

if [[ ! -f "$PID_FILE" ]]; then
  echo "La consola no está en marcha."
  exit 0
fi
PID="$(cat "$PID_FILE")"
if ! kill -0 "$PID" 2>/dev/null; then
  echo "La consola no está en marcha (PID $PID ya no existe)."
  rm -f "$PID_FILE"
  exit 0
fi

kill -TERM "$PID"
for _ in $(seq 1 60); do      # hasta 15 s: la emisión tiene 8 s para cerrar limpio
  kill -0 "$PID" 2>/dev/null || break
  sleep 0.25
done
if kill -0 "$PID" 2>/dev/null; then
  echo "No responde: forzando el cierre del grupo de procesos $PID." >&2
  kill -KILL -- "-$PID" 2>/dev/null || kill -KILL "$PID" 2>/dev/null || true
fi
rm -f "$PID_FILE"
echo "Consola detenida."
