#!/usr/bin/env bash
# Levanta la consola web de GestoCam en segundo plano y la abre en el navegador.
# Uso: ./start.sh [--no-browser]     Puerto: GESTOCAM_CONSOLE_PORT (por defecto 8765)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

PORT="${GESTOCAM_CONSOLE_PORT:-8765}"
URL="http://127.0.0.1:${PORT}/"
RUN_DIR=".run"
PID_FILE="${RUN_DIR}/console.pid"
LOG_FILE="${RUN_DIR}/console.log"
OPEN_BROWSER=1
[[ "${1:-}" == "--no-browser" ]] && OPEN_BROWSER=0

mkdir -p "$RUN_DIR"

abrir() {
  if [[ $OPEN_BROWSER == 1 ]] && command -v xdg-open >/dev/null; then
    xdg-open "$URL" >/dev/null 2>&1 || true
  fi
}

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "La consola ya está en marcha (PID $(cat "$PID_FILE")): $URL"
  abrir
  exit 0
fi

sano() {
  python3 -c "import urllib.request,sys; urllib.request.urlopen(sys.argv[1], timeout=0.5)" \
    "${URL}api/health" 2>/dev/null
}

if sano; then
  echo "Ya hay algo escuchando en $URL que no arrancó este script." >&2
  echo "Si es una consola antigua, párala (p. ej. pkill -f 'gestocam console') o usa otro" >&2
  echo "puerto con GESTOCAM_CONSOLE_PORT." >&2
  exit 1
fi

if [[ ! -x .venv/bin/gestocam ]]; then
  echo "Preparando el entorno (uv sync)…"
  if ! command -v uv >/dev/null; then
    echo "Falta uv: https://docs.astral.sh/uv/ (o crea .venv con pip install -e .)" >&2
    exit 1
  fi
  uv sync --quiet
fi

# setsid: la consola (y la emisión que lance) sobrevive al cierre de este terminal y forma su
# propio grupo de procesos, que stop.sh puede terminar entero.
setsid .venv/bin/gestocam console --port "$PORT" >"$LOG_FILE" 2>&1 < /dev/null &
echo $! >"$PID_FILE"

for _ in $(seq 1 50); do
  if sano && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "Consola de GestoCam en marcha (PID $(cat "$PID_FILE")): $URL"
    echo "Registro: $LOG_FILE · Para pararla: ./stop.sh"
    abrir
    exit 0
  fi
  if ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    break
  fi
  sleep 0.2
done

echo "La consola no ha arrancado. Últimas líneas de $LOG_FILE:" >&2
tail -n 20 "$LOG_FILE" >&2 || true
rm -f "$PID_FILE"
exit 1
