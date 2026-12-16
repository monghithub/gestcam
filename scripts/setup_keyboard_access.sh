#!/usr/bin/env bash
# Permite a GestoCam leer los teclados para los atajos globales (también en Wayland).
#
# Instala una regla udev que da acceso a los teclados al usuario con sesión activa en el
# equipo (etiqueta «uaccess», la misma que usan las tarjetas de sonido). No hace falta
# volver a iniciar sesión.
#
# Ojo: cualquier programa que ejecutes con tu usuario podrá leer lo que tecleas. Para
# revertirlo: sudo scripts/setup_keyboard_access.sh --remove
set -euo pipefail

RULE=/etc/udev/rules.d/70-gestocam-keyboards.rules

if [[ $EUID -ne 0 ]]; then
  echo "Ejecútalo con sudo: sudo $0 ${*:-}" >&2
  exit 1
fi

if [[ "${1:-}" == "--remove" ]]; then
  rm -f "$RULE"
  echo "Regla eliminada."
else
  cat >"$RULE" <<'RULES'
# GestoCam: atajos de teclado globales (scripts/setup_keyboard_access.sh)
SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_KEYBOARD}=="1", TAG+="uaccess"
RULES
  echo "Regla instalada en $RULE"
fi

udevadm control --reload-rules
udevadm trigger --subsystem-match=input --action=change
sleep 1
echo "Teclados accesibles ahora para ${SUDO_USER:-tu usuario}:"
for dev in /dev/input/event*; do
  name=$(cat "/sys/class/input/$(basename "$dev")/device/name" 2>/dev/null || true)
  if [[ -n "${SUDO_USER:-}" ]] && sudo -u "$SUDO_USER" test -r "$dev"; then
    echo "  $dev  $name"
  fi
done
