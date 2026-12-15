#!/usr/bin/env bash
# Instala y configura la cámara virtual de GestoCam (v4l2loopback) en Ubuntu 22.04/24.04.
# Uso: sudo scripts/install_ubuntu.sh
set -euo pipefail

VIDEO_NR="${GESTOCAM_VIDEO_NR:-10}"
LABEL="GestoCam"
OPTIONS="devices=1 video_nr=${VIDEO_NR} card_label=\"${LABEL}\" exclusive_caps=1"

if [[ $EUID -ne 0 ]]; then
    echo "Ejecuta este script con sudo: sudo $0" >&2
    exit 1
fi

echo "==> Instalando v4l2loopback-dkms, v4l-utils y cabeceras del kernel"
apt-get update -qq
apt-get install -y v4l2loopback-dkms v4l-utils "linux-headers-$(uname -r)"

echo "==> Configuración persistente"
echo "v4l2loopback" > /etc/modules-load.d/gestocam-v4l2loopback.conf
echo "options v4l2loopback ${OPTIONS}" > /etc/modprobe.d/gestocam-v4l2loopback.conf

echo "==> Cargando el módulo"
if lsmod | grep -q '^v4l2loopback'; then
    # Recargar para aplicar las opciones (falla si alguna aplicación usa el dispositivo).
    modprobe -r v4l2loopback || {
        echo "No se pudo descargar v4l2loopback: cierra las aplicaciones que usen la cámara." >&2
        exit 1
    }
fi
if ! modprobe v4l2loopback; then
    if command -v mokutil >/dev/null && mokutil --sb-state 2>/dev/null | grep -q enabled; then
        cat >&2 <<'MSG'

Secure Boot está activado y el kernel rechaza módulos sin firmar.
Soluciones:
  1. Durante la instalación de DKMS, Ubuntu suele pedir una contraseña para registrar su
     clave MOK. Si no lo hizo: sudo update-secureboot-policy --enroll-key
     Reinicia, elige "Enroll MOK" en la pantalla azul e introduce esa contraseña.
  2. Como alternativa, desactiva Secure Boot en la BIOS/UEFI.
Después vuelve a ejecutar este script.
MSG
    fi
    exit 1
fi

echo "==> Dispositivos de vídeo"
v4l2-ctl --list-devices
if [[ -e "/dev/video${VIDEO_NR}" ]]; then
    echo "Listo: /dev/video${VIDEO_NR} (${LABEL}). En Teams (navegador), Meet o Zoom elige la cámara \"${LABEL}\"."
else
    echo "No aparece /dev/video${VIDEO_NR}" >&2
    exit 1
fi
