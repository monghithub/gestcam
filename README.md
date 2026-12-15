# GestoCam

Cámara virtual para Linux (Ubuntu 22.04/24.04, X11 y Wayland) que lee la webcam, detecta gestos
de mano en tiempo real y aplica efectos de desaparición inspirados en el anime. El resultado se
publica como una cámara llamada **GestoCam**, que se puede elegir en Microsoft Teams (cliente web
en Chrome/Edge), Zoom y Google Meet. Todo se procesa en local y solo con CPU.

> Estado: hito (a), paso directo de la webcam a la cámara virtual. Los gestos y efectos llegan
> en los siguientes hitos (ver `PROMPT.md`).

## Instalación

```bash
# 1. Cámara virtual (v4l2loopback en /dev/video10, etiqueta "GestoCam")
sudo scripts/install_ubuntu.sh

# 2. Aplicación (Python 3.11+)
uv sync            # o: python -m venv .venv && .venv/bin/pip install -e .
```

Si Secure Boot está activado, el script explica cómo registrar la clave del módulo.

## Uso

```bash
uv run gestocam run                     # webcam -> /dev/video10
uv run gestocam run --preview --stats   # con vista previa y métricas
uv run gestocam run --dry-run --stats   # sin cámara virtual
uv run gestocam run --input demo.mp4 --dry-run --preview   # sin webcam
uv run gestocam run --camera /dev/video2                   # elegir otra webcam
```

`Ctrl+C` cierra limpiamente: libera la webcam y el dispositivo virtual.

En Linux, Teams se usa desde el navegador: en *Configuración → Dispositivos → Cámara*, elige
**GestoCam**. En Meet y Zoom, igual desde sus ajustes de vídeo. Si el navegador ya estaba abierto
antes de arrancar GestoCam, recarga la página.

## Configuración

Copia `config.example.yaml` a `~/.config/gestocam/config.yaml`. Todos los campos son opcionales
y se validan al arrancar.

## Desarrollo

```bash
uv run pytest --cov=gestocam
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

## Notas de diseño

- La salida a v4l2loopback se hace con `ioctl` y `write()` directamente (`src/gestocam/output.py`)
  en lugar de `pyvirtualcam`, porque esa librería es GPL-2.0 y el proyecto solo admite
  dependencias con licencia permisiva.
- Formatos publicados: `yu12` (I420, por defecto) o `yuyv`, ambos BT.601 en rango de vídeo.
