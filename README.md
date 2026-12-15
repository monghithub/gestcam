# GestoCam

Cámara virtual para Linux (Ubuntu 22.04/24.04, X11 y Wayland) que lee la webcam, detecta gestos
de mano en tiempo real y aplica efectos de desaparición inspirados en el anime. El resultado se
publica como una cámara llamada **GestoCam**, que se puede elegir en Microsoft Teams (cliente web
en Chrome/Edge), Zoom y Google Meet. Todo se procesa en local y solo con CPU.

> Estado: hito (c). Gestos, fondo limpio y desaparición básica (fundido). Los efectos
> anime llegan en el hito (d) (ver `PROMPT.md`).

## Instalación

```bash
# 1. Cámara virtual (v4l2loopback en /dev/video10, etiqueta "GestoCam")
sudo scripts/install_ubuntu.sh

# 2. Aplicación (Python 3.11+)
uv sync            # o: python -m venv .venv && .venv/bin/pip install -e .

# 3. Modelos de MediaPipe (única descarga; se verifica su SHA-256)
uv run scripts/fetch_models.py
```

Si Secure Boot está activado, el script explica cómo registrar la clave del módulo.

## Uso

```bash
uv run gestocam run                     # webcam -> /dev/video10
uv run gestocam run --preview --stats   # con vista previa y métricas
uv run gestocam run --dry-run --stats   # sin cámara virtual
uv run gestocam run --input demo.mp4 --dry-run --preview   # sin webcam
uv run gestocam run --camera /dev/video2                   # elegir otra webcam
uv run gestocam run --preview --overlay --dry-run          # ver landmarks y gesto en curso
uv run gestocam run --no-vision                            # paso directo, sin modelos
```

### Gestos

| Gesto | Cómo hacerlo | Mantener |
|---|---|---|
| `two_fingers_forehead` | Índice y corazón estirados y juntos, yemas en la frente | 0,8 s |
| `v_sign` | Índice y corazón separados, resto cerrados, lejos de la cara | 0,8 s |
| `palms_together` | Palmas pegadas delante del pecho, dedos arriba | 0,5 s |
| `thumbs_up` | Puño con el pulgar hacia arriba | 0,6 s |
| `open_palm` | Mano abierta, palma a la cámara, vertical | 1,0 s |
| `heart_hands` | Índices unidos arriba y pulgares abajo | 0,6 s |

La mano debe estar quieta: al gesticular hablando no se dispara nada. Tras un gesto hay 2 s de
enfriamiento. Umbrales y tiempos se ajustan en la sección `gestures` de la configuración.

### Fondo limpio

Para desaparecer hace falta saber qué hay detrás de ti:

```bash
uv run gestocam capture-bg          # cuenta atrás de 5 s: sal de plano; se guarda en
                                    # ~/.config/gestocam/background.png
uv run gestocam run --capture-bg    # o capturarlo al arrancar, solo en memoria
uv run gestocam run --background foto.jpg   # o usar una imagen propia
```

En la vista previa, la tecla `b` repite la captura. Sin fondo capturado, la persona se
sustituye por un fondo reconstruido y desenfocado. La iluminación del fondo se ajusta sola
a la luz actual (ganancia y desplazamiento por canal).

### Probar con grabaciones propias

```bash
uv run gestocam record recordings/gestos.mp4 --seconds 40   # graba la webcam (con cuenta atrás)
uv run gestocam analyze recordings/gestos.mp4               # tramos reconocidos y eventos
uv run gestocam run --input recordings/gestos.mp4 --dry-run --preview --overlay
```

`record` es la única orden que guarda imágenes de la cámara, y solo en el fichero indicado.
`recordings/` está excluida de git.

`Ctrl+C` cierra limpiamente: libera la webcam y el dispositivo virtual.

En Linux, Teams se usa desde el navegador: en *Configuración → Dispositivos → Cámara*, elige
**GestoCam**. En Meet y Zoom, igual desde sus ajustes de vídeo. Si el navegador ya estaba abierto
antes de arrancar GestoCam, recarga la página.

## Configuración

Copia `config.example.yaml` a `~/.config/gestocam/config.yaml`. Todos los campos son opcionales
y se validan al arrancar. El ejemplo se genera con `scripts/gen_config_example.py` e incluye la
explicación de cada umbral.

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
- MediaPipe arrastra `opencv-contrib-python`; el proyecto depende de ese paquete (Apache-2.0)
  en lugar de `opencv-python` para no tener dos copias de `cv2` en conflicto.
- Formatos publicados: `yu12` (I420, por defecto) o `yuyv`, ambos BT.601 en rango de vídeo.
