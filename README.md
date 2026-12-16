# GestoCam

Cámara virtual para Linux (Ubuntu 22.04/24.04, X11 y Wayland) que lee la webcam, detecta gestos
de mano en tiempo real y aplica efectos de desaparición inspirados en el anime. El resultado se
publica como una cámara llamada **GestoCam**, que se puede elegir en Microsoft Teams (cliente web
en Chrome/Edge), Zoom y Google Meet. Todo se procesa en local y solo con CPU.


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

## Consola web

La forma más cómoda de usar GestoCam es su consola local en el navegador:

```bash
./start.sh            # la levanta en segundo plano y abre http://127.0.0.1:8765
./stop.sh             # la para, y con ella la emisión si está en marcha (cierre limpio)
```

Desde la consola puedes:

- **Asignar un efecto a cada gesto**, activar o desactivar gestos, cambiar su tiempo de
  mantenimiento y su prioridad, y elegir cómo reaparecer (gesto, efecto, regreso automático).
- **Ajustar los parámetros de cada efecto** (duración, partículas, color…), el fondo y los
  umbrales. Al guardar se valida igual que al arrancar y se escribe
  `~/.config/gestocam/config.yaml` (la primera vez se guarda una copia `config.yaml.bak`).
- **Iniciar y detener la emisión**, con o sin ventana de vista previa y con o sin la capa que
  dibuja lo detectado (manos, cara, gesto en curso), con estadísticas, sin cámara virtual o
  con un vídeo en lugar de la webcam. «Guardar y reiniciar» aplica los cambios en caliente.
- **Ver qué está pasando**: presencia, gesto en curso con su barra de mantenimiento, manos y
  cara detectadas, FPS, últimos gestos confirmados con lo que han provocado y el registro.
- **Capturar el fondo** (durante la emisión equivale a la tecla `b`).
- **Lanzar sin gesto** cualquier efecto o sonido, reaparecer, y hacer **capturas de pantalla**
  (📸): se guardan a la vez lo que se emite y la imagen original de la webcam, en
  `~/Imágenes/GestoCam/` (configurable en «Avanzado»).
- **Atajos de teclado** y **sonidos con micro virtual** (ver abajo).

### Sonidos y micro virtual «GestoCam Micro»

Cada efecto tiene un sonido (generado por código, sin ficheros) y hay una botonera con 19
sonidos más: aplausos, ba-dum-tss, bocina, redoble, risas… Para que se oigan **en la reunión**,
pulsa «Activar GestoCam Micro» en la consola y elige **GestoCam Micro** como micrófono en
Teams, Zoom o Meet: lleva tu voz (el micrófono real que elijas) mezclada con los sonidos. Se
crea con `pactl` (PipeWire o PulseAudio) y se quita al desactivarlo o al parar la consola.
«Oírlos por mis altavoces» hace que también los oigas tú; con altavoces en vez de
auriculares, tu micro los recogerá además por el aire.

### Atajos de teclado

Por defecto, el **teclado numérico** lanza acciones: `1`-`4` desaparición (traslación,
Kawarimi, polvo de estrellas, capa), `5` glitch, `6`-`9` reacciones (confeti, corazones, rayo,
fuegos), `0` reaparecer, `.` captura de pantalla, `+ - * / Intro` sonidos. Todo se reasigna en
la consola («Añadir tecla» y pulsarla). Dónde funcionan:

- **Con la consola o la vista previa enfocadas** (por defecto, sin permisos especiales).
- **En todo el sistema**, también con Teams en primer plano y en Wayland. Lee los teclados de
  `/dev/input`, así que necesita permiso una sola vez:
  `sudo scripts/setup_keyboard_access.sh` (regla udev solo para teclados; se quita con
  `--remove`). Puedes limitarlo a un teclado concreto y, si es uno **dedicado** a GestoCam,
  marcar «uso exclusivo» para que sus teclas no lleguen a ninguna otra aplicación. Admite
  `F13`-`F24`, habituales en los teclados de macros.

Solo escucha en `127.0.0.1` (puerto `GESTOCAM_CONSOLE_PORT`, por defecto 8765) y no usa
recursos de red. `./start.sh --no-browser` no abre el navegador; `gestocam console` la
arranca en primer plano. El registro de la consola queda en `.run/console.log`.

## Uso desde la línea de órdenes

```bash
uv run gestocam run                     # webcam -> /dev/video10
uv run gestocam run --preview --stats   # con vista previa y métricas
uv run gestocam run --dry-run --stats   # sin cámara virtual
uv run gestocam run --input demo.mp4 --dry-run --preview   # sin webcam
uv run gestocam run --camera /dev/video2                   # elegir otra webcam
uv run gestocam run --preview --overlay   # landmarks y gesto en curso, solo en la vista previa
uv run gestocam run --no-vision                            # paso directo, sin modelos
echo stardust | uv run gestocam run --control-stdin        # acciones por la entrada estándar
```

### Gestos y efectos

| Gesto | Cómo hacerlo | Mantener | Efecto |
|---|---|---|---|
| `two_fingers_forehead` | Índice y corazón estirados y juntos, yemas en la frente | 0,8 s | Traslación instantánea: línea de luz y líneas de velocidad |
| `palms_together` | Palmas pegadas delante del pecho, dedos arriba | 0,5 s | Kawarimi: nube de humo y queda un tronco |
| `v_sign` | Índice y corazón separados, resto cerrados, lejos de la cara | 0,8 s | Polvo de estrellas: te disgregas en partículas ámbar |
| `open_palm` | Mano abierta, palma a la cámara, vertical | 1,0 s | Capa de invisibilidad con reflejo de cristal |
| `thumbs_up` | Puño con el pulgar hacia arriba | 0,6 s | Confeti (no te hace desaparecer) |
| `heart_hands` | Índices unidos arriba y pulgares abajo | 0,6 s | Corazones (no te hace desaparecer) |
| `ok_sign` | Pulgar e índice en círculo, los otros tres estirados | 0,7 s | Escáner: te congelas y una línea de luz te borra de arriba abajo |
| `index_touch` | Las dos manos señalando, yemas de los índices juntas | 0,5 s | Rayo (reacción) |
| `horns` | Índice y meñique estirados, corazón y anular plegados | 0,7 s | Fuegos artificiales (reacción) |
| `wink_left` / `wink_right` | Guiño con un ojo, el otro abierto | 0,5 s | Estrella de guiño junto al ojo (reacción) |
| `both_palms`, `shaka`, `three_fingers`, `mouth_open`, `eyebrows_raised` | Dos palmas abiertas, «hang loose», tres dedos, boca muy abierta, cejas arriba | 0,7-0,8 s | Sin asignar: elige efecto en la consola |
| `point_up`, `fist` | Índice arriba, puño | 1,2 s | Sin asignar: son posturas frecuentes al hablar |

La traslación instantánea tiene una segunda versión, **con parpadeo**
(`instant_transmission_flicker`): antes de irte apareces y desapareces a saltos durante medio
segundo, con ecos azulados, como en el anime; se elige en la consola para cualquier gesto.

Hay además un efecto de desaparición **Glitch** (la señal se corta a bloques) sin gesto
asignado, y todos los efectos se pueden lanzar con una tecla o desde la consola. Los gestos de
cara usan el modelo FaceLandmarker, que solo se carga si alguno tiene efecto asignado (cuesta
unos 8 ms por fotograma).

Para volver, repite el mismo gesto (configurable con `effects.return_gesture`); el efecto se
reproduce al revés. `effects.auto_return_s` te hace volver solo pasado un tiempo.

La mano debe estar quieta: al gesticular hablando no se dispara nada. Tras un gesto hay 2 s de
enfriamiento. Umbrales y tiempos se ajustan en la sección `gestures` de la configuración; la
asignación gesto → efecto y la duración de cada efecto, en `effects`.

### Fondo limpio

Para desaparecer hace falta saber qué hay detrás de ti:

```bash
uv run gestocam capture-bg          # cuenta atrás de 5 s: sal de plano; se guarda en
                                    # ~/.config/gestocam/background.png
uv run gestocam run --capture-bg    # o capturarlo al arrancar, solo en memoria
uv run gestocam run --background foto.jpg   # o usar una imagen propia
```

En la vista previa, la tecla `b` repite la captura y la `f` muestra durante 4 s el fondo que se
usará al desaparecer (solo en la vista previa, nunca en la cámara virtual). Sin fondo capturado, la persona se
sustituye por un fondo reconstruido y desenfocado. La iluminación del fondo se ajusta sola
a la luz actual (ganancia y desplazamiento por canal).

### Vídeo de demostración sin cámara

```bash
uv run gestocam run --record-test demo.mp4                       # escena sintética
uv run gestocam run --record-test demo.mp4 --input mi_video.mp4  # sobre un vídeo real
```

Genera un vídeo con cada efecto (salir, ausente, volver) y las reacciones, e imprime el coste
de render de cada uno.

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

## Documentación

- [Arquitectura](docs/arquitectura.md): hilos, estados, decisiones y rendimiento medido.
- [Añadir un efecto](docs/anadir-efecto.md): un módulo y una línea de registro.
- [Solución de problemas](docs/solucion-problemas.md): cámara, gestos, fondo, rendimiento.
- [Ideas](docs/ideas.md): mejoras fuera del alcance actual.

## Rendimiento

Con `--stats` se registran cada 5 s los FPS, la latencia media y p95 de cada etapa y el uso de
CPU. En el portátil de desarrollo (solo CPU, 720p): 30 FPS publicados, ~35 ms de latencia
captura→salida sin efectos y 41-67 ms (p95 ≤ 100 ms) durante los efectos. Si el procesado
supera el presupuesto, la resolución de inferencia baja (480p → 256p) y, como último recurso,
las manos se detectan uno de cada dos fotogramas; la resolución de salida no cambia.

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
