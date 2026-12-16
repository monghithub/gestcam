# Arquitectura de GestoCam

## Visión general

```
 webcam / vídeo                                              /dev/video10 (v4l2loopback)
      │                                                               ▲
      ▼                                                               │
 ┌──────────┐ buzón 1 ┌─────────────────────────────────────┐ buzón 1 ┌──────────┐
 │ captura  │───────▶ │ procesado                           │───────▶ │ salida   │
 │ (hilo)   │         │  inferencia ▸ gestos ▸ efectos      │         │ 30 FPS   │
 └──────────┘         └─────────────────────────────────────┘         └──────────┘
```

Tres hilos unidos por **buzones de un solo elemento** (`queues.LatestSlot`): el productor
sobrescribe y el consumidor siempre recibe el fotograma más reciente. Si una etapa se
retrasa se descartan fotogramas en vez de acumular latencia. El hilo de salida publica a FPS
constante y repite el último fotograma si no hay uno nuevo, así la cámara virtual nunca se
queda sin imagen.

| Módulo | Responsabilidad |
|---|---|
| `capture.py` | `CameraSource` (V4L2 + MJPG), `VideoFileSource` (a ritmo real), hilo de captura |
| `vision/` | MediaPipe: manos (`hands.py`), cara (`face.py`), persona (`segmentation.py`), orquestación y resolución adaptativa (`inference.py`), registro y verificación de modelos (`models.py`) |
| `gestures/` | Geometría de la mano, clasificador por reglas y máquina de estados de confirmación |
| `background.py` | Máscara a resolución de salida, plano de fondo, compensación de exposición, captura por mediana |
| `effects/` | Interfaz `Effect`, registro, `EffectManager` y cada efecto en su módulo |
| `engine.py` | `VisionProcessor`: une todo lo anterior para cada fotograma |
| `output.py` | Escritura directa en v4l2loopback (ioctl + write), formatos YU12/YUYV |
| `pipeline.py` | Hilos, buzones, vista previa y cierre limpio |
| `demo.py` | `--record-test`: escena sintética y guion de efectos |
| `cli.py` | `run`, `capture-bg`, `record`, `analyze`, `console` |
| `console/` | Consola web local (`./start.sh`): servidor HTTP de la biblioteca estándar y una página HTML autocontenida |
| `actions.py` | Acciones sin gesto (efecto, `sound:…`, `screenshot`, `background`, `return`) y tabla de teclas |
| `audio/` | Sonidos generados por código (`sounds.py`), reproducción con `pacat` (`player.py`) y micro virtual con `pactl` (`mixer.py`) |
| `keyboard.py` | Atajos globales leyendo `/dev/input` (evdev) sin dependencias, con uso exclusivo opcional |
| `screenshot.py` | Capturas de pantalla (lo emitido y la webcam) |
| `live_status.py` | Estado en vivo para la consola (`run --status-file`): gesto, presencia, FPS y eventos, sin imágenes |

### Consola web

`gestocam console` sirve `console/index.html` y una pequeña API JSON en `127.0.0.1`. La
emisión es un **proceso hijo** (`gestocam run --status-file …`), de modo que un fallo de la
cámara o de MediaPipe no tumba la consola y parar es exactamente lo mismo que pulsar Ctrl+C
(SIGINT, cierre limpio; si no responde, SIGTERM y SIGKILL). La consola lee:

- la salida del proceso (registro, línea a línea);
- un JSON que `VisionProcessor` reescribe unas 5 veces por segundo de forma atómica
  (`live_status.StatusWriter`) con la presencia, el gesto en curso y su progreso, las manos y
  la cara detectadas, los FPS y los últimos gestos confirmados.

La consola manda acciones a la emisión por su entrada estándar (`run --control-stdin`, una
por línea); `VisionProcessor` las encola y las aplica al principio del siguiente fotograma, en
el hilo de procesado, así que no hace falta sincronizar nada más. Las capturas las guarda el
hilo de procesado, que es el único que tiene a la vez la imagen original y la procesada. Los
sonidos de teclas y botonera los reproduce la propia consola (funcionan sin emisión); los de
los efectos, la emisión al empezar cada efecto. El micro virtual es un sumidero nulo
(`gestocam_mix`) al que llegan un *loopback* del micrófono real y los sonidos; su monitor se
publica como la fuente «GestoCam Micro».

SIGUSR1 pide a `run` capturar el fondo (lo mismo que la tecla `b`). La lista de gestos y de
efectos, y los formularios de parámetros, salen del registro de efectos y de los esquemas de
Pydantic: un efecto nuevo aparece en la consola sin tocarla. Por seguridad, la API rechaza
cualquier `Host` que no sea local y las peticiones que cambian algo exigen la cabecera
`X-GestoCam`.

## Un fotograma, paso a paso (`VisionProcessor.process`)

1. **Inferencia** sobre una copia reducida (480p por defecto): manos en cada fotograma, cara
   cada 2 y segmentación de persona solo si hace falta (efecto en curso, gesto a medio
   mantener o captura de fondo).
2. **Clasificación**: los landmarks pasan a unidades isótropas y se evalúan las reglas de cada
   gesto. Cada gesto devuelve un `Match` con un punto de anclaje y la escala de la mano.
3. **Confirmación** (`GestureStateMachine`): mantenimiento mínimo (`hold_s`), fotogramas
   consecutivos (`min_frames`), tolerancia a pérdidas (`grace_frames`), mano quieta
   (`max_speed`), enfriamiento (`cooldown_s`) y obligación de soltar antes de repetir.
4. **Efectos** (`EffectManager`): estado de presencia y transiciones.
5. **Composición**: máscara (`MaskBuilder`) y fondo (`BackgroundModel`) a resolución de
   salida; el efecto dibuja; se aplica el espejo y, si se pide, la capa de depuración.

## Estados de presencia

```
PRESENTE ──gesto de salida──▶ DESAPARECIENDO ──fin──▶ AUSENTE
    ▲                                                   │
    └──fin── APARECIENDO ◀──gesto de regreso / temporizador──┘
```

Las reacciones (confeti, corazones) solo se lanzan en PRESENTE y no cambian el estado.
Mientras se está AUSENTE la cámara sigue viendo las manos, así que el gesto de regreso
funciona aunque en la imagen publicada no aparezcas.

## Gestos: por qué así

- **Rectitud de los dedos** (distancia nudillo-yema / longitud del dedo) en lugar de ángulos
  por falange: los ángulos de segmentos cortos son muy sensibles al temblor de MediaPipe.
- **Tres estados por dedo** (extendido, plegado, indeterminado): una mano relajada no cuenta
  ni como abierta ni como cerrada, lo que evita muchos falsos positivos.
- **Palmas juntas vistas como una mano**: MediaPipe suele detectar las dos palmas pegadas de
  canto como una sola mano abierta y muy estrecha; el clasificador lo reconoce.
- **Mano quieta**: medido con grabaciones reales, un gesto sostenido va a menos de 1 tamaño
  de mano por segundo y la gesticulación al hablar a 4-7. El límite (2,5) elimina los
  disparos accidentales sin retrasar los intencionados.
- **Prioridades** explícitas (`gestures.priority`) resuelven los conflictos; los gestos sin
  efecto asignado ni se evalúan.

## Fondo limpio

- **Captura**: mediana por píxel de N fotogramas tras una cuenta atrás. La mediana se calcula
  en otro hilo para no congelar la cámara virtual. Se avisa si había alguien en plano.
- **Exposición**: en cada fotograma se ajusta `frame ≈ gain · plano + bias` por canal con los
  píxeles sin persona (muestreados cada 8), con suavizado temporal; se aplica con una LUT.
- **Sin plano**: relleno por convolución normalizada (media ponderada del entorno) a baja
  resolución y desenfoque.
- **Máscara**: confianza del segmentador → suavizado temporal → rampa en el umbral →
  dilatación → difuminado, todo a 1/4 de resolución y ampliado al final (de 23 ms a ~1 ms).

## Rendimiento y degradación

`AdaptiveResolution` mide el tiempo de procesado. Si la media supera `performance.budget_ms`
durante 1 s, baja un escalón: 480p → 384p → 320p → 256p → manos cada 2 fotogramas. Si
sobra margen (< 60 % del presupuesto durante 3 s), sube. **La resolución de salida nunca
cambia.**

Medido con `--stats` en el portátil de desarrollo (CPU, 720p, vídeo real):

| Situación | Procesado | Latencia captura→salida (media / p95) | CPU |
|---|---|---|---|
| Sin efectos | ~20 ms, 30 FPS | ~35 / 36 ms | ~120 % |
| Durante y tras efectos (degradado) | ~30 ms, 26-30 FPS | 41-67 / 67-100 ms | ~200 % |

Coste de render por efecto a 720p (escena sintética, `--record-test`): traslación ~11 ms,
Kawarimi ~8, polvo de estrellas ~15, capa ~14 (ausente ~8), reacciones ~4.

La latencia medida va de la lectura del fotograma a su escritura en `/dev/video10`; no
incluye la exposición de la cámara ni el búfer del navegador.

## Decisiones de dependencias

- **Sin `pyvirtualcam`** (GPL-2.0): la salida usa `ioctl(VIDIOC_S_FMT)` y `write()`.
- **`opencv-contrib-python`** en lugar de `opencv-python`: MediaPipe lo arrastra y dos copias
  de `cv2` entran en conflicto.
- Todas las dependencias de ejecución son permisivas (Apache-2.0, MIT, BSD, ISC, PSF) salvo
  `certifi` (MPL-2.0), que MediaPipe arrastra y GestoCam no usa. En desarrollo, `pathspec`
  (MPL-2.0) llega con `mypy`.
- **Red**: solo `scripts/fetch_models.py` descarga (con SHA-256). En ejecución se leen y
  verifican los ficheros locales.
