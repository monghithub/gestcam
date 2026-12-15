# ROL
Actúas como ingeniero de software sénior especializado en visión por computador en tiempo real y en Linux. Debes implementar de principio a fin el proyecto descrito, con código ejecutable, pruebas y documentación.

# OBJETIVO
Construir "GestoCam": una aplicación de escritorio para Linux (Ubuntu 22.04/24.04, X11 y Wayland) que lee la webcam, detecta gestos de mano en tiempo real, aplica efectos visuales de desaparición e inspirados en anime/manga (traslación instantánea tipo Goku, jutsu de sustitución con humo, etc.) y emite el resultado por una cámara virtual V4L2. Esa cámara virtual debe poder seleccionarse en Microsoft Teams (cliente web en Chrome/Edge), Zoom y Google Meet.

Referencia conceptual (no copiar código): el proyecto "Hocus" (github.com/harshitrastogi992/hocus) hace esto en Windows y macOS. El objetivo es una versión nativa para Linux con efectos propios.

# RESTRICCIONES
- Lenguaje: Python 3.11 o superior (3.12 preferido). Nada de Rust ni Node en el núcleo.
- Todo el procesamiento es local. Cero llamadas de red en ejecución. Los modelos de MediaPipe se descargan una sola vez con un script explícito (`scripts/fetch_models.py`) y se almacenan en `models/` con comprobación de hash SHA-256.
- Funcionamiento solo con CPU por defecto. La aceleración por GPU es opcional y no debe ser requisito.
- Presupuesto de rendimiento: 720p a 30 FPS en un portátil con CPU de gama media. Latencia de extremo a extremo inferior a 100 ms. Si no se alcanza, degradar de forma controlada (reducir la resolución de inferencia, no la de salida).
- Licencias: usar solo dependencias con licencia permisiva (Apache-2.0, MIT, BSD).
- No almacenar ni transmitir imágenes de la cámara en disco, salvo la captura explícita del fondo vacío, que se guarda en memoria y, solo si el usuario lo pide, en `~/.config/gestocam/`.

# STACK TECNOLÓGICO
- Captura: OpenCV (`cv2.VideoCapture` con backend V4L2, MJPG si está disponible).
- Detección: MediaPipe Tasks (`HandLandmarker`, `FaceLandmarker` o `FaceDetector` para ubicar la frente, y `ImageSegmenter` para la máscara de persona).
- Efectos: NumPy y OpenCV. Sistema de partículas propio y vectorizado. Sin archivos de imagen ni de sonido externos: los efectos se generan por código.
- Salida: `pyvirtualcam` con backend `v4l2loopback`.
- Configuración: YAML (`~/.config/gestocam/config.yaml`) validado con Pydantic.
- Interfaz: CLI con `typer`. Ventana de vista previa opcional con OpenCV (`--preview`). No se requiere GUI completa.
- Pruebas: `pytest`. Calidad: `ruff` y `mypy`.
- Gestión de dependencias: `pyproject.toml` con `uv` o `pip`.

# ARQUITECTURA
Pipeline con hilos y colas acotadas (descartar fotogramas antiguos, nunca acumular):
1. Hilo de captura: lee fotogramas y los deja en una cola de tamaño 1.
2. Hilo de inferencia: ejecuta detección de manos, cara y segmentación sobre una copia reducida (por ejemplo, 480p), con las coordenadas normalizadas.
3. Motor de gestos: máquina de estados que convierte landmarks en eventos con antirrebote (tiempo de mantenimiento configurable) y periodo de enfriamiento.
4. Motor de efectos: cada efecto implementa una interfaz común `Effect` con `start(ctx)`, `update(dt, frame, masks, landmarks) -> frame` y `is_finished()`. Un `EffectManager` gestiona el estado global `PRESENTE` o `AUSENTE` y las transiciones.
5. Hilo de salida: envía el fotograma final a la cámara virtual a FPS constante.

Modelo de estados de presencia: `PRESENTE -> DESAPARECIENDO -> AUSENTE -> APARECIENDO -> PRESENTE`. El gesto de salida y el de regreso son configurables. Debe existir un temporizador opcional de regreso automático.

# FONDO PARA LA DESAPARICIÓN
La desaparición requiere un "plano de fondo limpio" (background plate):
- Comando `gestocam capture-bg`: cuenta atrás de 5 s, captura N fotogramas con la persona fuera de plano y calcula la mediana por píxel.
- Alternativas: imagen de fondo suministrada por el usuario o desenfoque del fondo.
- Al desaparecer, la región de la persona (máscara de segmentación dilatada) se sustituye por el plano de fondo con mezcla suave. Compensar cambios de iluminación con un ajuste de exposición por canal (gain/bias) calculado en las regiones sin persona.

# EFECTOS A IMPLEMENTAR (MVP)
1. **Traslación instantánea ("Instant Transmission")**
   - Gesto: dedos índice y corazón extendidos y juntos, con las yemas a menos de un umbral de la frente (usar el landmark facial de la frente), mantenidos 0,8 s.
   - Animación (~0,6 s): destello breve, la silueta se comprime en horizontal y se estira en una línea vertical de luz con líneas de velocidad radiales, y luego se desvanece dejando el fondo limpio. El regreso invierte la animación: línea de luz que se expande hasta recomponer la silueta.
2. **Sustitución (Kawarimi no jutsu)**
   - Gesto: palmas juntas frente al pecho (ambas manos detectadas, muñecas y yemas próximas), mantenidas 0,5 s.
   - Animación: nube de humo procedural (ruido de Perlin o partículas con alfa decreciente) que cubre la silueta. Al disiparse, queda un objeto sustituto dibujado por código (tronco de madera estilizado) en la posición de la persona, o el fondo limpio si así se configura.
3. **Desvanecimiento en chispas (Stardust)**
   - Gesto: signo de V (índice y corazón separados, otros dedos plegados) mantenido 0,8 s, lejos de la frente (para no confundirlo con el efecto 1).
   - Animación: la silueta se disgrega en partículas ámbar que ascienden y se apagan.
4. **Capa de invisibilidad (Cloak)** como efecto opcional: palma abierta 1 s, con transición suave y ligero reflejo tipo cristal.
5. **Reacciones opcionales**: pulgar arriba (confeti), manos en corazón (corazones), siempre que quede tiempo.

Cada efecto debe poder activarse, desactivarse y reasignarse a otro gesto desde la configuración. Añadir un efecto nuevo debe requerir un solo módulo en `effects/` y una línea de registro.

# CLASIFICACIÓN DE GESTOS
- Implementar clasificadores geométricos propios sobre los 21 landmarks de mano (extensión de dedos por ángulos y distancias normalizadas por el tamaño de la mano). No depender del modelo "GestureRecognizer" preentrenado, pues no cubre estos gestos.
- Un gesto solo se confirma tras mantenerse N fotogramas consecutivos (histéresis). Documentar los umbrales en la configuración.
- Resolver conflictos entre gestos con un orden de prioridad explícito.

# ESTRUCTURA DEL REPOSITORIO
```
gestocam/
  pyproject.toml
  README.md
  config.example.yaml
  scripts/
    fetch_models.py
    install_ubuntu.sh        # apt: v4l2loopback-dkms, v4l-utils; modprobe persistente
  src/gestocam/
    cli.py
    config.py
    capture.py
    vision/ (hands.py, face.py, segmentation.py)
    gestures/ (geometry.py, classifier.py, state_machine.py)
    effects/ (base.py, instant_transmission.py, kawarimi.py, stardust.py, cloak.py, reactions.py)
    background.py
    output.py
    pipeline.py
  tests/
  docs/ (arquitectura.md, anadir-efecto.md, solucion-problemas.md)
```

# INSTALACIÓN Y CÁMARA VIRTUAL (Ubuntu)
El script `install_ubuntu.sh` debe:
- Instalar `v4l2loopback-dkms` y `v4l-utils` con `apt`.
- Cargar el módulo con `devices=1 video_nr=10 card_label="GestoCam" exclusive_caps=1`.
- Hacerlo persistente en `/etc/modules-load.d/` y `/etc/modprobe.d/`.
- Verificar el dispositivo con `v4l2-ctl --list-devices`.
- Informar de la limitación con Secure Boot (firma de módulos) y cómo resolverla.
Indicar en el README que en Linux Teams se usa desde el navegador y que la cámara se elige como "GestoCam".

# MODO DE PRUEBA SIN CÁMARA
- `--input video.mp4` para procesar un vídeo en lugar de la webcam.
- `--dry-run` para ejecutar sin cámara virtual.
- `--record-test out.mp4` para generar un vídeo de demostración de cada efecto (necesario para validar sin hardware).
- Generador de gestos sintético para pruebas unitarias del clasificador (landmarks de ejemplo en JSON).

# CRITERIOS DE ACEPTACIÓN
1. `gestocam run` abre la webcam, publica en `/dev/video10` y la cámara aparece en el navegador.
2. Los tres efectos principales se disparan con su gesto en menos de 1,2 s de mantenimiento y no se disparan en conversación normal (probar con un vídeo de 2 minutos de habla gesticulando: máximo 1 falso positivo).
3. Rendimiento medido y registrado (`--stats`): FPS, latencia por etapa y uso de CPU. Objetivo: 30 FPS a 720p.
4. Cobertura de pruebas superior al 80 % en `gestures/` y `effects/` (lógica, no render).
5. `ruff` y `mypy` sin errores. Documentación suficiente para que un tercero añada un efecto en menos de 30 minutos.
6. Cierre limpio (SIGINT) que libera la cámara y el dispositivo virtual.

# PROCESO DE TRABAJO
1. Antes de programar, presenta un plan por fases con los riesgos principales (rendimiento, iluminación del fondo, conflicto entre gestos) y espera confirmación solo si encuentras una ambigüedad bloqueante; en otro caso, continúa.
2. Entrega por hitos: (a) captura y cámara virtual con paso directo, (b) detección y clasificación de gestos con pruebas, (c) fondo limpio y desaparición básica, (d) los tres efectos, (e) rendimiento, documentación y pulido.
3. Tras cada hito, ejecuta las pruebas y resume el resultado en una línea.
4. No añadas funcionalidades fuera de este alcance. Si surge una mejora, regístrala en `docs/ideas.md`.
5. Al final, entrega un informe con lo implementado, lo no verificado en hardware real y los parámetros que el usuario debe afinar (umbrales, iluminación).
