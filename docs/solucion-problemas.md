# Solución de problemas

## La cámara GestoCam no aparece en el navegador

1. `v4l2-ctl --list-devices` debe mostrar `GestoCam (platform:v4l2loopback-000)` con
   `/dev/video10`. Si no, ejecuta `sudo scripts/install_ubuntu.sh`.
2. Arranca `gestocam run` **antes** de abrir la llamada, o recarga la página: con
   `exclusive_caps=1` Chrome solo lista el dispositivo cuando ya hay alguien escribiendo.
3. En Teams (navegador) elige la cámara en *Configuración → Dispositivos*. En Meet y Zoom,
   en los ajustes de vídeo.
4. Si otra aplicación tiene abierto el dispositivo, `modprobe -r v4l2loopback` fallará;
   ciérrala primero.

## «/dev/video10 no acepta emisores» o «ya tiene otro emisor»

- **Otro emisor**: ya hay otro programa publicando en la cámara virtual (¿otro
  `gestocam run` abierto?). Ciérralo.
- **Bloqueado**: v4l2loopback 0.12 (el de Ubuntu) tiene un fallo: si un emisor publica con
  `write()` sin haber hecho `VIDIOC_STREAMON`, al cerrarse el dispositivo deja de anunciar
  salida y captura (`v4l2-ctl -d /dev/video10 --all` no muestra `Video Output`). GestoCam
  hace `STREAMON` para no provocarlo y, si encuentra el dispositivo así y ningún otro
  proceso lo tiene abierto, lo recupera solo (lo indica en el registro). Si otro programa lo
  tiene abierto, ciérralo; como último recurso, recarga el módulo con las videollamadas
  cerradas:

```bash
sudo modprobe -r v4l2loopback && sudo modprobe v4l2loopback
```

## `/dev/video10 no existe`

El módulo no está cargado: `sudo scripts/install_ubuntu.sh`. Con Secure Boot activado, el
script explica cómo registrar la clave MOK de DKMS.

## La webcam da menos de 30 FPS

Con poca luz muchas webcams alargan la exposición y bajan a 15 FPS (`--stats` muestra
`capture` cerca de 66 ms). Más luz lo resuelve. También se puede fijar la exposición:

```bash
v4l2-ctl -d /dev/video0 -l                                 # ver controles
v4l2-ctl -d /dev/video0 -c exposure_dynamic_framerate=0    # si existe
v4l2-ctl -d /dev/video0 -c auto_exposure=1 -c exposure_time_absolute=150
```

## Un gesto no se reconoce

1. Míralo en directo: `uv run gestocam run --preview --overlay --dry-run`. Arriba a la
   izquierda verás qué gesto coincide y la barra de mantenimiento.
2. Si la barra no avanza: **mantén la mano quieta**. Si se mueve, el disparo se aplaza.
3. Graba el gesto y analízalo: `gestocam record g.mp4` y `gestocam analyze g.mp4 --dump
   obs.jsonl`. El JSON tiene los landmarks de cada fotograma.
4. Ajusta los umbrales en `gestures.thresholds` (cada uno está explicado en
   `config.example.yaml`). Los habituales:
   - Signo de V o dos dedos que no cuentan como extendidos: baja `finger_extended_ratio`.
   - Anular o meñique que no cuentan como plegados: sube `finger_folded_ratio`.
   - Dos dedos en la frente que no la «tocan»: sube `forehead_near_max` o ajusta
     `forehead_offset` (dónde se estima la frente; el círculo azul del overlay).
   - Palmas juntas no detectadas: sube `palms_single_width_max`.

## Se dispara solo mientras hablo

- Sube `gestures.hold_s` del gesto culpable o baja `gestures.max_speed`.
- Desactiva el gesto quitándolo de `effects.vanish` (o de `gestures.enabled`).
- `gestocam analyze` sobre una grabación hablando muestra qué gesto aparece y cuándo.

## Queda un rastro de la persona o un halo

- Captura el fondo con buena luz y **fuera de plano**: `gestocam capture-bg` (se avisa si
  había alguien). Repite la captura si mueves la cámara o cambias la habitación.
- Halo en el borde: sube `background.mask_dilate_px`.
- El fondo no coincide en brillo: comprueba `background.exposure_compensation: true`.
- Sin fondo capturado se usa un fondo desenfocado: es el comportamiento esperado.

## Va lento

- Mira `--stats`: `hands`, `segment` y `effects` son las etapas caras.
- La resolución de inferencia baja sola (aparece en el registro); puedes empezar más bajo con
  `vision.inference_height: 384`.
- Cierra otras aplicaciones que usen la CPU (el navegador de la videollamada también cuenta).

## La vista previa no se abre en Wayland

OpenCV usa Qt con XWayland. Si falla: `QT_QPA_PLATFORM=xcb uv run gestocam run --preview`.
La cámara virtual no depende de la vista previa.

## «Falta el modelo» o «el hash no coincide»

`uv run scripts/fetch_models.py` (con `--force` para volver a descargar). Es la única orden
que accede a la red.

## Los atajos globales no funcionan

- La consola dice que no puede leer los teclados: ejecuta una vez
  `sudo scripts/setup_keyboard_access.sh`. Instala una regla udev que da acceso a los teclados
  al usuario con sesión activa; no hace falta reiniciar la sesión.
- Usas input-remapper u otra herramienta que reasigna teclas: elige en la consola el teclado
  virtual que crea (por ejemplo «input-remapper keyboard») o el físico, según dónde quieras
  leer las teclas.
- El teclado numérico escribe cifras además de lanzar efectos: es lo normal sin uso exclusivo
  (las teclas siguen llegando a la aplicación activa). Para evitarlo, usa un teclado dedicado
  con «uso exclusivo», o asigna teclas que no escriban (F13-F24, Pausa…).

## Los sonidos no se oyen en la reunión

- Comprueba que «GestoCam Micro» está activo en la consola y elegido como micrófono en
  Teams/Zoom/Meet (en Chrome: icono del candado → Micrófono).
- Si tu voz no se oye, revisa el «Micrófono real» elegido en la consola.
- Hace falta `pactl`/`pacat` (paquete `pulseaudio-utils`, también con PipeWire).
- Eco o sonidos duplicados: usa auriculares o desmarca «Oírlos por mis altavoces».

## Los guiños no se detectan (o se confunden)

- Mira en «En directo» los medidores de ojos: el ojo guiñado debe pasar de
  `wink_closed_min` (0,5) y el otro quedarse por debajo de `wink_open_max` (0,25). Con gafas
  o poca luz puede hacer falta bajar `wink_closed_min` en «Umbrales de los gestos».
- Falta el modelo: `uv run scripts/fetch_models.py` descarga `face_landmarker.task`.

## Al desaparecer se te sigue viendo como un fantasma

Casi siempre es el fondo guardado: si lo capturaste con otra luz (de día y ahora es de noche),
con la cámara en otra posición o con objetos movidos, el hueco que dejas no encaja con lo que
lo rodea y se ve tu silueta. El fondo se ajusta solo a la luz actual (globalmente y, cerca de
tu silueta, localmente), pero lo que mejor funciona es **volver a capturarlo** con la luz y el
encuadre de ahora («Capturar fondo ahora» en la consola, o la tecla `b`). La tecla `f` de la
vista previa muestra el fondo que se usará.
