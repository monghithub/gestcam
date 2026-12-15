# Solución de problemas

## La webcam da menos de 30 FPS

Con poca luz, muchas webcams alargan la exposición y bajan solas a 15 FPS o menos (`--stats`
muestra `capture` cerca de 66 ms). Más luz lo resuelve. También se puede fijar la exposición:

```bash
v4l2-ctl -d /dev/video0 -l                                 # ver controles
v4l2-ctl -d /dev/video0 -c exposure_dynamic_framerate=0    # si existe
v4l2-ctl -d /dev/video0 -c auto_exposure=1 -c exposure_time_absolute=150
```

## `/dev/video10 no existe`

El módulo v4l2loopback no está cargado: ejecuta `sudo scripts/install_ubuntu.sh`.
