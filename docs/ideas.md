# Ideas fuera del alcance actual

Mejoras detectadas durante el desarrollo que no forman parte del MVP de `PROMPT.md`.

- **Frente más precisa** con `FaceLandmarker` (landmark 10/151) en lugar de estimarla con los
  seis puntos de `FaceDetector`; más coste por fotograma.
- **Captura de fondo con la persona en plano**: mediana enmascarada (ignorar los píxeles con
  persona) para no tener que salir de plano si te mueves durante la captura.
- **Delegado GPU** de MediaPipe opcional (`BaseOptions.delegate`) para equipos con GPU.
- **Inferencia asíncrona** (modo `LIVE_STREAM`) para desacoplar la latencia de manos del
  render de efectos.
- **Calibración por usuario**: un asistente que grabe cada gesto y ajuste los umbrales.
- **Fixtures de regresión con landmarks reales** (solo coordenadas, sin imágenes), con el
  consentimiento de quien se grabe.
- **Más sustitutos** para Kawarimi (cojín, peluche) y un efecto de clones de sombra.
- **Atajo de teclado global** para desaparecer sin gesto (útil si la luz es mala).
- **Indicador discreto** en la imagen de que GestoCam está activo o ausente.
