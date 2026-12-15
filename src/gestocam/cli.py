"""Interfaz de línea de órdenes."""

from __future__ import annotations

import logging
import signal
from pathlib import Path
from types import FrameType
from typing import Annotated

import typer

from gestocam.capture import CameraSource, FrameSource, VideoFileSource
from gestocam.config import load_config
from gestocam.output import FrameSink, NullSink, V4L2LoopbackSink
from gestocam.pipeline import PassthroughProcessor, Pipeline, Processor
from gestocam.stats import Stats

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="GestoCam: cámara virtual con efectos de desaparición activados por gestos.",
)
log = logging.getLogger("gestocam")


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


@app.callback()
def main() -> None:
    """GestoCam."""


@app.command()
def run(
    config: Annotated[Path | None, typer.Option(help="Fichero YAML de configuración.")] = None,
    input: Annotated[
        Path | None, typer.Option("--input", help="Procesar un vídeo en lugar de la webcam.")
    ] = None,
    loop: Annotated[bool, typer.Option(help="Repetir el vídeo de --input en bucle.")] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="No publicar en la cámara virtual.")
    ] = False,
    preview: Annotated[bool, typer.Option(help="Mostrar ventana de vista previa.")] = False,
    stats: Annotated[bool, typer.Option(help="Registrar FPS, latencia por etapa y CPU.")] = False,
    overlay: Annotated[
        bool, typer.Option(help="Dibujar landmarks y gesto en curso (depuración).")
    ] = False,
    vision: Annotated[
        bool, typer.Option(help="Detectar gestos (--no-vision: paso directo sin modelos).")
    ] = True,
    camera: Annotated[str | None, typer.Option(help="Webcam (índice o ruta).")] = None,
    device: Annotated[str | None, typer.Option(help="Dispositivo v4l2loopback de salida.")] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Abre la webcam (o --input) y publica el resultado en la cámara virtual."""
    _setup_logging(verbose)
    cfg = load_config(config)
    if camera is not None:
        cfg.camera.device = int(camera) if camera.isdigit() else camera
    if device is not None:
        cfg.output.device = device

    processor: Processor
    if vision:
        from gestocam.engine import VisionProcessor
        from gestocam.vision.inference import VisionInference

        processor = VisionProcessor(cfg, VisionInference(cfg.vision), overlay=overlay)
    else:
        processor = PassthroughProcessor(cfg.output)

    source: FrameSource = (
        VideoFileSource(input, loop=loop) if input is not None else CameraSource(cfg.camera)
    )
    try:
        sink: FrameSink = (
            NullSink(cfg.output.pixel_format)
            if dry_run
            else V4L2LoopbackSink(
                cfg.output.device, cfg.output.width, cfg.output.height, cfg.output.pixel_format
            )
        )
    except Exception:
        source.release()
        raise

    pipeline = Pipeline(
        source,
        processor,
        sink,
        fps=cfg.output.fps,
        stats=Stats(cfg.stats.interval_s, enabled=stats),
        preview=preview,
    )

    def _on_signal(signum: int, _frame: FrameType | None) -> None:
        log.info("Señal %s recibida: cerrando", signal.Signals(signum).name)
        pipeline.stop()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    pipeline.run()
    log.info("Cerrado limpio: %d fotogramas publicados", pipeline.output.sent)


@app.command()
def record(
    out: Annotated[Path, typer.Argument(help="Fichero de salida (.mp4 o .avi).")],
    seconds: Annotated[float, typer.Option(help="Duración de la grabación.")] = 20.0,
    countdown: Annotated[int, typer.Option(help="Cuenta atrás antes de grabar (s).")] = 3,
    config: Annotated[Path | None, typer.Option(help="Fichero YAML de configuración.")] = None,
    camera: Annotated[str | None, typer.Option(help="Webcam (índice o ruta).")] = None,
    preview: Annotated[bool, typer.Option(help="Mostrar la cámara mientras graba.")] = True,
) -> None:
    """Graba la webcam a un fichero para probar después con `run --input` o `analyze`.

    Es la única orden que guarda imágenes de la cámara en disco, y solo donde se le indica."""
    import time

    import cv2

    _setup_logging(False)
    cfg = load_config(config)
    if camera is not None:
        cfg.camera.device = int(camera) if camera.isdigit() else camera
    source = CameraSource(cfg.camera)
    first = source.read()
    if first is None:
        source.release()
        raise typer.Exit(1)
    h, w = first.shape[:2]
    fourcc = "mp4v" if out.suffix.lower() == ".mp4" else "MJPG"
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter.fourcc(*fourcc), source.fps, (w, h))
    try:
        start = time.perf_counter() + countdown
        frames = 0
        while (now := time.perf_counter()) < start + seconds:
            img = source.read()
            if img is None:
                break
            recording = now >= start
            if recording:
                writer.write(img)
                frames += 1
            if preview:
                view = img.copy()
                text = (
                    f"GRABANDO {start + seconds - now:4.1f}s"
                    if recording
                    else f"Empieza en {start - now:3.1f}s"
                )
                cv2.putText(
                    view,
                    text,
                    (16, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 255) if recording else (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("GestoCam - grabación", view)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        writer.release()
        source.release()
        if preview:
            cv2.destroyAllWindows()
    log.info("Grabados %d fotogramas en %s", frames, out)


@app.command()
def analyze(
    video: Annotated[Path, typer.Argument(help="Vídeo a analizar.")],
    config: Annotated[Path | None, typer.Option(help="Fichero YAML de configuración.")] = None,
    dump: Annotated[
        Path | None, typer.Option(help="Guardar las observaciones por fotograma en JSON Lines.")
    ] = None,
) -> None:
    """Analiza un vídeo fotograma a fotograma (sin tiempo real) y muestra los tramos en que
    se reconoce cada gesto y los eventos que se habrían disparado."""
    import json

    import cv2

    from gestocam.engine import GestureEngine
    from gestocam.vision.inference import VisionInference

    _setup_logging(False)
    cfg = load_config(config)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise typer.BadParameter(f"No se pudo abrir {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    inference = VisionInference(cfg.vision)
    engine = GestureEngine(cfg.gestures)
    dump_f = dump.open("w") if dump else None
    segments: list[tuple[str, float, float]] = []
    current: tuple[str, float] | None = None
    events = []
    i = 0
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            t = i / fps
            obs = inference.run(img, t)
            cls, ev = engine.update(obs)
            if dump_f:
                row = obs.to_json() | {"t": round(t, 3), "matches": cls.matches}
                dump_f.write(json.dumps(row) + "\n")
            label: str = cls.gesture or ("(mano)" if obs.hands else "")
            if current is None or current[0] != label:
                if current is not None and current[0]:
                    segments.append((current[0], current[1], t))
                current = (label, t)
            if ev:
                events.append(ev)
            i += 1
        if current is not None and current[0]:
            segments.append((current[0], current[1], i / fps))
    finally:
        cap.release()
        inference.close()
        if dump_f:
            dump_f.close()

    typer.echo(f"{video}: {i} fotogramas, {i / fps:.1f} s a {fps:.0f} FPS")
    typer.echo("Tramos reconocidos (inicio-fin, duración):")
    for label, a, b in segments:
        if b - a >= 0.1 or label != "(mano)":
            typer.echo(f"  {a:6.2f}-{b:6.2f}s  {b - a:4.2f}s  {label}")
    typer.echo(f"Eventos disparados: {len(events)}")
    for ev in events:
        typer.echo(f"  {ev.t:6.2f}s  {ev.gesture}")


if __name__ == "__main__":  # pragma: no cover
    app()
