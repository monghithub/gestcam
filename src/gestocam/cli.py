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
from gestocam.pipeline import PassthroughProcessor, Pipeline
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
        PassthroughProcessor(cfg.output),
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


if __name__ == "__main__":  # pragma: no cover
    app()
