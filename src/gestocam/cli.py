"""Interfaz de línea de órdenes."""

from __future__ import annotations

import logging
import signal
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, Annotated

import typer

from gestocam.capture import CameraSource, FrameSource, VideoFileSource
from gestocam.config import load_config
from gestocam.output import FrameSink, NullSink, V4L2LoopbackSink
from gestocam.pipeline import PassthroughProcessor, Pipeline, Processor
from gestocam.stats import Stats

if TYPE_CHECKING:
    from gestocam.actions import Action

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
        bool,
        typer.Option(
            help="Dibujar landmarks y gesto en curso en la vista previa (no en la cámara virtual)."
        ),
    ] = False,
    vision: Annotated[
        bool, typer.Option(help="Detectar gestos (--no-vision: paso directo sin modelos).")
    ] = True,
    capture_bg: Annotated[
        bool, typer.Option("--capture-bg", help="Capturar el fondo al arrancar (solo en memoria).")
    ] = False,
    background: Annotated[
        Path | None, typer.Option(help="Imagen de fondo propia (background.mode: image).")
    ] = None,
    record_test: Annotated[
        Path | None,
        typer.Option(
            help="Generar un vídeo de demostración de cada efecto y salir (sin "
            "cámara: escena sintética, o el vídeo de --input)."
        ),
    ] = None,
    camera: Annotated[str | None, typer.Option(help="Webcam (índice o ruta).")] = None,
    device: Annotated[str | None, typer.Option(help="Dispositivo v4l2loopback de salida.")] = None,
    control_stdin: Annotated[
        bool,
        typer.Option(
            "--control-stdin",
            help="Leer acciones por la entrada estándar, una por línea (la usa la consola).",
        ),
    ] = False,
    status_file: Annotated[
        Path | None,
        typer.Option(help="Publicar el estado en vivo (gesto, presencia, FPS) en este JSON."),
    ] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Abre la webcam (o --input) y publica el resultado en la cámara virtual.

    SIGUSR1 pide capturar el fondo (como la tecla 'b' de la vista previa). En la vista previa,
    's' guarda una captura y las cifras y signos lanzan las acciones de keys.bindings."""
    _setup_logging(verbose)
    cfg = load_config(config)
    if camera is not None:
        cfg.camera.device = int(camera) if camera.isdigit() else camera
    if device is not None:
        cfg.output.device = device
    if background is not None:
        cfg.background.mode, cfg.background.image = "image", background
    if record_test is not None:
        from gestocam.demo import record_test as do_record_test

        report = do_record_test(cfg, record_test, input)
        typer.echo(f"Vídeo de demostración: {record_test}")
        typer.echo(report.summary())
        return

    from gestocam.actions import PREVIEW_KEYS, parse_action, validate_bindings
    from gestocam.audio.player import SoundPlayer
    from gestocam.screenshot import ScreenshotSaver

    try:
        validate_bindings(cfg.keys.bindings)
    except ValueError as exc:
        log.error("%s", exc)
        raise typer.Exit(1) from exc
    sounds = SoundPlayer(cfg.audio)
    preview_keys = cfg.keys.mode in ("focus", "both")

    processor: Processor
    vision_proc = None
    if vision:
        from gestocam.engine import VisionProcessor, needs_expressions
        from gestocam.live_status import StatusWriter
        from gestocam.vision.inference import VisionInference

        vision_proc = VisionProcessor(
            cfg,
            VisionInference(cfg.vision, cfg.performance, expressions=needs_expressions(cfg)),
            overlay=overlay,
            status=StatusWriter(status_file) if status_file is not None else None,
            sounds=sounds,
        )
        if capture_bg:
            vision_proc.request_background_capture()
        elif cfg.background.mode == "plate" and not vision_proc.background.has_plate:
            log.warning(
                "No hay fondo capturado: se usará un fondo desenfocado. Captúralo con "
                "`gestocam capture-bg`, con --capture-bg o pulsando 'b' en la vista previa."
            )
        processor = vision_proc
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
    except (OSError, RuntimeError) as exc:
        source.release()
        close = getattr(processor, "close", None)
        if close is not None:
            close()
        log.error("No se puede abrir la cámara virtual: %s", exc)
        raise typer.Exit(1) from exc

    def dispatch(action: Action) -> None:
        if action.kind == "screenshot":
            pipeline.request_screenshot()
        elif vision_proc is not None:
            vision_proc.request_action(action)
        elif action.kind == "sound":
            sounds.play(action.arg)
        else:
            log.warning("Acción %s: no disponible sin detección (--no-vision)", action.text)

    def on_key(key: int) -> None:
        if key == ord("s"):
            pipeline.request_screenshot()
        elif key == ord("b") and vision_proc is not None:
            vision_proc.request_background_capture()
        elif key == ord("f") and vision_proc is not None:
            vision_proc.toggle_background_view()
        elif preview_keys and (name := PREVIEW_KEYS.get(key)) in cfg.keys.bindings:
            dispatch(parse_action(cfg.keys.bindings[name]))

    pipeline = Pipeline(
        source,
        processor,
        sink,
        fps=cfg.output.fps,
        stats=Stats(cfg.stats.interval_s, enabled=stats),
        preview=preview,
        on_key=on_key,
        on_screenshot=ScreenshotSaver(cfg.screenshots),
    )

    def _on_signal(signum: int, _frame: FrameType | None) -> None:
        log.info("Señal %s recibida: cerrando", signal.Signals(signum).name)
        pipeline.stop()

    def _on_usr1(_signum: int, _frame: FrameType | None) -> None:
        log.info("Captura de fondo pedida desde fuera (SIGUSR1)")
        if vision_proc is not None:
            vision_proc.request_background_capture()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGUSR1, _on_usr1)
    if control_stdin:
        _start_control_reader(dispatch)
    pipeline.run()
    log.info("Cerrado limpio: %d fotogramas publicados", pipeline.output.sent)


def _start_control_reader(dispatch: Callable[[Action], None]) -> None:
    """Hilo que lee acciones de stdin («stardust», «sound:ding», «screenshot»...)."""
    import sys
    import threading

    from gestocam.actions import parse_action

    def reader() -> None:
        for line in sys.stdin:
            text = line.strip()
            if not text:
                continue
            try:
                dispatch(parse_action(text))
            except ValueError as exc:
                log.warning("Acción rechazada: %s", exc)

    threading.Thread(target=reader, name="control", daemon=True).start()


@app.command("capture-bg")
def capture_bg_cmd(
    output: Annotated[
        Path | None, typer.Option(help="Dónde guardar el fondo (por defecto, el de la config).")
    ] = None,
    frames: Annotated[int | None, typer.Option(help="Fotogramas para la mediana.")] = None,
    countdown: Annotated[float | None, typer.Option(help="Cuenta atrás (s).")] = None,
    config: Annotated[Path | None, typer.Option(help="Fichero YAML de configuración.")] = None,
    camera: Annotated[str | None, typer.Option(help="Webcam (índice o ruta).")] = None,
    preview: Annotated[bool, typer.Option(help="Mostrar la cámara durante la captura.")] = True,
) -> None:
    """Captura el fondo vacío (mediana de N fotogramas tras una cuenta atrás) y lo guarda
    para que `run` lo use. Ejecutar esta orden es pedir explícitamente guardarlo en disco."""
    import time

    import cv2

    from gestocam.background import PlateCapture, save_image

    _setup_logging(False)
    cfg = load_config(config)
    if camera is not None:
        cfg.camera.device = int(camera) if camera.isdigit() else camera
    target = output or cfg.background.saved_plate
    source = CameraSource(cfg.camera)
    cap = PlateCapture(
        frames or cfg.background.capture_frames,
        cfg.background.capture_countdown_s if countdown is None else countdown,
        time.perf_counter(),
    )
    try:
        while not cap.done:
            img = source.read()
            if img is None:
                raise typer.Exit(1)
            now = time.perf_counter()
            if cap.collecting:
                cap.feed(img, now)
            else:
                cap.wait()
            if preview:
                view = img.copy()
                rem = cap.remaining(now)
                text = f"Sal de plano: {rem:.0f}" if rem > 0 else "Capturando..."
                cv2.putText(
                    view,
                    text,
                    (16, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("GestoCam - fondo", view)
                cv2.waitKey(1)
    finally:
        source.release()
        if preview:
            cv2.destroyAllWindows()
    assert cap.result is not None
    save_image(target, cap.result)
    log.info("Fondo guardado en %s", target)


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
    inference = VisionInference(cfg.vision, expressions=True)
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


@app.command()
def console(
    port: Annotated[int, typer.Option(help="Puerto local (solo escucha en 127.0.0.1).")] = 8765,
    config: Annotated[
        Path | None, typer.Option(help="Fichero YAML que la consola lee y guarda.")
    ] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Consola web para configurar gestos y efectos y arrancar o parar la emisión."""
    from gestocam.config import DEFAULT_CONFIG_PATH
    from gestocam.console.server import serve

    _setup_logging(verbose)
    serve(port, (config or DEFAULT_CONFIG_PATH).expanduser())


if __name__ == "__main__":  # pragma: no cover
    app()
