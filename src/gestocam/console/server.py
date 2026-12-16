"""Consola web local: configurar gestos y efectos, y arrancar o parar la emisión.

Servidor HTTP de la biblioteca estándar, solo en 127.0.0.1. La emisión se lanza como un
proceso hijo (`gestocam run`), así que un fallo de la cámara nunca tumba la consola.

Protecciones para un servidor local: se rechaza cualquier Host que no sea localhost (contra
DNS rebinding) y las peticiones que cambian algo exigen la cabecera `X-GestoCam`, que una web
ajena no puede añadir sin una comprobación CORS previa que este servidor nunca aprueba.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qs, urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from gestocam.actions import KEY_CODES, SPECIAL, parse_action, validate_bindings, validate_sounds
from gestocam.audio import mixer
from gestocam.audio.player import SoundPlayer
from gestocam.audio.sounds import SOUNDS
from gestocam.config import (
    ALL_GESTURES,
    DEFAULT_CONFIG_PATH,
    FACE_GESTURES,
    AppConfig,
    GestureThresholds,
    load_config,
)
from gestocam.effects import REGISTRY
from gestocam.effects.manager import EffectManager
from gestocam.keyboard import KeyListener, list_keyboards
from gestocam.live_status import read_status
from gestocam.screenshot import target_dir
from gestocam.vision.models import MODELS, default_models_dir

log = logging.getLogger(__name__)

CSRF_HEADER = "X-GestoCam"

GESTURE_INFO: dict[str, tuple[str, str]] = {
    "two_fingers_forehead": (
        "Dos dedos en la frente",
        "Índice y corazón estirados y juntos, con las yemas en la frente.",
    ),
    "palms_together": ("Palmas juntas", "Palmas pegadas delante del pecho, dedos hacia arriba."),
    "v_sign": ("Signo de V", "Índice y corazón separados, resto cerrados, lejos de la cara."),
    "open_palm": ("Mano abierta", "Mano abierta y vertical, con la palma hacia la cámara."),
    "thumbs_up": ("Pulgar arriba", "Puño con el pulgar hacia arriba."),
    "heart_hands": ("Corazón con las manos", "Índices unidos arriba y pulgares abajo."),
    "ok_sign": ("Signo OK", "Pulgar e índice formando un círculo, los otros tres estirados."),
    "index_touch": ("Chocar los índices", "Las dos manos señalando, con las yemas juntas."),
    "both_palms": ("Dos palmas abiertas", "Las dos manos abiertas y separadas, de frente."),
    "horns": ("Cuernos", "Índice y meñique estirados, corazón y anular plegados."),
    "shaka": ("Shaka", "Pulgar y meñique estirados, el resto plegados."),
    "three_fingers": ("Tres dedos", "Índice, corazón y anular estirados; meñique plegado."),
    "point_up": ("Índice arriba", "Solo el índice, apuntando hacia arriba (frecuente al hablar)."),
    "fist": ("Puño", "Mano cerrada con el pulgar plegado (frecuente al hablar)."),
    "wink_left": ("Guiño izquierdo", "Cierra tu ojo izquierdo con el derecho abierto."),
    "wink_right": ("Guiño derecho", "Cierra tu ojo derecho con el izquierdo abierto."),
    "mouth_open": ("Boca abierta", "Boca muy abierta, como diciendo «¡oh!»."),
    "eyebrows_raised": ("Cejas arriba", "Levanta las cejas y mantenlas."),
}


def effect_info(name: str) -> dict[str, Any]:
    cls = REGISTRY[name]
    doc = (cls.__doc__ or sys.modules[cls.__module__].__doc__ or name).strip()
    label, _, desc = doc.partition(":")
    return {
        "name": name,
        "kind": cls.kind,
        "label": label.strip() if desc else name,
        "description": " ".join(desc.split()) if desc else "",
        "params": cls.Params.model_json_schema(),
    }


def validate_config(data: Any) -> AppConfig:
    """Valida como al arrancar `run`, incluidas las comprobaciones de los efectos."""
    cfg = AppConfig.model_validate(data)
    EffectManager(cfg.effects, (64, 36))  # efectos existentes y del tipo correcto
    for name, params in cfg.effects.params.items():
        if name not in REGISTRY:
            raise ValueError(f"Parámetros para un efecto desconocido: {name!r}")
        REGISTRY[name].Params.model_validate(params)
    validate_bindings(cfg.keys.bindings)
    validate_sounds(cfg.audio.effect_sounds)
    if cfg.keys.grab and not cfg.keys.device:
        raise ValueError(
            "El uso exclusivo del teclado necesita elegir un teclado concreto (no «todos»)."
        )
    return cfg


def save_config(cfg: AppConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    backup = path.with_name(path.name + ".bak")
    if path.exists() and not backup.exists():
        shutil.copy2(path, backup)  # la primera vez se conserva el original (con comentarios)
    text = (
        "# Configuración de GestoCam guardada desde la consola web.\n"
        "# Ver config.example.yaml para la descripción de cada campo.\n"
        + yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
    )
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class RunOptions(BaseModel):
    """Opciones de `gestocam run` que se pueden elegir en la consola."""

    model_config = ConfigDict(extra="forbid")
    preview: bool = True
    overlay: bool = True
    stats: bool = True
    dry_run: bool = False
    vision: bool = True
    capture_bg: bool = False
    input: str | None = None
    loop: bool = False
    camera: str | None = None
    device: str | None = None
    verbose: bool = False

    def args(self) -> list[str]:
        a = ["--preview" if self.preview else "--no-preview"]
        a.append("--overlay" if self.overlay else "--no-overlay")
        a.append("--stats" if self.stats else "--no-stats")
        a.append("--vision" if self.vision else "--no-vision")
        a.append("--control-stdin")
        if self.dry_run:
            a.append("--dry-run")
        if self.capture_bg:
            a.append("--capture-bg")
        if self.input:
            a += ["--input", str(Path(self.input).expanduser())]
            if self.loop:
                a.append("--loop")
        if self.camera:
            a += ["--camera", self.camera]
        if self.device:
            a += ["--device", self.device]
        if self.verbose:
            a.append("--verbose")
        return a


class CaptureOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    countdown: float = Field(5.0, ge=0, le=60)
    preview: bool = True
    camera: str | None = None


Mode = Literal["run", "capture-bg"]


class Runner:
    """Gestiona el único proceso hijo (emisión o captura de fondo) y guarda su salida."""

    def __init__(self, config_path: Path, status_path: Path, python: str = sys.executable) -> None:
        self.config_path = config_path
        self.status_path = status_path
        self.python = python
        self._lock = threading.Lock()
        self.proc: subprocess.Popen[str] | None = None
        self.mode: Mode | None = None
        self.options: dict[str, Any] = {}
        self.started: float | None = None
        self.exit_code: int | None = None
        self._logs: deque[tuple[int, str]] = deque(maxlen=2000)
        self._seq = 0

    # --- registro --------------------------------------------------------------------------
    def _log(self, line: str) -> None:
        with self._lock:
            self._seq += 1
            self._logs.append((self._seq, line.rstrip("\n")))

    def logs(self, after: int = 0) -> dict[str, Any]:
        with self._lock:
            lines = [{"seq": s, "text": t} for s, t in self._logs if s > after]
            return {"lines": lines, "last": self._seq}

    # --- proceso ---------------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _base(self, command: str) -> list[str]:
        cmd = [self.python, "-m", "gestocam.cli", command]
        if self.config_path.exists():
            cmd += ["--config", str(self.config_path)]
        return cmd

    def start_run(self, opts: RunOptions) -> None:
        self.status_path.unlink(missing_ok=True)
        cmd = [*self._base("run"), "--status-file", str(self.status_path), *opts.args()]
        self._spawn("run", cmd, opts.model_dump())

    def start_capture(self, opts: CaptureOptions) -> None:
        cmd = [*self._base("capture-bg"), "--countdown", str(opts.countdown)]
        cmd.append("--preview" if opts.preview else "--no-preview")
        if opts.camera:
            cmd += ["--camera", opts.camera]
        self._spawn("capture-bg", cmd, opts.model_dump())

    def _spawn(self, mode: Mode, cmd: list[str], options: dict[str, Any]) -> None:
        if self.running:
            raise RuntimeError("Ya hay un proceso en marcha: detenlo primero.")
        self._log(f"[consola] $ {' '.join(cmd[1:])}")
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.PIPE if mode == "run" else subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=env,
        )
        self.proc, self.mode, self.options = proc, mode, options
        self.started, self.exit_code = time.time(), None
        threading.Thread(target=self._pump, args=(proc,), daemon=True).start()

    def _pump(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            self._log(line)
        code = proc.wait()
        if proc is self.proc:
            self.exit_code = code
        self._log(f"[consola] proceso terminado (código {code})")

    def stop(self, timeout: float = 8.0) -> bool:
        """Cierre limpio con SIGINT (libera cámara y dispositivo virtual); si no responde,
        SIGTERM y por último SIGKILL. Devuelve si había algo que parar."""
        proc = self.proc
        if proc is None or proc.poll() is not None:
            return False
        self._log("[consola] deteniendo…")
        for sig, wait in ((signal.SIGINT, timeout), (signal.SIGTERM, 3.0)):
            proc.send_signal(sig)
            try:
                proc.wait(wait)
                return True
            except subprocess.TimeoutExpired:
                self._log(f"[consola] no responde a {sig.name}")
        proc.kill()
        proc.wait()
        return True

    def send(self, action: str) -> None:
        """Envía una acción a la emisión en marcha (una línea por su entrada estándar)."""
        proc = self.proc
        if not self.running or self.mode != "run" or proc is None or proc.stdin is None:
            raise RuntimeError("La emisión no está en marcha.")
        try:
            proc.stdin.write(action + "\n")
            proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError("La emisión no acepta órdenes ahora mismo.") from exc

    def capture_now(self) -> None:
        """Durante la emisión, pide capturar el fondo (lo mismo que la tecla 'b')."""
        if not self.running or self.mode != "run" or self.proc is None:
            raise RuntimeError("La emisión no está en marcha.")
        if not self.options.get("vision", True):
            raise RuntimeError("La emisión va sin detección (--no-vision): no hay fondo.")
        self.proc.send_signal(signal.SIGUSR1)

    def snapshot(self) -> dict[str, Any]:
        running = self.running
        return {
            "running": running,
            "mode": self.mode,
            "pid": self.proc.pid if self.proc is not None else None,
            "started": self.started,
            "options": self.options,
            "exit_code": None if running else self.exit_code,
            "live": read_status(self.status_path) if running and self.mode == "run" else None,
        }


def system_checks(cfg_path: Path) -> dict[str, Any]:
    try:
        cfg = load_config(cfg_path) if cfg_path.exists() else AppConfig()
        cfg_error = None
    except (ValueError, ValidationError) as exc:
        cfg, cfg_error = AppConfig(), str(exc)
    models_dir = cfg.vision.models_dir or default_models_dir()
    missing = [m.filename for m in MODELS.values() if not (models_dir / m.filename).exists()]
    out_dev = Path(cfg.output.device)
    return {
        "config_path": str(cfg_path),
        "config_exists": cfg_path.exists(),
        "config_error": cfg_error,
        "models_dir": str(models_dir),
        "models_missing": missing,
        "output_device": str(out_dev),
        "output_device_exists": out_dev.exists(),
        "saved_plate": str(cfg.background.saved_plate),
        "saved_plate_exists": cfg.background.saved_plate.expanduser().exists(),
        "background_mode": cfg.background.mode,
        "display": bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")),
        "screenshots_dir": str(target_dir(cfg.screenshots)),
    }


def meta() -> dict[str, Any]:
    return {
        "gestures": [
            {
                "name": g,
                "label": GESTURE_INFO[g][0],
                "how": GESTURE_INFO[g][1],
                "face": g in FACE_GESTURES,
            }
            for g in ALL_GESTURES
        ],
        "effects": [effect_info(n) for n in REGISTRY],
        "sounds": [{"name": n, "label": label} for n, (label, _) in SOUNDS.items()],
        "special_actions": [{"name": n, "label": label} for n, (_, label) in SPECIAL.items()],
        "keys": list(KEY_CODES),
        "defaults": AppConfig().model_dump(mode="json"),
        "schema": AppConfig.model_json_schema(),
        "thresholds": GestureThresholds.model_json_schema(),
    }


class ConsoleApp:
    """Lo que gestiona la consola además de la emisión: acciones, sonidos, atajos globales
    y el micro virtual."""

    def __init__(self, config_path: Path, runner: Runner) -> None:
        self.config_path = config_path
        self.runner = runner
        self.cfg = self._load()
        self.player = SoundPlayer(self.cfg.audio)
        self.keys: KeyListener | None = None
        self.key_error: str | None = None
        self.recent: deque[dict[str, Any]] = deque(maxlen=20)
        self._lock = threading.Lock()
        self._audio_cache: tuple[float, dict[str, Any]] | None = None

    def _load(self) -> AppConfig:
        try:
            return load_config(self.config_path) if self.config_path.exists() else AppConfig()
        except (ValueError, ValidationError):
            return AppConfig()

    def config(self) -> dict[str, Any]:
        cfg = load_config(self.config_path) if self.config_path.exists() else AppConfig()
        return cfg.model_dump(mode="json")

    # --- configuración en caliente ---------------------------------------------------------
    def apply(self, cfg: AppConfig) -> None:
        """Aplica lo que la consola gestiona por sí misma (sonidos y atajos)."""
        with self._lock:
            self.cfg = cfg
            self.player.cfg = cfg.audio
            self._restart_keys()

    def _restart_keys(self) -> None:
        if self.keys is not None:
            self.keys.stop()
            self.keys = None
        self.key_error = None
        kc = self.cfg.keys
        if kc.mode not in ("global", "both"):
            return
        devices = list_keyboards()
        if kc.device:
            devices = [d for d in devices if d.name == kc.device]
            if not devices:
                self.key_error = f"No está conectado el teclado «{kc.device}»."
                return
        try:
            listener = KeyListener(devices, self.on_key, grab=kc.grab)
            listener.start()
        except (PermissionError, ValueError) as exc:
            self.key_error = (
                f"{exc}. Para los atajos globales, ejecuta una vez "
                "«sudo scripts/setup_keyboard_access.sh» y vuelve a iniciar sesión."
            )
            return
        self.keys = listener
        if listener.errors:
            self.key_error = "; ".join(listener.errors)

    # --- acciones --------------------------------------------------------------------------
    def on_key(self, key: str) -> None:
        action = self.cfg.keys.bindings.get(key)
        if action is None:
            return
        try:
            self.do_action(action, f"tecla {key}")
        except (ValueError, RuntimeError) as exc:
            log.info("Atajo %s (%s): %s", key, action, exc)

    def do_action(self, text: str, source: str = "consola") -> str:
        """Lanza una acción. Los sonidos los reproduce la consola (funcionan sin emisión);
        el resto se envía a la emisión en marcha."""
        action = parse_action(text)
        result = "hecho"
        try:
            if action.kind == "sound":
                if not self.player.play(action.arg):
                    result = "sonido desactivado o sin salida de audio"
            else:
                self.runner.send(action.text)
                result = "enviado a la emisión"
        except RuntimeError as exc:
            result = str(exc)
            raise
        finally:
            self.recent.appendleft(
                {"time": time.time(), "action": action.text, "source": source, "result": result}
            )
        return result

    # --- audio -----------------------------------------------------------------------------
    def audio_status(self, max_age: float = 2.0) -> dict[str, Any]:
        now = time.monotonic()
        if self._audio_cache is None or now - self._audio_cache[0] > max_age:
            self._audio_cache = (now, mixer.status())
        return self._audio_cache[1]

    def set_mic(self, active: bool, mic: str | None) -> dict[str, Any]:
        self._audio_cache = None
        if active:
            used = mixer.start(mic or self.cfg.audio.mic_source)
            log.info("GestoCam Micro activo con %s", used)
        else:
            mixer.stop()
        return self.audio_status(0)

    def keyboard_status(self) -> dict[str, Any]:
        k = self.keys
        return {
            "mode": self.cfg.keys.mode,
            "active": bool(k and k.active),
            "devices": [d.name for d in k.devices] if k else [],
            "grab": bool(k and k.grab),
            "error": self.key_error,
            "last_key": k.last_key if k else None,
        }

    def devices(self) -> dict[str, Any]:
        try:
            sources = [{"name": x.name, "label": x.description} for x in mixer.list_sources()]
            default = mixer.default_source()
            audio_error = None
        except mixer.AudioError as exc:
            sources, default, audio_error = [], None, str(exc)
        return {
            "keyboards": [
                {"name": d.name, "path": d.path, "readable": d.readable, "keypad": d.keypad}
                for d in list_keyboards()
            ],
            "sources": sources,
            "default_source": default,
            "audio_error": audio_error,
        }

    def close(self) -> None:
        if self.keys is not None:
            self.keys.stop()
        with contextlib.suppress(mixer.AudioError):
            mixer.stop()


def _page() -> bytes:
    return resources.files("gestocam.console").joinpath("index.html").read_bytes()


def make_handler(app: ConsoleApp, port: int) -> type[BaseHTTPRequestHandler]:
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}

    class Handler(BaseHTTPRequestHandler):
        server_version = "GestoCamConsole"

        def log_message(self, format: str, *args: Any) -> None:
            log.debug("%s - %s", self.address_string(), format % args)

        # --- respuestas --------------------------------------------------------------------
        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data: Any, status: int = 200) -> None:
            body = json.dumps(data, ensure_ascii=False).encode()
            self._send(status, body, "application/json; charset=utf-8")

        def _error(self, status: int, message: str) -> None:
            self._json({"error": message}, status)

        def _body(self) -> Any:
            length = int(self.headers.get("Content-Length") or 0)
            if length > 1 << 20:
                raise ValueError("Cuerpo demasiado grande")
            raw = self.rfile.read(length) if length else b"{}"
            return json.loads(raw or b"{}")

        def _host_ok(self) -> bool:
            if self.headers.get("Host") in allowed_hosts:
                return True
            self._error(HTTPStatus.FORBIDDEN, "Host no permitido")
            return False

        # --- rutas -------------------------------------------------------------------------
        def do_GET(self) -> None:
            if not self._host_ok():
                return
            url = urlsplit(self.path)
            if url.path in ("/", "/index.html"):
                self._send(200, _page(), "text/html; charset=utf-8")
            elif url.path == "/api/meta":
                self._json(meta())
            elif url.path == "/api/config":
                try:
                    self._json(app.config())
                except (ValueError, ValidationError) as exc:
                    self._error(HTTPStatus.UNPROCESSABLE_ENTITY, f"Configuración inválida: {exc}")
            elif url.path == "/api/status":
                self._json(
                    {
                        "process": app.runner.snapshot(),
                        "checks": system_checks(app.config_path),
                        "audio": app.audio_status(),
                        "keyboard": app.keyboard_status(),
                        "recent": list(app.recent),
                    }
                )
            elif url.path == "/api/devices":
                self._json(app.devices())
            elif url.path == "/api/logs":
                after = int(parse_qs(url.query).get("after", ["0"])[0] or 0)
                self._json(app.runner.logs(after))
            elif url.path == "/api/health":
                self._json({"ok": True})
            else:
                self._error(HTTPStatus.NOT_FOUND, "No existe")

        def do_PUT(self) -> None:
            self._mutate()

        def do_POST(self) -> None:
            self._mutate()

        def _mutate(self) -> None:
            if not self._host_ok():
                return
            if self.headers.get(CSRF_HEADER) != "1":
                self._error(HTTPStatus.FORBIDDEN, f"Falta la cabecera {CSRF_HEADER}")
                return
            path = urlsplit(self.path).path
            try:
                body = self._body()
                if path == "/api/config" and self.command == "PUT":
                    cfg = validate_config(body)
                    save_config(cfg, app.config_path)
                    app.apply(cfg)
                    self._json(
                        {"saved": str(app.config_path), "config": cfg.model_dump(mode="json")}
                    )
                elif path == "/api/validate":
                    validate_config(body)
                    self._json({"ok": True})
                elif path == "/api/run":
                    app.runner.start_run(RunOptions.model_validate(body))
                    self._json(app.runner.snapshot())
                elif path == "/api/action":
                    text = str(body.get("action", ""))
                    self._json({"result": app.do_action(text, str(body.get("source", "consola")))})
                elif path == "/api/mic":
                    mic = body.get("mic") or None
                    self._json(app.set_mic(bool(body.get("active")), mic))
                elif path == "/api/stop":
                    self._json({"stopped": app.runner.stop()})
                elif path == "/api/restart":
                    opts = RunOptions.model_validate(body or app.runner.options)
                    app.runner.stop()
                    app.runner.start_run(opts)
                    self._json(app.runner.snapshot())
                elif path == "/api/capture-bg":
                    if app.runner.running and app.runner.mode == "run":
                        app.runner.capture_now()
                    else:
                        app.runner.start_capture(CaptureOptions.model_validate(body))
                    self._json(app.runner.snapshot())
                else:
                    self._error(HTTPStatus.NOT_FOUND, "No existe")
            except ValidationError as exc:
                errors = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]
                self._json({"error": "Datos no válidos", "details": errors}, 422)
            except (ValueError, RuntimeError, OSError, mixer.AudioError) as exc:
                self._error(HTTPStatus.CONFLICT, str(exc))

    return Handler


def serve(
    port: int = 8765, config_path: Path = DEFAULT_CONFIG_PATH, host: str = "127.0.0.1"
) -> None:
    status_dir = Path(tempfile.mkdtemp(prefix="gestocam-console-"))
    runner = Runner(config_path, status_dir / "status.json")
    app = ConsoleApp(config_path, runner)
    server = ThreadingHTTPServer((host, port), make_handler(app, port))
    server.daemon_threads = True

    def _shutdown(signum: int, _frame: object) -> None:
        log.info("Señal %s: cerrando la consola", signal.Signals(signum).name)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
    app.apply(app.cfg)  # atajos globales según la configuración guardada
    if app.cfg.audio.virtual_mic:
        try:
            app.set_mic(True, None)
        except mixer.AudioError as exc:
            log.warning("No se pudo crear GestoCam Micro: %s", exc)
    log.info("Consola de GestoCam en http://127.0.0.1:%d", port)
    try:
        server.serve_forever(poll_interval=0.25)
    finally:
        runner.stop()
        app.close()
        server.server_close()
        shutil.rmtree(status_dir, ignore_errors=True)
        log.info("Consola cerrada")
