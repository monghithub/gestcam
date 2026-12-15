"""Configuración de GestoCam: YAML validado con Pydantic."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

CONFIG_DIR = Path.home() / ".config" / "gestocam"
DEFAULT_CONFIG_PATH = CONFIG_DIR / "config.yaml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CameraConfig(_Strict):
    """Webcam de entrada."""

    device: int | str = Field(0, description="Índice (0) o ruta (/dev/video0) de la webcam.")
    width: int = Field(1280, gt=0)
    height: int = Field(720, gt=0)
    fps: int = Field(30, gt=0, le=120)
    mjpg: bool = Field(True, description="Pedir MJPG a la webcam si lo soporta.")


class OutputConfig(_Strict):
    """Cámara virtual de salida (v4l2loopback)."""

    device: str = "/dev/video10"
    width: int = Field(1280, gt=0)
    height: int = Field(720, gt=0)
    fps: int = Field(30, gt=0, le=120)
    pixel_format: Literal["yu12", "yuyv"] = Field(
        "yu12", description="Formato publicado: yu12 (I420) o yuyv."
    )
    mirror: bool = Field(False, description="Voltear horizontalmente la salida.")


class VisionConfig(_Strict):
    """Inferencia de MediaPipe."""

    models_dir: Path | None = Field(None, description="Por defecto, models/ del repositorio.")
    inference_height: int = Field(
        480, ge=120, description="Alto de la copia reducida sobre la que se infiere."
    )
    num_hands: int = Field(2, ge=1, le=2)
    min_hand_detection: float = Field(0.6, ge=0, le=1)
    min_hand_presence: float = Field(0.6, ge=0, le=1)
    min_hand_tracking: float = Field(0.5, ge=0, le=1)
    min_face_detection: float = Field(0.5, ge=0, le=1)
    face_every: int = Field(2, ge=1, description="Detectar la cara cada N fotogramas.")


GestureName = Literal[
    "two_fingers_forehead", "palms_together", "v_sign", "open_palm", "thumbs_up", "heart_hands"
]
ALL_GESTURES: tuple[GestureName, ...] = (
    "palms_together",
    "heart_hands",
    "two_fingers_forehead",
    "v_sign",
    "thumbs_up",
    "open_palm",
)


DEFAULT_HOLD_S: dict[GestureName, float] = {
    "two_fingers_forehead": 0.8,
    "palms_together": 0.5,
    "v_sign": 0.8,
    "open_palm": 1.0,
    "thumbs_up": 0.6,
    "heart_hands": 0.6,
}


class GestureThresholds(_Strict):
    """Umbrales geométricos. Las distancias se miden en unidades del tamaño de la mano
    (muñeca a nudillo del dedo corazón) salvo las que indican «cara» (ancho de la cara)."""

    finger_extended_ratio: float = Field(
        0.90,
        description="Rectitud mínima (distancia nudillo-yema / longitud del dedo) para "
        "considerar un dedo extendido. 1 = recto.",
    )
    finger_folded_ratio: float = Field(
        0.65,
        description="Rectitud por debajo de la cual el dedo está plegado. Entre ambos "
        "umbrales el dedo no cuenta ni como extendido ni como plegado.",
    )
    thumb_extended_angle: float = Field(140, description="Ángulo mínimo en MCP e IP del pulgar.")
    fingers_together_max: float = Field(
        0.35,
        description="Distancia máxima entre yemas de índice y corazón para «juntos».",
    )
    v_spread_min: float = Field(
        0.45,
        description="Distancia mínima entre yemas de índice y corazón para el signo V.",
    )
    forehead_near_max: float = Field(
        0.6,
        description="Distancia máxima yemas-frente para tocar la frente, en anchos de cara.",
    )
    forehead_far_min: float = Field(
        0.9,
        description="Distancia mínima yemas-frente del signo V, en anchos de cara.",
    )
    forehead_offset: float = Field(
        0.7,
        description="Frente = punto medio de los ojos + factor · (ojos - boca).",
    )
    palms_wrist_max: float = Field(0.9, description="Distancia máxima entre muñecas (palmas).")
    palms_tips_max: float = Field(0.5, description="Distancia máxima entre yemas del corazón.")
    palms_single_width_max: float = Field(
        0.5,
        description="Palmas juntas vistas como una sola mano: ancho máximo de la palma "
        "(nudillo del índice a nudillo del meñique). Una mano abierta de frente mide ~0,65.",
    )
    fingers_closed_gap_max: float = Field(
        0.35,
        description="Separación media máxima entre yemas vecinas para «dedos juntos».",
    )
    open_palm_width_min: float = Field(
        0.5,
        description="Ancho mínimo de la palma para «mano abierta» (palma hacia la cámara).",
    )
    heart_tips_max: float = Field(
        0.5,
        description="Distancia máxima entre yemas de índices y entre yemas de pulgares.",
    )
    thumbs_up_max_tilt: float = Field(
        35,
        description="Desviación máxima (grados) del pulgar respecto a la vertical.",
    )
    open_palm_max_tilt: float = Field(
        40,
        description="Desviación máxima (grados) de la mano abierta respecto a la vertical.",
    )


class GesturesConfig(_Strict):
    enabled: list[GestureName] = Field(default_factory=lambda: list(ALL_GESTURES))
    priority: list[GestureName] = Field(
        default_factory=lambda: list(ALL_GESTURES),
        description="Si varios gestos coinciden en un fotograma, gana el primero de la lista.",
    )
    hold_s: dict[GestureName, float] = Field(
        default_factory=lambda: dict(DEFAULT_HOLD_S),
        description="Tiempo de mantenimiento (s) para confirmar cada gesto.",
    )
    min_frames: int = Field(5, ge=1, description="Fotogramas consecutivos mínimos (histéresis).")
    grace_frames: int = Field(
        2,
        ge=0,
        description="Fotogramas sin el gesto tolerados sin reiniciar el mantenimiento.",
    )
    cooldown_s: float = Field(2.0, ge=0, description="Enfriamiento tras disparar un gesto.")
    max_speed: float = Field(
        2.5,
        gt=0,
        description="Velocidad máxima de la mano (tamaños de mano por segundo, "
        "media de ~0,25 s) para confirmar un gesto. Al gesticular hablando se superan 4/s; "
        "un gesto sostenido queda por debajo de 1/s.",
    )
    thresholds: GestureThresholds = Field(default_factory=GestureThresholds)


class BackgroundConfig(_Strict):
    """Plano de fondo limpio que sustituye a la persona al desaparecer."""

    mode: Literal["plate", "image", "blur"] = Field(
        "plate",
        description="plate: fondo capturado (capture-bg o --capture-bg); image: "
        "imagen propia; blur: fondo reconstruido y desenfocado (sin captura previa).",
    )
    image: Path | None = Field(None, description="Imagen de fondo para mode: image.")
    saved_plate: Path = Field(
        Path("~/.config/gestocam/background.png"),
        description="Dónde guarda `capture-bg --save` el fondo y de dónde se carga.",
    )
    capture_frames: int = Field(30, ge=1, le=120, description="Fotogramas para la mediana.")
    capture_countdown_s: float = Field(5.0, ge=0, description="Cuenta atrás para salir de plano.")
    exposure_compensation: bool = Field(
        True,
        description="Ajustar ganancia y desplazamiento por canal del fondo a la "
        "iluminación actual, medida en las zonas sin persona.",
    )
    mask_threshold: float = Field(
        0.5,
        gt=0,
        lt=1,
        description="Confianza a partir de la cual un píxel es persona.",
    )
    mask_dilate_px: int = Field(
        14,
        ge=0,
        description="Dilatación de la máscara (px de salida) para no dejar halo.",
    )
    mask_feather_px: int = Field(15, ge=0, description="Suavizado del borde de la máscara.")
    mask_smoothing: float = Field(
        0.5,
        ge=0,
        lt=1,
        description="Suavizado temporal de la máscara (0 = ninguno).",
    )


DEFAULT_VANISH: dict[GestureName, str] = {
    "two_fingers_forehead": "instant_transmission",
    "palms_together": "kawarimi",
    "v_sign": "stardust",
    "open_palm": "cloak",
}
DEFAULT_REACTIONS: dict[GestureName, str] = {"thumbs_up": "confetti", "heart_hands": "hearts"}


class EffectsConfig(_Strict):
    vanish: dict[GestureName, str] = Field(
        default_factory=lambda: dict(DEFAULT_VANISH),
        description="Gesto -> efecto de desaparición. Quitar una línea desactiva el efecto.",
    )
    reactions: dict[GestureName, str] = Field(
        default_factory=lambda: dict(DEFAULT_REACTIONS),
        description="Gesto -> reacción (no cambia la presencia).",
    )
    return_gesture: GestureName | None = Field(
        None,
        description="Gesto para reaparecer. null = el mismo con el que se desapareció.",
    )
    return_effect: str | None = Field(
        None,
        description="Efecto de reaparición. null = el de salida, invertido.",
    )
    auto_return_s: float | None = Field(
        None,
        gt=0,
        description="Reaparecer solo tras estos segundos (null = nunca).",
    )
    params: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description="Parámetros por efecto, p. ej. {stardust: {duration_s: 2.0}}.",
    )


class PerformanceConfig(_Strict):
    adaptive: bool = Field(
        True,
        description="Bajar la resolución de inferencia (nunca la de salida) si no se "
        "llega a tiempo, y recuperarla cuando sobre margen.",
    )
    budget_ms: float = Field(30.0, gt=0, description="Tiempo objetivo de procesado por fotograma.")
    inference_heights: list[int] = Field(
        default_factory=lambda: [480, 384, 320, 256],
        description="Escalones de resolución de inferencia, de mayor a menor.",
    )


class StatsConfig(_Strict):
    interval_s: float = Field(2.0, gt=0, description="Cada cuánto se registran estadísticas.")


class AppConfig(_Strict):
    camera: CameraConfig = Field(default_factory=CameraConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    gestures: GesturesConfig = Field(default_factory=GesturesConfig)
    background: BackgroundConfig = Field(default_factory=BackgroundConfig)
    effects: EffectsConfig = Field(default_factory=EffectsConfig)
    performance: PerformanceConfig = Field(default_factory=PerformanceConfig)
    stats: StatsConfig = Field(default_factory=StatsConfig)


def load_config(path: Path | None = None) -> AppConfig:
    """Carga la configuración. Si no se indica ruta y no existe el fichero, usa los valores
    por defecto. Si se indica una ruta que no existe, es un error."""
    if path is None:
        path = DEFAULT_CONFIG_PATH
        if not path.exists():
            return AppConfig()
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: la raíz del YAML debe ser un mapa")
    return AppConfig.model_validate(data)
