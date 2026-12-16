# Añadir un efecto (≈ 20 minutos)

Un efecto nuevo es **un módulo en `src/gestocam/effects/` y una línea en el registro**.

## 1. Escribe el módulo

Un efecto de desaparición solo tiene que dibujar el estado para una cantidad de
desaparición `u` (0 = persona visible, 1 = sustituida por el fondo). La reaparición es el
mismo recorrido al revés, así que no hay que programarla.

`src/gestocam/effects/pixelate.py`:

```python
"""Pixelado: la silueta se convierte en bloques cada vez más grandes y se funde con el fondo."""

from __future__ import annotations

import cv2

from gestocam.background import Masks
from gestocam.effects.base import Effect, EffectParams, blend, hide_person, smoothstep
from gestocam.frame import Image
from gestocam.vision.types import Observation


class PixelateParams(EffectParams):  # aparece en effects.params.pixelate del YAML
    duration_s: float = 0.8
    max_block: int = 48


class Pixelate(Effect):
    name = "pixelate"  # nombre para la configuración
    Params = PixelateParams
    params: PixelateParams

    def render(
        self, u: float, frame: Image, masks: Masks | None, landmarks: Observation | None
    ) -> Image:
        if masks is None or masks.bbox is None or u <= 0:
            return frame
        block = max(1, round(self.params.max_block * smoothstep(0.0, 0.7, u)))
        h, w = frame.shape[:2]
        small = cv2.resize(
            frame, (max(1, w // block), max(1, h // block)), interpolation=cv2.INTER_AREA
        )
        pixels = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        out = blend(frame, pixels, masks.tight, masks.bbox)  # persona pixelada
        return blend(out, hide_person(frame, masks), masks.person * smoothstep(0.5, 1.0, u))
```

Lo que tienes a mano (`effects/base.py`):

| Elemento | Para qué |
|---|---|
| `frame` | Fotograma actual BGR a resolución de salida |
| `masks.person` | Zona a sustituir (dilatada y difuminada), float 0-1 |
| `masks.tight` | Silueta ajustada, para recortar a la persona |
| `masks.plate` | Fondo sin persona, ya compensado de exposición |
| `masks.bbox` | Caja de la persona `(x0, y0, x1, y1)` o `None` |
| `landmarks` | `Observation` con manos y cara (puede ser `None`) |
| `self.ctx` | Dirección, tamaño de salida, `rng` y `anchor` (punto del gesto) |
| `on_start()` | Precalcular partículas, sprites… |
| `render_absent()` | Qué mostrar mientras se está ausente (por defecto, solo el fondo) |
| `blend`, `hide_person`, `add_light`, `smoothstep`, `bell` | Utilidades de composición |
| `effects/particles.py` | `splat` y `ParticleSystem` vectorizados |

Para una **reacción** (no cambia la presencia) usa `kind = "reaction"` y mira
`effects/reactions.py`.

Consejo de rendimiento: trabaja dentro de `masks.bbox`, calcula lo que sea suave a baja
resolución y mezcla con `blend`/`add_light` (usan `cv2.blendLinear` y suma saturada).

## 2. Regístralo

En `src/gestocam/effects/__init__.py`, importa la clase y añádela a `_EFFECTS`:

```python
from gestocam.effects.pixelate import Pixelate

...
_EFFECTS: tuple[type[Effect], ...] = (
    ...,
    Pixelate,
)
```

## 3. Asígnale un gesto

En la consola web (`./start.sh`) el efecto ya aparece en los desplegables, con el nombre y
la descripción de la primera línea del docstring del módulo («Nombre: descripción»; si el
módulo tiene varios efectos, pon el docstring en cada clase), y sus parámetros en
«Parámetros de los efectos». O, a mano, en `~/.config/gestocam/config.yaml`:

```yaml
effects:
  vanish:
    v_sign: pixelate
  params:
    pixelate: {duration_s: 1.0, max_block: 64}
```

## 4. Pruébalo

```bash
uv run pytest tests/test_effects_core.py   # se prueba solo: corre en ambas direcciones,
                                           # oculta a la persona al final y la recupera
uv run gestocam run --record-test demo.mp4 # míralo y comprueba su coste en ms
uv run gestocam run --preview --overlay --dry-run
```

`test_effects_core.py` recorre el registro, así que cualquier efecto nuevo queda cubierto
por las pruebas genéricas (forma y tipo de la imagen, duración, ida y vuelta).
