#!/usr/bin/env python3
"""Descarga, una sola vez, los modelos de MediaPipe y comprueba su SHA-256.

Uso: uv run scripts/fetch_models.py [--dir DIR] [--force]
Es el único punto del proyecto que accede a la red.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import urllib.request
from pathlib import Path

from gestocam.vision.models import MODELS, default_models_dir, sha256_of


def fetch(dest_dir: Path, force: bool = False) -> int:
    dest_dir.mkdir(parents=True, exist_ok=True)
    failures = 0
    for name, spec in MODELS.items():
        target = dest_dir / spec.filename
        if target.exists() and not force:
            if sha256_of(target) == spec.sha256:
                print(f"[ok]   {name}: {target}")
                continue
            print(f"[mal]  {name}: hash incorrecto, se vuelve a descargar")
        print(f"[get]  {name}: {spec.url}")
        with tempfile.NamedTemporaryFile(dir=dest_dir, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            with urllib.request.urlopen(spec.url, timeout=60) as resp:
                while chunk := resp.read(1 << 16):
                    tmp.write(chunk)
        digest = sha256_of(tmp_path)
        if digest != spec.sha256:
            tmp_path.unlink()
            print(f"[error] {name}: SHA-256 {digest} != {spec.sha256}", file=sys.stderr)
            failures += 1
            continue
        tmp_path.chmod(0o644)
        tmp_path.replace(target)
        print(f"[ok]   {name}: {target}")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", type=Path, default=default_models_dir())
    parser.add_argument("--force", action="store_true", help="Descargar aunque ya existan.")
    args = parser.parse_args()
    sys.exit(1 if fetch(args.dir, args.force) else 0)


if __name__ == "__main__":
    main()
