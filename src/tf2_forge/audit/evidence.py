"""Durable evidence for one set of build inputs, outside the compiler's clean directory."""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from pathlib import Path

from tf2_forge.config import TF2Install


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(install: TF2Install, *, tools=()) -> str:
    """Invalidate results on updates to the implementation, game or mounted assets."""
    key = hashlib.sha256()
    package = Path(__file__).resolve().parents[1]
    # Isolate changes in the renderer from changes in the compiler.
    sources = [package / name for name in ("assets.py", "bsp.py", "config.py", "vpk.py")]
    if tools:
        sources += [package / "maps" / name for name in ("compiler.py", "content.py", "pack.py")]
    else:
        sources += [package / "render_material.py"] + sorted(
            p for p in (package / "studio").glob("*.py") if p.name != "walk.py"
        )
    for src in sources:
        key.update(src.name.encode())
        key.update(src.read_bytes())
    files = [install.tf_dir / "gameinfo.txt", install.tf_dir / "lights.rad"]
    files += [f for name in tools if (f := install.tool_path(name))]
    archives = [f for _, f in install.discover_vpk_archives()]
    files += archives
    for base in sorted({path.parent for path in archives}):
        files.extend(sorted(base.glob("*_[0-9][0-9][0-9].vpk")))
    if install.custom_dir.is_dir():
        files.extend(sorted(install.custom_dir.rglob("*")))
    for f in files:
        if f.is_file():
            stat = f.stat()
            key.update(f"{f}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return key.hexdigest()


def audit_fingerprint() -> str:
    """Build reuse can outlive the implementation of a particular check."""
    import sys
    from importlib.metadata import PackageNotFoundError, version

    code = Path(__file__).resolve().parents[1]
    key = hashlib.sha256(sys.version.encode())
    for name in ("numpy", "scipy"):
        try:
            key.update(version(name).encode())
        except PackageNotFoundError:
            pass
    for path in sorted(code.rglob("*.py")):
        key.update(path.relative_to(code).as_posix().encode())
        key.update(path.read_bytes())
    return key.hexdigest()


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
    try:
        temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def resolve_bsp(target: str, install: TF2Install) -> Path:
    """Accept the exact report or BSP, or a bare installed name. Never silently recompile."""
    path = Path(target)
    if path.suffix.lower() == ".json":
        report = json.loads(path.read_text(encoding="utf-8"))
        if not report.get("ok") or not report.get("bsp"):
            raise ValueError("No successful compiled artifact in that report.")
        path = Path(report["bsp"])
        if digest(path) != report["bsp_sha256"]:
            raise ValueError("BSP changed since this report. Run maps check again.")
    elif re.fullmatch(r"[\w-]+", target):
        path = install.maps_dir / (target + ".bsp")
    if path.suffix.lower() != ".bsp" or not path.is_file():
        raise ValueError("Pass a compiled .bsp, an installed name, or a successful check.json report.")
    return path.resolve()
