"""TF2 installation and toolchain discovery."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

STEAM_CANDIDATE_ROOTS = (
    Path(r"C:\Program Files (x86)\Steam"),
    Path(r"C:\Program Files\Steam"),
    Path.home() / ".local" / "share" / "Steam",
    Path.home() / ".steam" / "steam",
)

TF2_DIR_NAME = "Team Fortress 2"


@dataclass(frozen=True, slots=True)
class TF2Install:
    """Resolved paths for a local Team Fortress 2 installation."""

    root: Path

    @property
    def tf_dir(self) -> Path:
        return self.root / "tf"

    @property
    def hl2_dir(self) -> Path:
        return self.root / "hl2"

    @property
    def custom_dir(self) -> Path:
        return self.tf_dir / "custom"

    @property
    def maps_dir(self) -> Path:
        return self.tf_dir / "maps"

    @property
    def bin_dir(self) -> Path:
        x64 = self.root / "bin" / "x64"
        return x64 if x64.is_dir() else self.root / "bin"

    def tool_path(self, name: str) -> Path | None:
        """Locate a Source SDK compiler/utility executable in bin/x64 or bin/."""
        exe = name if name.lower().endswith(".exe") else f"{name}.exe"
        for directory in (self.root / "bin" / "x64", self.root / "bin"):
            for candidate in (directory / exe, directory / name):
                if candidate.is_file():
                    return candidate
        return None

    def discover_vpk_archives(
        self,
        *,
        include_hl2: bool = True,
        include_custom: bool = True,
    ) -> list[tuple[str, Path]]:
        """Return (mount_name, vpk_path) ordered from lowest to highest precedence.

        Matches TF2's mount precedence: hl2 -> tf -> tf/custom.
        """
        archives: list[tuple[str, Path]] = []

        if include_hl2 and self.hl2_dir.is_dir():
            for vpk in sorted(self.hl2_dir.glob("*_dir.vpk")):
                if vpk.is_file():
                    archives.append((f"hl2/{vpk.name}", vpk))

        if self.tf_dir.is_dir():
            for vpk in sorted(self.tf_dir.glob("*_dir.vpk")):
                if vpk.is_file():
                    archives.append((f"tf/{vpk.name}", vpk))

        if include_custom and self.custom_dir.is_dir():
            for vpk in sorted(self.custom_dir.glob("*.vpk")):
                if not vpk.is_file():
                    continue
                # Skip numbered chunks like foo_000.vpk; include standalone .vpk and *_dir.vpk
                if re.search(r"_\d{3}\.vpk$", vpk.name, re.IGNORECASE):
                    continue
                archives.append((f"custom/{vpk.name}", vpk))

        return archives


def _steam_library_paths() -> list[Path]:
    """Read Steam library folders from libraryfolders.vdf if present."""
    libraries: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        try:
            resolved = p.resolve()
        except OSError:
            resolved = p
        if resolved not in seen and resolved.is_dir():
            seen.add(resolved)
            libraries.append(resolved)

    for steam_root in STEAM_CANDIDATE_ROOTS:
        if not steam_root.is_dir():
            continue
        _add(steam_root)
        vdf_path = steam_root / "steamapps" / "libraryfolders.vdf"
        if not vdf_path.is_file():
            continue
        try:
            text = vdf_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for match in re.finditer(r'"path"\s+"([^"]+)"', text):
            raw_path = match.group(1).replace("\\\\", "\\")
            _add(Path(raw_path))

    return libraries


def find_tf2_install(explicit_dir: str | Path | None = None) -> TF2Install:
    """Resolve the local TF2 installation directory.

    Search order:
    1. Explicit path argument (`--tf2-dir`)
    2. `TF2_DIR` environment variable
    3. Steam library folders (`libraryfolders.vdf` + standard Steam roots)
    """
    if explicit_dir is not None:
        candidate = Path(explicit_dir)
        if (candidate / "tf").is_dir():
            return TF2Install(root=candidate.resolve())
        raise FileNotFoundError(
            f"Invalid TF2 directory (missing 'tf' subdirectory): {candidate}"
        )

    candidates: list[Path] = []

    env_dir = os.environ.get("TF2_DIR")
    if env_dir:
        candidates.append(Path(env_dir))

    for lib in _steam_library_paths():
        candidates.append(lib / "steamapps" / "common" / TF2_DIR_NAME)

    for candidate in candidates:
        if (candidate / "tf").is_dir():
            return TF2Install(root=candidate.resolve())

    raise FileNotFoundError(
        "Could not locate Team Fortress 2 installation. "
        "Pass --tf2-dir or set the TF2_DIR environment variable."
    )
