# TF2 Forge

Unified creator toolkit and sandbox for **Team Fortress 2**. See [ideas.md](ideas.md) for the roadmap and status tracker, and [AGENTS.md](AGENTS.md) for agent workflow guidelines.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

## Asset & VPK Explorer (`#1`)

Reads directly from your local TF2 `*_dir.vpk` archives (plus `hl2/` shared VPKs, `tf/maps/`, and `tf/custom/`) with no static JSON cache needed.

```powershell
# Inspect detected TF2 install, VPKs, and compiler tools
tf2-forge env

# Summary counts across all TF2 assets
tf2-forge assets stats

# Search props, materials, textures, sounds, scripts (supports multi-term, globs, --regex)
tf2-forge assets search "2fort crate" --kind model
tf2-forge assets search "concrete wall" --kind material --limit 20

# Inspect metadata (.mdl Hammer-unit bounding box, .vtf resolution/format, .vmt shader/params)
tf2-forge assets info models/props_2fort/miningcrate001.mdl
tf2-forge assets info concrete/concretewall001a

# Verify asset paths exist (exits non-zero if any are missing)
tf2-forge assets check models/props_2fort/miningcrate001.mdl concrete/concretewall001a tools/toolsnodraw
```

## Programmatic Map Builder, Compiler & Hot-Reload (`#2` + basic `#4`)

Author maps in Python (`maps/<name>.py` exporting `def build() -> VMFMap:`), validate structure and catalog assets, compile cleanly into `build/<name>/`, and launch or hot-reload in TF2 without restarting the game.

```powershell
# List map scripts in maps/
tf2-forge maps list

# Validate structure + mounted TF2/HL2/custom assets
tf2-forge maps validate maps/koth_forge_arena.py --check-assets

# Compile into a clean build/<name>/ folder (profiles: draft, fast, final)
tf2-forge maps build maps/koth_forge_arena.py --profile fast --check-assets

# Compile, install to tf/maps/, and launch or hot-reload TF2 via -hijack
tf2-forge play maps/koth_forge_arena.py --check-assets
tf2-forge play maps/forge_sandbox.py --bots 6 --difficulty normal
```

Starter references:
- [maps/forge_sandbox.py](maps/forge_sandbox.py) — minimal quick-run room
- [maps/koth_forge_arena.py](maps/koth_forge_arena.py) — full playable KOTH showcase (spawns, resupply lockers, visualizers, ramps, props, pickups, KOTH capture logic)
