# TF2 Forge

Unified creator toolkit and sandbox for **Team Fortress 2**. See [ideas.md](ideas.md) for the roadmap and status tracker.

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
tf2-forge assets search "models/props_spytech/*.mdl"

# Browse virtual directories
tf2-forge assets tree models
tf2-forge assets tree materials/concrete --kind material

# Inspect metadata (.mdl Hammer-unit bounding box, .vtf resolution/format, .vmt shader/params)
tf2-forge assets info models/props_2fort/miningcrate001.mdl
tf2-forge assets info concrete/concretewall001a

# Verify asset paths exist (exits non-zero if any are missing)
tf2-forge assets check models/props_2fort/miningcrate001.mdl concrete/concretewall001a tools/toolsnodraw

# Extract assets directly from VPKs
tf2-forge assets extract models/props_2fort/miningcrate001.mdl -o ./extracted
```
