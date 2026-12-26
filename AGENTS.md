# TF2 Forge — Agent Guidelines

`tf2-forge` provides a standard-library core and optional mapmaking tools. For map work start at [tf2-map-workflow](.agents/skills/tf2-map-workflow/SKILL.md). For Payload also read [tf2-payload-maps](.agents/skills/tf2-payload-maps/SKILL.md). A single author owns design, construction, review and testing.

## First Commands

```powershell
# Setup (if `.venv` does not exist yet)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[studio]"

# Verify TF2 install & compiler toolchain
.\.venv\Scripts\tf2-forge.exe env --json

# Run tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Check a lit candidate and inspect player-eye views
.\.venv\Scripts\tf2-forge.exe maps check maps/pl_forge_quarry.py --profile fast --deep --brief --json
.\.venv\Scripts\tf2-forge.exe maps review build/checks/pl_forge_quarry/fast/latest.json --json
```

## Map Authoring Contract

- Put map scripts in `maps/<map_name>.py` exposing a single explicit entry point: `def build() -> VMFMap:`. Importing a map script must have no side effects (never compile, install, or launch on import).
- Coordinates are Hammer Units (HU), right-handed Z-up (`+X` East, `+Y` North, `+Z` Up). Player height is ~82 HU; width is 48 HU.
- Always seal playable bounds with world brushes (`builder.add_skybox_shell(...)`). Brush entities, triggers, and props do **not** seal a map against the void.
- Verify material, skybox and model paths with `tf2-forge assets search` and `tf2-forge assets check`. Treat `assets from-map` as a palette reference. Assets packed into another BSP may be unavailable to your map.
- For construction, see [the kit](docs/map-kit.md) and [Quarry](maps/pl_forge_quarry.py). For design study relevant shipped fights with `maps review`. Treat old scripts as optional implementation references.
- Always prefer `--json` on CLI commands for structured diagnostics, leak pointfile coordinates, and raw log paths.

## Ways to Hurt Yourself

1. **Never overwrite stock Valve maps** or edit files inside `Team Fortress 2/tf/` manually. Use Forge's build, play and live testing commands for custom maps. `maps smoke` takes over a local session and installs a hash-named test copy.
2. **Never kill TF2 processes.** Use `tf2-forge play` which sends official Source `-hijack` commands (`+disconnect` → safe atomic `.bsp` replace → `+map`).
3. **Never trust stale build artifacts.** `maps build` wipes `build/<map_name>/` before every run; never copy a `.bsp` from a failed build.
4. **Never claim a map is playable from compile success alone.** Use `maps check` for geometry, assets and compiled behavior, then inspect the views. Verify actual spawns, capture clocks, resupply and reload in TF2.

## Where Things Live

| Area | Path |
|---|---|
| Asset & VPK explorer (`#1`) | `src/tf2_forge/vpk.py`, `src/tf2_forge/assets.py`, `src/tf2_forge/bsp.py` |
| VMF primitives & `MapBuilder` (`#2`) | `src/tf2_forge/maps/vmf.py`, `src/tf2_forge/maps/builder.py` |
| Validation & compiler (`#2`) | `src/tf2_forge/maps/validate.py`, `src/tf2_forge/maps/compiler.py` |
| Construction kit and mechanics example | `src/tf2_forge/maps/kit.py`, `maps/pl_forge_quarry.py` |
| Geometry, compiled checks and evidence | `src/tf2_forge/audit/` |
| Offline scene, review and walk graph | `src/tf2_forge/studio/` |
| Local spawn and round probe | `src/tf2_forge/server/smoke.py`, `src/tf2_forge/server/probe.nut` |
| TF2 launcher & `-hijack` reload (`#4`) | `src/tf2_forge/server/launcher.py` |
| Source RCON, `.nav` state machine & SteamCMD DS (`#4`) | `src/tf2_forge/server/rcon.py`, `src/tf2_forge/server/nav.py`, `src/tf2_forge/server/dedicated.py` |
| Camera screenshots & flythrough video | `src/tf2_forge/server/capture.py` |
| 2D/3D Web Map & Nav-Mesh Previewer (`#12`) | `src/tf2_forge/preview/` |
| CLI entry point | `src/tf2_forge/cli.py` |
| Starter map references | `maps/forge_sandbox.py`, `maps/koth_forge_arena.py`, `maps/pl_frontier_odyssey.py` |
| Map authoring runbook skill | `.agents/skills/tf2-map-workflow/SKILL.md` |
| Payload map design skill | `.agents/skills/tf2-payload-maps/SKILL.md` |
| Pre-merge review skill | `.agents/skills/sol-loop/SKILL.md` |
| Web / UI design skill | `.agents/skills/frontend-design/SKILL.md` |
| Commit attribution skill | `.agents/skills/agent-commit-attribution/SKILL.md` |

## Commit Attribution Rule (`agent-commit-attribution`)

- Whenever committing changes, follow `.agents/skills/agent-commit-attribution/SKILL.md` / `.claude/skills/agent-commit-attribution/SKILL.md` and append a GitHub `Co-authored-by: <Model Name> <<email>>` trailer (preceded by a blank line) at the bottom of the commit message so your model/agent name shows up on GitHub (e.g., `Co-authored-by: Gemini 4 Neon <gemini-4-neon@google.com>`).

## Pre-Merge Review Rule (`sol-loop` with GPT-6.1 Sol)

- Before merging any code changes (or committing/pushing a feature branch when asked to finalize), run the **`sol-loop`** skill (`.agents/skills/sol-loop/SKILL.md` / `.claude/skills/sol-loop/SKILL.md`) so changes are reviewed by **GPT-6.1 Sol** (`codex` / `gpt-6.1-sol`) via `delegate_task` (`role: "review"`).
- Do not merge until `sol-loop` reaches `VERDICT: APPROVE` with no open `blocker` or `should` findings (or escalate to the user if stuck/out of rounds).
- Skip `sol-loop` only for trivial docs/comment/formatting-only edits or if the user explicitly opts out.
