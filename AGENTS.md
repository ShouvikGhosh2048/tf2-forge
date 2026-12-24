# TF2 Forge — Agent Guidelines

`tf2-forge` is a zero-dependency Python toolkit and CLI for exploring Team Fortress 2 assets, authoring programmatic `.vmf` maps, compiling them to `.bsp`, and hot-reloading them in TF2.

## First Commands

```powershell
# Setup (if `.venv` does not exist yet)
python -m venv .venv
.\.venv\Scripts\pip.exe install -e .

# Verify TF2 install & compiler toolchain
.\.venv\Scripts\tf2-forge.exe env --json

# Run tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Build a map and verify structure, assets, and zero leaks
.\.venv\Scripts\tf2-forge.exe maps build maps/forge_sandbox.py --check-assets --json
```

## Map Authoring Contract

- Put map scripts in `maps/<map_name>.py` exposing a single explicit entry point: `def build() -> VMFMap:`. Importing a map script must have no side effects (never compile, install, or launch on import).
- Coordinates are Hammer Units (HU), right-handed Z-up (`+X` East, `+Y` North, `+Z` Up). Player height is ~82 HU; width is 48 HU.
- Always seal playable bounds with world brushes (`builder.add_skybox_shell(...)`). Brush entities, triggers, and props do **not** seal a map against the void.
- Never guess material, skybox, or model paths — verify them first with `tf2-forge assets search` / `tf2-forge assets check`, or pull a guaranteed-compatible Valve theme palette from any existing map with `tf2-forge assets from-map <map> --json`.
- Read [maps/forge_sandbox.py](maps/forge_sandbox.py) (minimal quick room), [maps/koth_forge_arena.py](maps/koth_forge_arena.py) (KOTH + spawns/resupply), and [maps/pl_frontier_odyssey.py](maps/pl_frontier_odyssey.py) (3-point Payload with Frontier's Lil' Chew Chew, climbs, viaduct, tunnel, and shared flipping mid spawn) as living references.
- Always prefer `--json` on CLI commands for structured diagnostics, leak pointfile coordinates, and raw log paths.

## Ways to Hurt Yourself

1. **Never overwrite stock Valve maps** or edit files inside `Team Fortress 2/tf/` manually. Only install custom maps via `maps build --install` or `tf2-forge play`.
2. **Never kill TF2 processes.** Use `tf2-forge play` which sends official Source `-hijack` commands (`+disconnect` → safe atomic `.bsp` replace → `+map`).
3. **Never trust stale build artifacts.** `maps build` wipes `build/<map_name>/` before every run; never copy a `.bsp` from a failed build.
4. **Never claim a map is playable from compile success alone.** Passing `maps build --check-assets` proves valid geometry, zero leaks, and catalog asset existence — gameplay behavior (spawns, capture clocks, resupply, reload) still requires in-TF2 verification.

## Where Things Live

| Area | Path |
|---|---|
| Asset & VPK explorer (`#1`) | `src/tf2_forge/vpk.py`, `src/tf2_forge/assets.py`, `src/tf2_forge/bsp.py` |
| VMF primitives & `MapBuilder` (`#2`) | `src/tf2_forge/maps/vmf.py`, `src/tf2_forge/maps/builder.py` |
| Validation & compiler (`#2`) | `src/tf2_forge/maps/validate.py`, `src/tf2_forge/maps/compiler.py` |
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
