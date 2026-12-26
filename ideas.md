# TF2 Forge — Ideas & Status Tracker

A unified sandbox and creator toolkit for experimenting with **Team Fortress 2** — starting with **base TF2** (maps, props, VScript, weapons, bots, hosting) and optionally expanding into **TF2 SDK (C++)** modding.

## Status Legend

- `[ ] Planned` — Backlog / not started
- `[-] Exploring` — Designing or prototyping
- `[~] In Progress` — Actively being built
- `[x] Done` — Working end-to-end

---

## Capability Roadmap (Sorted Easiest → Hardest)

### Tier 1 — Easy (Core Foundations & Pipelines)

| # | Idea | Scope | Status | Notes |
|---|---|---|---|---|
| 1 | **Asset & VPK Explorer / Catalog** | Base TF2 | `[x] Done` | Direct live reader over TF2/HL2/custom VPKs (`tf2-forge env` & `tf2-forge assets stats/search/tree/info/check/extract/from-map`), including `--shader` VMT filtering, `.mdl`/`.vtf`/`.vmt` metadata inspection, and LZMA `.bsp` map palette & Payload entity extraction. |
| 2 | **Programmatic Map Builder & 1-Click Compiler** | Base TF2 | `[x] Done` | Python `MapBuilder` + VMF serializer (boxes, wedges, spawn/resupply, Valve-spec KOTH, and articulated Frontier Lil' Chew Chew Payload + 90° curved rail prefabs), structural/spawn-in-solid + asset validation, clean-dir `vbsp`/`vvis`/`vrad` compiler (`draft`/`fast`/`final`), `.lin` leak diagnostics, and showcase maps (`koth_forge_arena`, `pl_frontier_odyssey`, `pl_pinecrest_sluice`). |
| 3 | **Custom Textures, Decals, Skyboxes & Sound Packs** | Base TF2 | `[~] In Progress` | Custom `.vtf`/`.vmt` materials & 6-face skyboxes via `vtex.exe` in isolated build-local game dir (`maps/content.py`) + automatic `bspzip.exe` packing (`maps/pack.py`). Decals & custom sound packs remain planned. |
| 4 | **Local Server Hosting & RCON Controller** | Base TF2 | `[x] Done` | Local TF2 launcher (`-applaunch 440`, windowed default, optional `-usercon` RCON), safe `-hijack` hot-reload, pure-Python Source RCON client & `status` parser (`server rcon`/`status`), SteamCMD TF2 Dedicated Server manager (`server install`/`start`/`stop`/`sync`), automated `.nav` generation state machine & binary header verifier (`maps nav`), 60 FPS capture/payload-run, and live player controller. |
| 5 | **Custom TF2 HUDs & Server Config Presets** | Base TF2 | `[ ] Planned` | Generate minimal HUDs (`.res`), training configs, and custom rulesets (low-gravity, MGE/1v1, instant respawn, class limits). |

---

### Tier 2 — Medium (Gameplay, Custom Content & Tooling)

| # | Idea | Scope | Status | Notes |
|---|---|---|---|---|
| 6 | **In-Map Scripting via TF2 VScript (Squirrel)** | Base TF2 | `[ ] Planned` | Embed `.nut` scripts for hazards, doors/elevators, traps, wave spawners, boss mechanics, custom HUD timers, and scripted events. |
| 7 | **Custom Weapons (VScript / SourceMod)** | Base TF2 | `[ ] Planned` | Modify weapon attributes (`AddAttribute`), custom projectiles, alt-fire abilities, and cooldowns in vanilla TF2 (VScript) or full weapon plugins via SourceMod. |
| 8 | **Tiered Bots (Multiple Intelligence Levels)** | Base TF2 | `[ ] Planned` | Built-in `tf_bot` (`easy`/`normal`/`hard`/`expert`) + `.nav` hints, MvM `.pop` custom robot templates/waves, and VScript custom bot/boss state machines. |
| 9 | **Custom 3D Objects / Props** | Base TF2 | `[x] Done` | Procedural `MeshData` + external `.obj`/`.glb`/`.gltf` mesh importer (`maps/content.py`) -> `.smd` + collision hull (`box`/`hull`/mesh) + `.qc` -> `studiomdl.exe` -> `.mdl`, automatically packed into `.bsp` via `bspzip.exe` (`maps/pack.py`) and overlaid onto validation/audits. |
| 10 | **Custom Gamemode Engine** | Base TF2 | `[ ] Planned` | Build custom VScript gamemodes: Zombie Survival, Boss Fight (VSH-style), Gun Game, Pyro Dodgeball, Tower Defense, Parkour/Jump Timer, Prop Hunt. |
| 11 | **Procedural / Seed-Based Map Generator** | Base TF2 | `[ ] Planned` | Generate balanced symmetrical Arena / KOTH / MGE / Jump maps from a seed or JSON blueprint and compile in one command. |
| 12 | **2D/3D Web Map & Nav-Mesh Previewer** | Tooling | `[x] Done` | Local WebGL Z-buffered 3D / Fly Cam (Pointer Lock, Scout speed) & 2D studio (`tf2-forge preview`) for `.py`, `.vmf`, and compiled `.bsp` maps (world faces, terrain displacements, `sprp` static props), full TF2 v16.2 `.nav` binary parser (disk + VPK) with bot snag flags, `.vvd`/`.dx90.vtx` 3D prop meshes, exact 3D surface-snapped picking & Ghost Pin placement, file-watch auto-reload, persistent Agent Pins (`build/preview/<map>.notes.json`), and standalone HTML export. |
| 13 | **Automated Map Playtesting & Demo Analytics** | Tooling | `[ ] Planned` | Run bot-vs-bot matches, parse live logs / `.dem` replays, and plot kill heatmaps, RED vs BLU win rates, choke-point stats, and weapon balance. |

---

### Tier 3 — Hard (C++ SDK, Advanced AI & Visual Polish)

| # | Idea | Scope | Status | Notes |
|---|---|---|---|---|
| 14 | **TF2 SDK C++ Modding & Modded Hosting** | TF2 SDK | `[ ] Planned` | Clone Source SDK 2013 MP (TF2 SDK), install MSVC + SDK Base, compile custom `client.dll`/`server.dll` for true native C++ weapons, classes, and game rules. |
| 15 | **Custom NextBot C++ AI / External AI Bots** | TF2 SDK / Bridge | `[ ] Planned` | Subclass `CTFBot`/`NextBot` in C++ or bridge server state to an external Python AI (behavior trees, tactical planner, LLM squad commander) for distinct skill tiers. |
| 16 | **High-Detail Artistic TF2 Maps** | Base TF2 / Hammer | `[ ] Planned` | Iterate on visual detailing, organic cliff displacements, Spytech/industrial prop dressing, and lighting polish using screenshots + Hammer refinement. |

---

### Tier 4 — Very Hard (Deep Engine / Art / ML Research)

| # | Idea | Scope | Status | Notes |
|---|---|---|---|---|
| 17 | **Custom Animated First-Person Weapon Viewmodels** | Base TF2 / SDK | `[ ] Planned` | Custom 3D weapon modeling, skeletal rigging, and draw/fire/reload animations (easier to start by kitbashing/reskinning existing viewmodels). |
| 18 | **Custom Source Engine Shaders (HLSL)** | TF2 SDK | `[ ] Planned` | Custom material/post-processing shaders compiled with `shadercompile.exe` and integrated into an SDK mod. |
| 19 | **Reinforcement Learning (RL) Bots via Self-Play** | TF2 SDK / ML | `[ ] Planned` | Train neural bot policies across headless/multi-instance TF2 rollouts. |
