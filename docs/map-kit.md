# TF2 Forge Map Authoring Kit (`tf2_forge.maps.kit`)

[The kit](../src/tf2_forge/maps/kit.py) extends `MapBuilder` with helpers for openings, stairs, decks, prop placement, multi-exit spawns and Payload stage changes. It uses only the Python standard library.

Use [Quarry](../maps/pl_forge_quarry.py) to look up mechanics once you have your own plan. It demonstrates a moving gate, a recessed pit, an elevated flank and two teams changing spawn rooms. Its distances are deliberately compressed for fast tests.

---

## 1. Geometry & Construction Helpers

### Single-Table Cutouts (`Opening`, `add_wall_cutouts`, `add_shell`)
Define doorways, windows, and cutaways once in a single `Opening` list. Both the carved masonry walls and matching `func_detail` frames/lintels/sills/glass are generated from that same table:

```python
from tf2_forge.maps.kit import Opening, add_shell

openings = [
    Opening("w", a0=-192, a1=-32, z0=0, z1=144, label="west_door"),
    Opening.centered("s", center=224, width=160, z0=0, z1=144, label="south_door"),
    Opening("n", a0=80, a1=416, z0=160, z1=288, label="upper_cutaway"),
]
add_shell(
    m,
    mins=(0, -448, 0),
    maxs=(512, 192, 320),
    wall_thickness=16.0,
    openings=openings,
    wall_material="CONCRETE/CONCRETEWALL011",
    frame_material="METAL/IBEAM001",
    label="crusher_house",
)
```

For carving floor pits, stairwells, or arbitrary slabs, use the low-level CSG helpers:
- `abox(mins, maxs, material, *, face_materials=...) -> ABox`
- `carve_boxes(boxes, holes) -> list[ABox]` (each hole is `(x0, y0, z0, x1, y1, z1[, cut_material])`)
- `emit_boxes(builder, aboxes, *, detail=False) -> list[Brush]`

### Structural Architecture
- **`add_stairs(builder, mins, maxs, *, ascend_toward, solid=True, include_clip=True, rails="", ...)`** — Builds step brushes (`func_detail`), optional open steel stringers (`solid=False`), sloped side railings (`rails="l"`, `"r"`, `"lr"`), and an automatic smooth `TOOLS/TOOLSPLAYERCLIP` ramp tangent to every step nosing.
- **`add_deck(builder, x0, y0, x1, y1, z, *, thickness=8, skirt=10, joist_spacing=None, rails="", ...)`** — Elevated walkable surface whose exact top face is `z`, with optional edge skirt, cross joists, and perimeter railings (`rails` subset of `"nsew"`).
- **`make_prism` / `add_prism(builder, poly_2d, a0, a1, *, axis="z", ...)`** — Extrudes any convex 2D polygon along `"x"`, `"y"`, or `"z"` (rejects concave/degenerate polygons immediately).
- **`make_beam` / `add_beam(builder, p0, p1, width, height, material, ...)`** — Oriented 3D structural bar between arbitrary points (truss diagonals, roof ties, braces).
- **`add_gable_roof(...)`**, **`add_railing(...)`**, **`add_detail(builder, brushes)`**, **`add_playerclip(builder, mins, maxs)`**.
- `m.add_fog(origin=(0, 0, 256), color=(156, 176, 202), start=900, end=5200, density=0.52)` adds distance fog without an artificial far clipping plane.

### Ground & Contact Placement
- **`floor_height_at(builder, x, y, *, below_z=1e9, include_detail=True) -> float | None`** — Exact vertical ray intersection against existing solid world, `func_detail`, and sculpted displacement terrain (ignoring flat displacement base faces and `TOOLS/*`).
- **`place_on_ground(builder, x, y, *, below_z=1e9, z_offset=0.0, fallback_z=None) -> Vec3`**
- **`place_prop_on_ground(builder, model, x, y, ...)`** / **`place_pickup_on_ground(builder, kind, x, y, ...)`**

### Readable Track Planning (`TrackPlan`)
Build cardinal or smoothly curved track polylines with named checkpoint marks instead of fragile index math. Use `.arc(radius, degrees, dz=0)` for wide hillside sweeps or rounded building bends (chords <= 64 HU, joint angles < 23° so sharp-corner fillets leave them alone):

```python
track = (
    TrackPlan((-960, -640, 0), heading=0.0)
    .straight(704)
    .arc(384, 90, dz=64)
    .straight(448).mark("Crusher Bend")
    .turn_right(90)
    .straight(448, dz=128)
    .straight(448).mark("Quarry Pit")
)
path_points, checkpoints = track.to_payload_args()
payload = m.add_payload_system(path_points, checkpoints, cart_style="bomb", setup_length=60)
```

### Sculpted Terrain & Forests (`tf2_forge.maps.terrain`)
- **`Heightfield(x0, y0, x1, y1, *, height_fn, step=32.0, base_z=-512.0)`** — Evaluates `height_fn` on a regular lattice, exposes exact triangle-matched `height(x, y)` / `slope(x, y)` / `min_around(x, y, radius)`, emits sewn displacement tiles via `emit(builder, ...)`, and merges an explicit out-of-bounds mask into minimal playerclips via `emit_clips(builder, oob_mask)`.
- **`scatter_forest(builder, bounds, mask, height_fn, *, models=..., spacing=180.0, seed=42)`** — Deterministically scatters foliage props with track/route clearance.

### Custom content
Declare custom materials, 6-face skyboxes, and `.obj` / `.glb` / `.gltf` / procedural `.mdl` props directly on `MapBuilder`. Declarations are pure data during `build()`; `maps build`, `maps check`, and `maps finish` compile them with `vtex.exe` and `studiomdl.exe` into an isolated build-local game directory (leaving `tf/` untouched), overlay them onto validation and audits, and pack them into the `.bsp` with `bspzip.exe`:

```python
mat = m.custom_material("snow_plank", image="art/plank.png", namespace="pl_mymap")
m.custom_skybox("sky_mymap_01", {"rt": ..., "lf": ..., "bk": ..., "ft": ..., "up": ..., "dn": ...})
mdl = m.custom_model(
    "balloon",
    "art/balloon.glb",          # .obj, .glb/.gltf, or MeshData
    height=640,                 # required target height in HU
    namespace="pl_mymap",
    collision="hull",           # "none" | "box" | "hull" | Path to collision mesh
)
m.add_prop(mdl, (2400, 704, 320))
```

Meshes are automatically scaled to `height` HU, glTF Y-up/V-flip converted, and pre-rotated -90° yaw so `+X` faces `+X` in TF2. Draco, sparse accessors, and skinned glTF meshes are rejected with a clear error.

---

## 2. Gameplay Helpers (Multi-Exit Spawns & Payload Handoffs)

### Multi-Exit Spawn Rooms (`add_multi_exit_spawn`)
Pass the **clear interior** in `mins` and `maxs`. The default 32 HU walls extend outward on both axes. The roof occupies `maxs[2]` to `maxs[2] + wall_thickness`. Start your gable above that. Floor slabs extend below `mins[2]`. Set `include_floor=False` on an existing surface. To change its material inside the room, cut the room footprint out of the floor with `carve_boxes` and insert a flush slab. Two coincident floor faces can flicker.

Unlike `MapBuilder.add_spawn_room` (single exit, spawn points clamped to exit doorway width), `add_multi_exit_spawn` provides:
- Team-aware default palettes and light tints (BLU cool metal/slate + cool light; RED warm wood + warm light) when materials or `light_color` are omitted.
- Multiple exits on any wall (`SpawnExit` with `kind="door"`, `"setup_gate"`, or `"open"`, plus `gate_style="auto"|"grate"|"solid"`, optional `one_way=True`, and glazed `windows`). Setup gates in `gate_style="auto"` use Valve's split see-through grate (`door_grate002_top` sliding up + `door_grate002_bottom` sliding down, staying open after setup) when the opening fits the ~128×160 HU model (width 116–132, height 152–168), and fall back to a solid `func_door` for other opening sizes.
- **Unclamped spaced spawn slots**: distributes `spawn_count` `info_player_teamspawn` entities across the full interior floor at `>= min_spawn_spacing` (default 64 HU), cleared from walls and resupply locker keepouts (raises `ValueError` if the room is too cramped).
- Per-exit `func_respawnroomvisualizer`, team-filtered `func_door` + `trigger_multiple` (non-touch-open `spawnflags=32`), exterior `func_nobuild`, `func_regenerate` + `prop_dynamic` resupply locker(s), and an interior `info_teleport_destination` for safe eviction handoffs.
- `include_floor=False` when placing a spawn directly atop an existing solid plateau.

### Moving Gates & Bridges (`add_moving_gate`)
Creates a scripted `func_door` (`wait=-1`, `spawnflags=32`, controlled purely by I/O) usable as an opening gate (`movedir="-90 0 0"`) or sliding bridge.

### Stage Assignment, Named Capture Hooks, Closures & Round Restarts (`configure_payload_stages`)
Pass the dict returned by `MapBuilder.add_payload_system` and an ordered list of `PayloadStage` objects:

```python
wiring = configure_payload_stages(
    m,
    payload,
    stages=[
        PayloadStage(blu_yard, red_quarry, blu_wave_time=3.0, red_wave_time=7.0),
        PayloadStage(blu_forward, red_pit, blu_wave_time=3.0, red_wave_time=8.0, on_enter_open=(flank_gate,)),
    ],
    hook_names=("A", "B"),
)
hook_on_capture(m, wiring, "A", "flank_gate_beacon", "ShowSprite")
hook_on_reset(m, wiring, "flank_gate_beacon", "HideSprite")
```

The helpers emit the following wiring. Verify timing and player interactions in TF2.
1. **Stage-0 reconciliation**: Sets exact `StartDisabled` values on all spawn rooms/doors/triggers (respecting `lock_during_setup=True` during setup).
2. **Setup gates** open when the timer set by `add_payload_system(setup_length=...)` finishes. With zero setup time they open on round reset. Use `lock_during_setup=True` to also hold ordinary door triggers until setup ends.
3. **Named capture hooks**: Creates a self-latching `logic_relay` per checkpoint (`pl_hook_a`, `pl_hook_b`, ...) wired from `pl_cp_k` (`OnCapTeam2`), accessible via `hook_on_capture`.
4. **Safe closures (no trapped players)**: When a room retires at a checkpoint, disables spawns and door triggers, closes & locks doors, fires a 1-second team-filtered `trigger_teleport` evicting any teammates still inside to the new active room's `info_teleport_destination`, then disables `func_respawnroom`, visualizers, and resupply.
5. **Round restarts** run `pl_round_reset_relay` on every `OnMultiNewRound`, including the first round. The relay restores spawn rooms, setup gates, wave times and team roles. For other scripted gates and toggles, it reverses the first change after a capture. A flank that opens at A and closes at B starts closed. Use `hook_on_reset` for additional actions.

---

## 3. Verifying & Testing

```powershell
# Run kit & map unit tests
.\.venv\Scripts\python.exe -m unittest tests/test_kit.py -v

# Compile and check the example, then render the same build without installing it
.\.venv\Scripts\tf2-forge.exe maps check maps/pl_forge_quarry.py --profile fast --deep --brief --json
.\.venv\Scripts\tf2-forge.exe maps review build/checks/pl_forge_quarry/fast/latest.json --json
```
