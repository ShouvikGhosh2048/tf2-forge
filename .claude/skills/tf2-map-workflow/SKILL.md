---
name: tf2-map-workflow
description: >-
  Use for creating, editing, debugging, visually reviewing, compiling or testing
  Team Fortress 2 maps in TF2 Forge. One author can go from a brief to a
  verified build. For Payload design also read tf2-payload-maps.
---

# Make a map in TF2 Forge

Work as one author. Use the tools below for repeatable measurements. Decide what should change by looking from both teams' positions. Stop at the level the user asked for.

## Start with the fight

For Payload, read [tf2-payload-maps](../tf2-payload-maps/SKILL.md) first. For a new map, render and open one relevant shipped **fight** before you sketch, then choose an original site and work out each fight in section. Keep the key coordinates, intended changes after capture and eye positions with the source. For a repair, start at the reported location and preserve that view.

From the repository root in PowerShell, use the existing environment. If missing, run `python -m venv .venv` and `.\.venv\Scripts\python.exe -m pip install -e ".[studio]"`. The base CLI works without the extras. Review uses an OpenGL context.

```powershell
$f = '.\.venv\Scripts\tf2-forge.exe'
& $f env --json
& $f maps review pl_badwater --preset custom --at 21 27 61 --json  # swap in the fight you need
& $f assets sheet material concrete --out build/concrete.jpg --json
& $f assets sheet model mining --out build/mining.jpg --json
```

The JSON only lists paths. Open the images themselves. The shipped views teach layout and framing, which asset sheets and `from-map` palettes cannot. Compare actual terrain, roof and wall swatches before picking a palette. A name like rockwall006 tells you little about its colour or scale. Use `assets search --kind skybox` to list complete skies, then `assets from-map pl_upward --json`, `assets search` and `assets info` to confirm paths, dimensions and variants. A packed resource in another BSP may be absent from your mounts.

Give stock about three minutes per object. Kitbash next. Make or import a mesh only when the shape carries the site or a fight and stock cannot say it. State its height in HU, give it simple collision and look at it beside a player before placing a second. See [custom content](../../../docs/map-kit.md#custom-content).

## Build the whole playable shape early

Settle the route, spawn walks, main silhouettes, the view where the cart stops and what each main hold can see from your own sketch first. Then build with [the kit](../../../docs/map-kit.md), which covers construction, spawn rooms and stage handoffs. Take its call patterns, not its example dimensions or layout.

Write `maps/<name>.py` with `def build() -> VMFMap:` and no import side effects. Large areas can live in sibling `<name>_parts/` modules imported with `from .<name>_parts import yard`. Use meaningful brush labels. Keep world brushes around the playable space. Cut openings and place frames from the same table. Use the stage helpers for distinct team rooms. Give a mover a visible destination and a route that changes with it. Always include `builder.add_tonemap_controller()`. Its defaults match shipped maps.

```powershell
$name = 'pl_yourmap'  # your script's name
$map = "maps/$name.py"
& $f maps check $map --profile source --brief --json
& $f maps check $map --brief --json
& $f maps check $map --profile fast --deep --brief --json
```

Choose **one** check per edit. Source tests geometry and assets without compiling. Default draft adds VBSP, cart and spawn checks. Fast adds visibility and light. Add `--deep` after changing collision, terrain, handoffs or routes for finer geometry and sampled walk graphs. Unchanged drafts and fast builds can reuse their BSP. Use `--fresh` to force a compile.

Read the first error, its position and implicated subjects. Fix the source of repeated errors in the shared construction. Open the full `report` for grouped examples, logs, assumptions and `stats.compiled.stages`. `ok: true` means nothing on the error list fired. It does not clear the warnings or judge a walk, flank or view.

**Read the walk times on the first draft that has rooms.** They run to the point at a fixed speed. Work out the path from RED's door to the actual hold yourself, compare it with how far the cart moves in that time, and move rooms before detailing around them. If you meant the cart to roll back on a grade, check that the report counts rollback nodes. Treat mesh contact, skewed times and inaccessible cells as leads and inspect them in context.

**A possible softlock is open until you have looked.** Render its `pos` with `--near`, find how a player gets in, then name what lets them out or kills them. Ground below the route and gaps beside stairs are where players really fall. Add a way out, a kill or a clip, or report it as an open defect. Never call it harmless because the check passed.

A model can be visible and have no collision. **Clip the edge of the world, not the top of the fight.** Roofs inside the playable space stay open. Clip only a spot that leaves the map, sees over the skybox or traps a player, and shape the clip to that spot. Test the return route after adding one.

## Look before polishing

```powershell
$r = "build/checks/$name/fast/latest.json"  # or use the exact report path
& $f maps review $r --preset all --json
& $f maps review $r --preset custom --at 25 60 80 96 --json  # percent along the rail
& $f maps review $r --preset custom --view -560 -64 68 0 15 --after 1 --json
& $f maps review $r --preset custom --near -256 0 48 --json  # use a finding's pos
```

Open the sheets and route plan. Start with the rail views, since they show what most players see. Choose percentages around each contact, last bend and finish, and always include the last few percent and the CP contact view with level eyes. Views you aim yourself flatter the map, so aim them to catch it out: stand in the strongest hold and turn toward the main way in, then the objective, then the other entrances. Check the flank exit and the same space after capture. Route cameras can be inside geometry or the parked cart even when none is flagged. Move a few percent and render again, because a blocked frame tells you nothing. Use `--view X Y Z PITCH YAW` (Source angles, positive pitch down) or `--pins build/preview/<name>.notes.json` for the important exceptions. Repeat the same cameras after an edit with `--replay <old-review.json>`. Use `--after` to select the state again. Open your shipped sheet beside them. If the finish is blank, one hold sees everything or a yard is empty, change the structure before adding detail.

## Verify the candidate

For a finished build run `& $f maps finish $map --brief --json` once the layout works. This makes a fresh full compile with deep checks. Review its exact report and keep the report and BSP together.

**Every edit makes older pictures wrong.** After the last build, replay the important cameras against that report, custom views included, and open them again. Hand over only sheets whose `bsp_sha256` in `review.json` matches the finished report. An older sheet may show a wall, light or door that no longer exists.

Final lighting, runtime visibility, animated models, real spawn selection and balance still need eyes in TF2.

Stop offline by default. Go live when the user asks. Offer it when a change touches spawns, doors, capture wiring, movers or bot routes, because only the game settles those. `maps smoke` asks whether the round runs. `play` hands the map to a person. Both take over the local TF2 session, so follow the [local playtest procedure](references/live.md). Report the built artifact, what you inspected, open defects or missing evidence and the most useful playtest question. Never assign a quality score.
