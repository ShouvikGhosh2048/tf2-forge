# One author, one build, several kinds of evidence

Start with [the solo workflow](../.agents/skills/tf2-map-workflow/SKILL.md) and [Payload design](../.agents/skills/tf2-payload-maps/SKILL.md). The [README](../README.md#make-a-map-with-one-agent) has a ready-to-use brief. No second agent or scoring pass is required.

## What the author decides

A map can pass a scripted cart ride while both teams spawn together. Two routes can exist yet expose the same side of a defender. Counting props, height changes or branches rewards the easiest way of increasing the count. The author must stand where each choice happens and explain why someone would take it.

1. **Study the problem.** Find the moment a shipped fight reveals the hold. Turn around and look from there. Where can a flanker get the defender to turn? Borrow the relationship and invent a different place.
2. **Design in section.** Choose a landmark people fight in. Mark the cart, eye heights, cover, openings, high ground, fallback and the state after capture. Check that two holds ask different questions. Decide these before reading an example map.
3. **Build the route and rough volumes.** Use [kit parts](map-kit.md) for pieces that should agree exactly. Keep the defining shape in the map's own code. Test the riskiest fight before detailing the rest.
4. **Critique the weakest ordinary view.** Fix one thing that changes how the fight reads or plays. Predict what will become visible, move or resize the structure, and revisit the same camera. Compare a lit build to the reference. Detail only after that change works.
5. **Hand over the evidence.** Give the exact build, observed results and a question a person could settle by playing. A missing test stays open.

## Use the cheapest check that answers the question

Run `tf2-forge` in an environment installed with `python -m pip install -e ".[studio]"`. Use `--brief --json` for a small response with a path to the full report. All checks and reviews below run offline.

| What changed | Command | Inspect |
| --- | --- | --- |
| Materials, models or an assembly | `maps check <map.py> --profile source` | Missing assets, coincident faces, buried or floating objects, brush and prop intersections. Look at the subject, nearby piece and position. |
| Track, entities or handoffs | `maps check <map.py>` | Draft compile, leaks, watcher links, cart clearance, initial and later spawn groups. |
| Terrain, collision, gates or routes | `maps check <map.py> --deep` | More detailed mesh tests, each checkpoint's reachable routes per team, stranded spawns, jump-only escapes, pickups and possible traps. |
| Light, silhouettes or occlusion | `maps check <map.py> --profile fast` followed by `maps review <check.json> --preset all` | Fast lighting, visibility and player-eye views. Add `--deep` to the check if the layout changed. |
| A local reference | `maps review pl_badwater --preset custom --at 21 27 61` | Positions by distance along the track. Add explicit cameras off the rail for the important crossfire. |
| A reported defect | `maps review <check.json> --preset custom --near X Y Z` | Two inspection angles where space permits. For a failed source check use the coordinates in the map source or in a corresponding existing BSP. |
| A revision | `maps review <new-check.json> --replay <previous-review.json> --after 1` | The same positions and angles, here after A. Omit `--after` for the initial state. |
| A playtest candidate | `maps finish <map.py>` | Fresh full compile, deep checks, diagnostics and lighting logs. Review this result and use its report for live tests. |

Use one profile per edit. A source change that emits the same VMF may reuse its compile. An unchanged check can also reuse analysis. Checks verify build and log digests before reuse. Use `--fresh` to investigate changed local assets or tool behavior. `maps finish` always rebuilds. A failed latest attempt does not fall back to an earlier success.

Checks and reviews write separate directories below `build/checks` and `build/reviews`. Use the exact report for a handoff. `latest.json` is a convenience pointer that changes as you work. An existing `.bsp` can be checked directly, but lacks the original source checks and compiler logs.

## Which results need human judgment

- Mesh intersection is evidence to inspect. A timber joint can intentionally penetrate a beam. Collision shapes can differ from visible triangles. Read model coverage and fallback counts in `stats.geometry`.
- The walk graph samples a 48 HU wide player on a 16 HU grid. It considers steps, crouch jumps, drops, team barriers and simulated stage changes. It can miss narrow paths, timed doors, unusual filters, class-specific moves and scripted behavior. Inspect times as comparisons between routes, never as a balance score.
- The viewer uses local assets and BSP lighting. Verify animated models, effects, exposure, visibility changes and flicker in TF2. Use an unlit draft for spatial decisions only.
- The strongest support is for single-stage Payload. The geometry and review tools also work with other modes. Complex round switching needs direct in-game verification.

## Check a defender's sightlines

Five trial maps passed the error checks. One still had four possible trap warnings. On another, a defender could see the entrance and the cart stop by turning in place. A clean geometry report cannot tell you whether a position controls too much of the fight.

Place two cameras at the **same** eye coordinates. Aim one at the entrance and one at the point. In [Quarry](../maps/pl_forge_quarry.py), these views look from the north catwalk toward the ramp and the pit after A.

```powershell
$f = '.\.venv\Scripts\tf2-forge.exe'
& $f maps check maps/pl_forge_quarry.py --profile fast --deep --brief --json
& $f maps review build/checks/pl_forge_quarry/fast/latest.json --preset custom --after 1 --view 896 724 228 11 -154 --view 896 724 228 5 -55 --json
```

Open the sheet. Notice where the railing and concrete barrier cut into the view of the ramp. Repeat from another hold. If a defender can watch both targets, move cover to break one line, then replay the cameras. If both views face a wall, find a position a defender would actually use.

## Check the starting rooms in TF2

A separate spawn investigation used test copies of an existing single-stage map. TF2 placed both teams at exactly the same BLU slot and logged that it could find no valid spawns. Raising the starts or clearing their class flags left the failure intact. Removing the named round fixed it. Keeping that round and binding just the initial groups to it also fixed it, at their original height. The source and BSP audits now check for this setup. Other round systems can use different activation rules.

See [live testing](../.agents/skills/tf2-map-workflow/references/live.md) for the scoped in-game procedure. It takes over a local session. Test initial team selection first, assist the round to exercise captures and reset, and separately watch a short bot opening with verified navigation. Inspect the traces under `build/smoke`. A person should still check resupply, whether RED can see and defend the intended hold, alternative exits, blocking, rollback, overtime and the experience of losing a point.
