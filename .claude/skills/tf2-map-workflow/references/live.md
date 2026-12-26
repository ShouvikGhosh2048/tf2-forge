# Local playtest procedure

Use only a trusted custom build. The probe launches TF2 through Steam or disconnects the current session and loads a LAN map. Use a dedicated local testing session with console logging (`-condebug`) and keep TF2 tasks sequential. Leave a user's active game alone. Never kill a process or copy files by hand into `tf/`.

## Observe a round

**A common wrong-room bug** occurs when a single-stage Payload map adds a `team_control_point_round` and leaves the initial groups unbound. The engine can reject every spawn and place both teams at the first slot. Either use the kit's single-stage setup without that entity, or bind the starting BLU and RED slots to its name through `round_bluespawn` and `round_redspawn`. Use capture I/O for later groups. Changing height or class flags did not fix this specific failure in controlled tests.

```powershell
$f = '.\.venv\Scripts\tf2-forge.exe'
$r = 'build/checks/<name>/final/latest.json'  # substitute your map
& $f maps smoke $r --mode round --timeout 240 --brief --json
```

Use `--mode spawns` for the quick first-room test. Round mode includes that test, shortens setup when possible, assists BLU on the cart and requests fresh respawns at each handoff. Allow more time on long tracks. The launcher installs a copy named for the BSP hash, uses temporary map config and VScript files, and leaves the test map installed. The report records the exact BSP hash. It uses a separate name so map-name-dependent scripts and nav files can differ.

Inspect `samples` by stage, team (2 RED, 3 BLU), class, position and expected group. Read the event sequence on failures. Missing samples, unexpected rooms, no caps or no reset are unresolved. Reproduce with a real player. Check class restrictions, spawn heights, player clearance, room grouping, team filters, point ownership and actual enabled state before changing any rule. The probe observes a sample of slots. It cannot prove every spawn works.

After disconnecting, use `& $f maps clean-probe <smoke-report.json> --json` to remove a temporary test copy you no longer need. It checks the full BSP hash and preserves copies with a NAV or an active config. The original build and reports stay intact.

## Test the parts an assisted push cannot cover

Run `& $f maps smoke $r --mode bots --timeout 240 --brief --json` for an unassisted opening. It checks initial rooms, verifies or generates navigation on the hash-named copy with bots removed, then observes four AI bots per side for 40 seconds after shortening setup. Read `play` for bots seen outside the rooms, closest observed distance to A and cart displacement. Check the timestamped BOT and CART events in the full report before drawing conclusions. Players can respawn between samples. Leaving spawn alone says little about defence.

With a custom installed map, use `maps nav <name> --launch --force --json` after geometry changes. Verify generation and reload before using `play <name> --bots 12 --json`. A script can be compiled and installed via `maps build <script> --profile final --check-assets --install --json`. A new compile is a new artifact. Compare hashes before carrying evidence over.

Observe an unassisted opening and a fallback. Does RED leave spawn, find the intended hold and face the first push? Can both teams leave through every intended door, resupply and return? Can the enemy enter? Check blocking, rollback, overtime, death pits, riders on bends and the reset. Take the long approach at player height looking for pop-in, flickering seams, unreadable signs and exposure changes. A scripted ride, an offline render and a human playtest each answer different questions. Label them separately.
