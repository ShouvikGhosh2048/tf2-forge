# Worked example: the roundhouse

One fight, point B of an imagined mountain rail depot. It has been checked on paper, never built or played. Read it for how each number earns its place. Choose a different form for your own map.

## Choosing it

Three forms for the same brief, "RED repairs something it should not in a rail depot":

1. **Two long sheds with a street between.** Easy to build. The view down the street needs constant blocking.
2. **A viaduct with workshops in its arches.** Strong height. The cart fight becomes one narrow deck.
3. **A horseshoe engine shed around a turntable pit.** Curved walls limit views inside, the pit is a low route, and the turntable is a bridge that has a reason to move.

Take the third. Its cost is a wide open middle, so the cart will run around the rim, never across.

**Removal test:** without the shed and pit there is no hold, low route, cover or crossing. The shape is the fight.

## Site numbers

The turntable pivot is the origin. Bearings run anticlockwise from east, so 90 is north. Yard level is z 0.

| Part | Dimensions |
| --- | --- |
| Pit | Radius 320, floor z -128 |
| Rail | From the west along y -512, then an arc of radius 512 from bearing 270 to 360, then north along x 512 |
| Point B | Bearing 325 on the arc, about (419, -294) |
| Shed | Bearings 75 to 183, inner radius 704, outer 1152. Six stalls of 18 degrees |
| Stall doors | 160 wide, 192 high, leaving piers about 60 wide |
| Rear aisle | Inside the shed, radius 1008 to 1152, joining all stalls |
| Turntable deck | 618 long, 128 wide, top z 0, underside z -16. Parked at bearings 25 and 205 |
| Coaling tower | Over the rail, x -1280 to -1088, y -672 to -352. Upper floor z 224, stair on the west side |
| Coal stage | Solid bank west of the shed that pushes the outside path to about x -1650 |
| Team rooms | BLU's exit at (-2816, -640), RED's at (1000, 1500) |

```python
from math import cos, radians, sin

def polar(radius, bearing):
    return radius * cos(radians(bearing)), radius * sin(radians(bearing))

POINT_B = (*polar(512, 325), 0)
STALLS = {n: 84 + 18 * (n - 1) for n in range(1, 7)}   # centre bearings
RED_HOLD = (*polar(672, STALLS[2]), 0)                 # (-140, 657)
BACK_DOOR = (*polar(1152, STALLS[5]), 0)               # (-1052, 469)
```

Walls, trim, lamps, clips and review cameras all read these values. Moving a stall moves everything in it.

## The section

Cut along bearing 138, through stall 4. The engine is parked with its nose out of the door.

```text
  z 288                                             ___________________
                                                    |  engine bay      |
  z 176                                             |                  |_______
                                               [ engine nose ]            aisle |
                                               [=============]                  |
    z 0 ________            __________________________________         _________|
        turntable           |   apron slab, 16 thick              /
           pit                    trench                        /     stair up
 z -128 ____________________________________________________
 radius 0                   320               624   704   816  858    1008    1152
```

The inspection trench is an ordinary part of an engine shed. Here it also carries BLU from the pit, under the engine, to the aisle behind RED. It is 96 wide. The engine covers radius 624 to 858, and the stair climbs from 816 to 1008, which leaves about 100 of headroom at the engine's tail.

## The fight sheet

**Question:** will you leave the cart to break the shed, or push around the rim under its guns?

- **Reveal.** BLU leaves the tower at x -1088 and sees the pit, the shed doors and point B about 1,520 away. The west end of the shed still hides stall 3. The doors open to view one by one as the cart moves east.
- **RED hold.** The apron outside stall 2. It sees the tower exit and B, which are 68 degrees apart. B is about 1,100 away, the limit of a sentry's reach, so a nest here cannot hold the point alone. Stall 1 is closer to B, at about 1,020, but further from the shed's back route.
- **What RED cannot see.** The near half of the pit is below its view. The far half shows only heads. The aisle is behind it.
- **Cart push.** The rim runs 192 from the pit edge, so a pusher can always drop into the pit. That saves them from the shed and takes them off the cart.
- **Tower.** Its south window sees stall 2. Its north window sees the point but the shed's corner blocks stall 2. Two windows, two jobs.
- **Fixed flank.** Around the coal stage to the back door at stall 5, then along the curved aisle. About 3,480 HU from BLU's room to the back of stall 3, against 3,310 to B along the rail. It makes RED at stall 2 turn about 155 degrees. The cost is leaving the cart and meeting RED in a 144-wide aisle.
- **Low flank.** Through a culvert at bearing 195, across the pit and up the trench. About 3,640 HU to the top of the stair. Quiet, but it has one exit and an Engineer can wait at the top.
- **RED's answer.** The aisle has an east door too, about 1,770 HU from RED's room to the hold. The curve limits any view along the aisle to about 1,100. RED can stop either flank but not watch both and the cart from one spot.
- **Clock.** At 300 HU/s BLU walks about 11 seconds to B and RED about 6.
- **Rewards.** Medium health and ammo in the aisle between stalls 3 and 4, where the two flanks meet. Small health in the pit beside the pivot. Nothing on the apron, which is already the strongest place to stand.
- **Regroup.** BLU behind the tower legs. RED through the east door toward the next leg.

## What the capture changes

The turntable swings 59 degrees at 16 degrees a second, just under four seconds.

| | Before | After |
| --- | --- | --- |
| Deck | Joins the west rim to the rim just north of B | Joins the south rim to stall 1 |
| BLU | A short, exposed dash onto the point's flank | A straight run through the shed to a newly opened rear door |
| RED | A quick way back across to the west | Loses that crossing and must defend the shed's back door |

The new way is roughly 500 HU shorter than going round the east end, and it exits beside the next leg instead of on the rail. The road round the east end always stays open, so a stuck deck cannot stop the round. The pit has two exits at all times.

This is why the turntable is worth building. The same ground now needs a different plan.

## What was wrong first, and what moved

| First version | What it did | Change |
| --- | --- | --- |
| BLU's shed door at the west end, bearing 183 | The flank was about 3,030 HU, shorter and safer than the cart way. Everyone would use it | Moved the door to the rear wall at stall 5 and added the coal stage. The flank is now about 450 longer |
| Culvert stair topped out at radius 896 | Its head was only just hidden from stall 2, by a few units | Moved to 960, so the shed corner covers it clearly |
| Trench stair 256 long, starting at radius 752 | A player would hit the engine overhead | Shortened to 192 and started at 816 |
| Six identical open stalls | No stall had a name and RED could shoot from any of them | See below |

Stalls after the fix, east to west: a cleared bay with the locked rear door, the workshop RED holds from, a bay blocked by a half-stripped boiler, the engine over the trench, the back-door bay, and a shuttered store. Players can now say "engine" or "boiler".

## Building it believably

- Doors face the pit because engines roll straight in from the turntable. Every stall has rails, even the empty ones. The apron rails point at the pivot.
- Load runs from roof to truss to the piers between doors. Piers get a stone base to z 40 and an iron corner guard to z 72, where engines would scrape them.
- The front of the shed is tall for smoke. The rear aisle drops to z 176. Clerestory windows fill the step between them and light the engine from behind. That step is also the skyline.
- The stock switch engine `models/props_forest/train_engine_01.mdl` measures about 234 by 128 by 161, so it fits the door with 16 to spare on each side. Check its facing and collision before trusting it over a trench.
- Work groups: boiler stand, tool bench and lamp at stall 2. Sand bin, hose and drain at the tower. The apron stays clear, because nothing can be left on live rails.
- Palette: soot-dark brick, pale stone base, green-grey timber doors, rust roof. Yellow appears only on the turntable, so the part that moves is the part you notice.
- Low sun from the west-southwest lights the doors of stalls 1 to 3, leaves the western stalls in shade and throws the tower's shadow over the approach. Inside is cooler and darker. A window and a work lamp behind stall 2 turn its defenders into silhouettes.

## If the first render disappoints

| Criticism | Change to try | Expected view |
| --- | --- | --- |
| "The shed is just a curved wall" | Raise stall 4's roof by 48 and hang its smoke hood over the engine nose, which already stands 80 past the doors. Drop the eave over the shuttered store by 32 | A broken roofline and one obvious feature from the tower exit |
| "The pit looks empty" | Do not add crates. Give the pivot a stone pier, a ring rail and a wet drain toward the culvert | The eye goes from pivot to culvert, which is the route |
| "RED never leaves stall 2" | Move the workshop's back wall opening 64 toward stall 3 | The aisle flank gets its shot before RED hears the last corner |
| "Nobody uses the new deck" | Check the next hold first. If RED still sees the rear door, turn that hold away by moving its cover | The door comes out beside RED, not in front |

Each edit names a place, a size and a visible result. If the result does not appear from the same camera, take the edit out.
