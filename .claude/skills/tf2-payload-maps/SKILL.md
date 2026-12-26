---
name: tf2-payload-maps
description: >-
  Use when designing, upgrading, art-directing, or reviewing a Team Fortress 2
  Payload (`pl_*`) map in tf2-forge. Teaches how to choose one memorable site,
  design fights in plan and section, place spawns, routes, rewards and
  mechanics, build believable architecture and light, and turn visual criticism
  into dimensioned changes. Use tf2-map-workflow for commands and checks.
---

# Designing a Payload map

Design a place, then the fights only that place can hold. After one round a player should be able to sketch it, name a flank they chose and say how the other team answers it.

You own every decision here. Numbers describe player bodies or give a starting size. None is a target, and a passing check says nothing about whether a space is good.

**Work in this order:** site, three proof lines, whole-route greybox, fights, construction, light. The three proof lines in section 2 are the cheapest things to fix early and the hardest to fix late. For a small job or a repair, use only the sections it touches, then section 8.

References, opened only when needed:

- [references/shipped-maps.md](references/shipped-maps.md): which shipped views to render for a given problem, and what to look for.
- [references/worked-example-roundhouse.md](references/worked-example-roundhouse.md): one fight taken from idea to coordinates. Choose your own site first. Take the method, not the form.

## 1. Choose a shape the route must obey

Render one shipped fight close to your problem and **open the image**. Note what fills the middle, how left differs from right, and where you would go instead of forward. Take the relationship, not the look. Keep the sheet for section 8.

Write three one-line sites that differ in **how players move**, not in theme. Two halls holding different machines are the same map. Prefer one you can draw in five strokes and explain by the work done there.

**Removal test.** Draw plain masses, floor edges and heights, then the shortest cart line and each team's shortest walk. Delete the main shape and redraw. If the lines barely move, it is scenery. Run this on the famous object as well as the building around it. Give that object a body at player height, in the way of the straight line, or spend less on it.

**First-point test.** Cover the finale. If the first point could open onto any site, bring the site's way of moving forward to it. A distant view of the landmark does not count.

**Fold test.** Cover half of a room's plan. If you could redraw it from the other half, move the central mass off the axis, close a side or change a level.

## 2. Draw three proof lines before any room

Authors often describe these correctly and still build them wrong. Put each on the plan with coordinates, and let it move walls.

### The last-stop view

Stand beside the cart where it **stops**, eyes level, facing along the rail. Draw what fills the middle of that frame. It should be the thing the map is about, in the shape people know it by. Design this frame first and work the route backward from it.

- A level view shows about 30 degrees upward. Anything rising more than about half its distance above eye height is out of frame. Standing *under* a landmark usually means not seeing it.
- End-on, most machines are a post or a box. Turn the last leg or the object until its profile shows.
- Look for what stands between: a buffer, balcony edge or back wall often takes the whole frame. Lower it, open it or move it aside.
- If the whole object cannot fit, bring one unmistakable working part down to player height at the stop.

A fine view earlier on the approach does not repair a blank stop.

### The hold's two lines

Find the best high position. From its eye, draw one line to BLU's main way in and one to the objective. If a defender gets both without walking, that spot is the whole fight and the other routes are decoration. Check the remaining entrances too.

Make them walk between the two views:

- Put a solid between them that is **tall enough at the crossing**. If the line runs from eye height `a` to target height `b` and meets the solid a fraction `t` of the way along, the solid must top `a + t * (b - a)`. A mass that divides the floor often divides nothing from above.
- Or break the balcony into two pieces, so crossing means a drop or an exposed step.
- Or move the entrance around a corner. Lowering the balcony helps only if the line is then blocked.

Leave the defender one strong view. Do not weaken both until nobody wants the position.

### The return path

Decide how far the cart should move after BLU wins the hold. Divide by the cart's speed to get seconds. RED's walk **to that hold** should use up most of that time, because the respawn wait varies. Multiply the walk by 300 HU/s to get a path length, and reserve that strip on the plan now. Six seconds is 1,800 HU of real path, which will not fit later behind a finished room.

- A small map needs short cart legs, not short returns. Fold the path around a building or down a level.
- Do this at every point, the first included. On shipped maps RED typically walks about 4 to 18 seconds and BLU about 10 to 27. Those describe other maps, so the low end is not a pass.
- After the first point RED should normally arrive before BLU, but not before BLU can use a win.
- Follow the path to its **last step**. If it crosses a flank's stair or exit, every flanker meets reinforcements by accident. Bring RED in on the side the flank does not use.
- A spawn door that opens onto the final point becomes the last hold. Put distance and a turn between them.

If two lines conflict, move the room or the rail. Do not explain the conflict away.

## 3. Lay out the whole route

Draw the track, team rooms and big masses for the entire map before detailing any room. Make the greybox playable from start to finish before art.

Give each leg a different question: cross open ground, clear a floor above, hold a corner, leave the cart, finish uphill. Neighbouring legs should differ in width, light, roof and height. Compress after an exposed yard. Reveal after a tunnel.

**Let the ground act on the cart at every point.** A straight, level rail through a point makes a street, whatever stands beside it. Bend around a solid working mass, or change the level with a cut, bank or bridge players also use. A climb between points does not make either fight different. If a grade is meant to roll the cart back, wire that and confirm it in the report.

At a turn, show a destination above or beyond the near mass, then hide it again. The track should bend because something real is in the way. Draw the bend at the size of that thing. A wide arc follows a hillside and a tight one turns a building corner. A route made only of right angles reads as a grid.

**Shape the edge with the ground.** Bring the far side of a yard inward in steps, vary its height and pass it behind or under a building. Slope or facet nearby rock and spill it onto the floor. A row of square-topped boxes is still a wall. Outdoors, build it in three layers: ground a player can touch, trees or rock just past the clip, then a far shape in the skybox. Thin the trees where a route or landmark must show.

## 4. Design each fight in section

Draw one section to scale through the best part. Then answer these with coordinates. A line with no answer is not designed yet.

```text
QUESTION       what this fight asks that the others do not
LEVELS         z of low route, cart, main hold, top, and who stands at each
REVEAL         BLU eye position, what it sees first, what stays hidden
RED HOLD       facing, what it covers without moving, what it cannot see
CART PUSH      cover beside the cart, longest exposed stretch in HU
FLANK          entry, exit, length against the cart way, how far it turns RED
COST, ANSWER   what the flank costs BLU, how RED contests it
REGROUP        where each team pulls back to, and the pickup there
AFTER CAPTURE  what opens, closes or changes hands, and who benefits
```

Working sizes:

- Player: 48 wide, 82 tall. Steps up 18. A doorway people fight through wants 128 or more. A cart opening needs the cart plus a player on each side.
- A floor 128 to 192 above the cart threatens and is still reachable by stair. At 64 it is a dock. Above about 256, ask who can fight back.
- A sentry reaches 1,100. Write down which entrances one at the hold can cover.
- Leave 64 or more clear at the foot and top of every stair, and more where a fight crosses it. Put the landing on the plan before the stair.

**Make the sides unequal on purpose.** Give one flank distance, one danger and one a drop that cannot be undone. High ground needs at least two ways up, one usable by the team that does not own it.

**Roofs are floors for the classes that can reach them.** Decide what each one sees, how it is answered and where a player drops off. If it beats every hold, lower it, break its sightline or add cover below. Do not clip it to avoid the question.

**A flank is real when it changes a facing.** Walk it and stop where the defender first has to turn. A path that rejoins in front of the hold is another front lane. One that is quicker and safer than the cart way is the main route by mistake. Look for a flank on each side of the cart. They should differ in cost, and one hold should not watch both exits.

**Break long views with useful things**: an occupied building, a grade, a parked vehicle, a corner. Long views are fine when the watched player has cover and a way to threaten the watcher.

## 5. Handoffs, rewards and machines

One capture event should switch room, doors, spawn points, resupply and eviction together. Give each room exits that lead to different fights, out of view of the enemy's best hold, and face spawning players toward one. Leave RED a covered way to fall back.

A spawn is the first room a player reads. Show the team, the way out and one sign of the work done here. Windows look onto a real view or stay shuttered, never black. Use a gate that opens once for setup and a solid door that closes behind players everywhere else.

Put health and ammo where you want a decision. A pickup on a flank pays the player who takes it. One inside a hold makes the hold last. Large pickups belong low, exposed or halfway. Pits need a visible way out for both teams, or an obvious kill.

For each mover write: before, after, who gains, who loses. If everyone already had a quicker way, it is spectacle. Stronger changes swap a route, expose old cover or move a hold. Keep a fixed alternative so a late or blocked mover cannot stop the round. Let the final destruction undo the big shape, in the last-stop view.

## 6. Build it as if someone had to

**Start with the ground.** It fills most of a player's view. Rail bed, floor and wall foot need a transition: a shallow cut, bank, kerb, drain or sculpted blend. A flat strip of a second material with square corners reads as carpet. Carry the outdoor surface indoors only where weather would. Where a floor meets terrain, one of them wins: sink the ground a few units under the slab or stop it at the edge. Two surfaces at the same height flicker.

**Outline before surface.** Show the main object as one plain dark shape. If it could be a crate or a cannon, fix the form: round things need enough sides, thin parts need to look thin. Then keep its surface quiet. Bold stripes, patterned metal and bright hotspots break up a good outline and cannot rescue a poor one. Look at each material at its built size.

Every mass needs a reason to stand: roof, truss, wall or post, footing, ground. Overhangs get brackets, catwalks get legs or hangers, tall walls get regular pilasters. Give walls a heavier base, a body and an eave. Change material where construction changes. Keep surrounding buildings plainer than the odd shape, with a few roof forms that say what they do.

Decide openings once, with exact edges, and make wall cut, frame, trim, clip, lamp and sightline obey them. If one moves, move all of it.

**Props explain work.** Group them by one job: tank, pipe, valve, drum. Check measured bounds, facing and collision first. They must touch what they rest on, look right beside an 82 HU player, stop bullets if they look like cover, and stay out of flanks, exits, landings and cart swing. Leave quiet floor and wall between groups.

## 7. Colour and light

Pick a small family from one shipped palette: one ground, one masonry, one cladding, one structural metal or timber, one accent. Give the accent a meaning and keep it off everything else. Let building types shift toward RED as the cart advances.

1. **Sun and sky.** Low enough to throw building shadows across the track (pitch `-30` to `-45`). Keep `light_environment` grounded to shipped TF2 ranges (sun `500`–`800`, ambient `200`–`380`, warm sunlit value against cool shadow) so shade still shows a player's shape without washing out concrete or desert walls.
2. **Exposure.** Keep the kit's tonemap defaults, then match brightness to your shipped sheet by changing materials and sun. Prefer mid-tone ground and walls over pale ones in direct sun.
3. **Dark frame, lit target.** Shade the near portal and light the ground or wall behind the next decision.
4. **Fixtures.** Interior light comes from a visible lamp, window or furnace. Pool it at doors, stairs and holds, and light the wall behind a hold so defenders read as silhouettes. Avoid stacking oversized unlit/neon surfaces outdoors.
5. **Fog.** Thin the far layer until near, middle and far separate.

Put one clear sign on the wall a player faces when they must choose.

**Squint test.** Shrink a player view and lose the colour. The brightest or sharpest patch should be the next door, hold or objective. Tone down whatever steals it before adding light elsewhere. If ground, wall and roof merge, separate their values before adding props.

## 8. Try to prove yourself wrong

Your notes will make you see an idea in a render where it is missing. On the first draft with rooms, take these views without aiming them to flatter:

| Claim | Look here | It is false if |
| --- | --- | --- |
| The finish belongs to this site | The stop, and a few percent before it, eyes level | A stranger could not name the place from these alone |
| The hold must choose | The best high spot, turned toward the way in and the objective | One place covers both |
| Winning the hold matters | RED's path from door to hold, in seconds, against cart travel | RED is back before the cart gains useful ground |
| The way on is clear | Each captured point, small and grey | The eye goes to a blank wall or a bright scrap |

Describe each picture in one plain sentence **before** rereading your notes: "a road ends at a grey shed". If your idea is not in the sentence, it is not in the map.

Fix the worst false claim by moving mass, height, a door or a room, and take the same view again. **Do this before materials or props.** If time is short, one repaired claim is worth more than detail everywhere. Then finish the riskiest fight as the example for the rest.

Put your weakest rail view beside the shipped sheet and change the one thing that causes the gap. Turn each complaint into a spatial change with a number and a predicted effect: "feels empty" becomes "pull a building 300 HU in from the edge so a route runs behind it". Keep the change only if the effect appears.

At handover, repeat the four looks on the final build. Report any claim that is still false, and say what was seen in the game and what is only a drawing or offline render. Give the player one or two questions to test, not a score.
