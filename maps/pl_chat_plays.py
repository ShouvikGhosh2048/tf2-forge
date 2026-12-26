"""`pl_chat_plays`: a two-point Payload map about a stream that its own chat has taken over.

Site: a desert stream studio. A giant pixel "DOUG" sign crosses the yard, and the studio
stands on the terrace behind it. BLU squeezes the cart through the sign, climbs the hill and
rams the studio's wall-sized CRT.

Proof lines (+X east, +Y north, HU):
- Last stop: cart halts at (1568, -672, 128) facing south, 480 HU from a CRT 448 wide with its
  screen between z=176 and z=432, so the whole screen fits a level view.
- A hold: the scaffold (z=128) shoots south through the D and O. The transformer block
  (x -720..-608) hides the point from it. The Switchboard roof sees the point, while the U hides
  the southern approach from there.
- B hold: the tape vault (z=272). A full-height flat at y=-464 separates the half that sees the
  entry door from the half that sees the CRT.
- RED return: (1536, 1000) to A is ~1,800 HU. RED's last room exits north, runs the lane and
  turns back through the hall's east door, ~1,900 HU to the vault.
- Capturing A opens the prop-store gate into the hall and moves both teams' rooms.
"""

from __future__ import annotations

from tf2_forge.maps.builder import MapBuilder
from tf2_forge.maps.kit import (
    Opening,
    PayloadStage,
    ResupplySpec,
    SpawnExit,
    TrackPlan,
    add_beam,
    add_deck,
    add_detail,
    add_gable_roof,
    add_moving_gate,
    add_multi_exit_spawn,
    add_playerclip,
    add_prism,
    add_railing,
    add_shell,
    add_stairs,
    configure_payload_stages,
    place_pickup_on_ground,
    place_prop_on_ground,
)
from tf2_forge.maps.vmf import Brush, VMFMap

SKY = 1280
DIRT = "NATURE/DIRTGROUND001"
ROCK = "NATURE/ROCKWALL013"
FLOOR = "CONCRETE/CONCRETEFLOOR003"
FLOOR_DARK = "CONCRETE/CONCRETEFLOOR007B"
CONC = "CONCRETE/CONCRETEWALL011"
CONC_BASE = "CONCRETE/CONCRETEWALL011A"
CONC_BLU = "CONCRETE/CONCRETEWALL011B"
CONC_RED = "CONCRETE/CONCRETEWALL011C"
CREAM = "CONCRETE/COMPUTERWALL003A"
REDWALL = "CONCRETE/COMPUTERWALL003"
BROWN = "CONCRETE/COMPUTERWALL004"
TEAL = "CONCRETE/COMPUTERWALL007"
YELLOW = "SOHO/YELLOWTILE001"  # 64 HU per tile at 0.25 scale: one tile per letter pixel
WHITE = "CP_MANOR/PLASTER_WHITE01"
ROOF = "METAL/IMETAL005"
BEAM = "METAL/IBEAM001"
PLATE = "METAL/FLOORPLATE01"
DOOR = "METAL/METALDOOR001"
GLASS = "GLASS/GLASSWINDOW001A"
N_GREEN = "PASSTIME/NEONS/NEON_GREEN_SOLID"
N_RED = "PASSTIME/NEONS/NEON_RED_SOLID"
LAMP = "LIGHTS/WHITE001"

BIG = {
    "D": ("1111.", "1...1", "1...1", "1...1", "1...1", "1111."),
    "O": (".111.", "1...1", "1...1", "1...1", "1...1", ".111."),
    "U": ("1...1", "1...1", "1...1", "1...1", "1...1", ".111."),
    "G": (".1111", "1....", "1.111", "1...1", "1...1", ".111."),
}
SMALL = {
    "A": (".11.", "1..1", "1111", "1..1", "1..1"),
    "C": (".111", "1...", "1...", "1...", ".111"),
    "D": ("111.", "1..1", "1..1", "1..1", "111."),
    "E": ("111", "1..", "11.", "1..", "111"),
    "G": (".111", "1...", "1.11", "1..1", ".11."),
    "H": ("1..1", "1..1", "1111", "1..1", "1..1"),
    "I": ("1", "1", "1", "1", "1"),
    "O": (".11.", "1..1", "1..1", "1..1", ".11."),
    "U": ("1..1", "1..1", "1..1", "1..1", ".11."),
    "L": ("1..", "1..", "1..", "1..", "111"),
    "N": ("1..1", "11.1", "1.11", "1..1", "1..1"),
    "S": (".111", "1...", ".11.", "...1", "111."),
    "T": ("111", ".1.", ".1.", ".1.", ".1."),
    "V": ("1.1", "1.1", "1.1", "1.1", ".1."),
    "W": ("1...1", "1...1", "1.1.1", "11.11", "1...1"),
}
OTTER = (
    "..BB........BB..",
    ".BBBBBBBBBBBBBB.",
    ".BBBBBBBBBBBBBB.",
    ".BBWWBBBBBBWWBB.",
    ".BBWKBBBBBBKWBB.",
    ".BBLLLLLLLLLLBB.",
    "WWLLLLKKKKLLLLWW",
    ".BLLLLLKKLLLLLB.",
    "WWLLLKLLLLKLLLWW",
    ".BBLLLKKKKLLLBB.",
    "..BBLLLLLLLLBB..",
    "...BBBBBBBBBB...",
)


def _rects(rows, ch):
    """Merge equal cells into rectangles (col0, row0, col1, row1), row 0 on top."""
    left = {(c, r) for r, row in enumerate(rows) for c, v in enumerate(row) if v == ch}
    out = []
    while left:
        c0, r0 = min(left, key=lambda p: (p[1], p[0]))
        c1 = c0 + 1
        while (c1, r0) in left:
            c1 += 1
        r1 = r0 + 1
        while all((c, r1) in left for c in range(c0, c1)):
            r1 += 1
        left -= {(c, r) for c in range(c0, c1) for r in range(r0, r1)}
        out.append((c0, r0, c1, r1))
    return out


def _word(text):
    rows = [""] * 5
    for i, ch in enumerate(text):
        for r in range(5):
            rows[r] += ("." if i else "") + SMALL[ch][r]
    return rows


def _pixels(m, rows, ch, face, left, top, plane, cell, depth, mat, label, front=None):
    """Draw pixel art on a wall. ``left`` is the viewer's left edge along the wall."""
    out = []
    for c0, r0, c1, r1 in _rects(rows, ch):
        z0, z1 = top - r1 * cell, top - r0 * cell
        if face == "s":
            lo, hi = (left + c0 * cell, plane - depth, z0), (left + c1 * cell, plane, z1)
        elif face == "n":
            lo, hi = (left - c1 * cell, plane, z0), (left - c0 * cell, plane + depth, z1)
        else:  # west-facing wall
            lo, hi = (plane - depth, left - c1 * cell, z0), (plane, left - c0 * cell, z1)
        faces = {{"s": "south", "n": "north", "w": "west"}[face]: front} if front else None
        out.append(Brush.box(lo, hi, material=mat, face_materials=faces, label=label))
    add_detail(m, out, label=label)


def _lamp(m, x, y, z, color="255 226 180 420"):
    add_detail(m, [Brush.box((x - 24, y - 8, z), (x + 24, y + 8, z + 8), material=LAMP, label="lamp")], label="lamp")
    m.add_light((x, y, z - 12), color=color)


def _terrain(m):
    m.add_skybox_shell(mins=(-2304, -1504, 0), maxs=(2368, 1408, SKY), floor_material=DIRT)
    m.add_sun(origin=(0, 0, 1000), pitch=-40, yaw=52, light="255 238 208 760", ambient="158 180 208 360")
    m.add_fog(origin=(0, 0, 256), color=(206, 190, 168), start=1400, end=7000, density=0.4)
    rims = [
        ((-2304, -1504, 0), (-900, -1376, 416), "s1"),
        ((-900, -1504, 0), (200, -1376, 320), "s2"),
        ((200, -1504, 0), (928, -1376, 448), "s3"),
        ((928, -1504, 0), (2368, -1376, 384), "s4"),
        ((-2304, 1280, 0), (-1000, 1408, 512), "n1"),
        ((-1000, 1280, 0), (300, 1408, 384), "n2"),
        ((300, 1280, 0), (1300, 1408, 544), "n3"),
        ((1300, 1280, 0), (2368, 1408, 448), "n4"),
        ((-2304, -1376, 0), (-2176, 1280, 480), "w"),
        ((2240, -1376, 0), (2368, 1280, 480), "e"),
        ((-2176, -448, 0), (-1560, 256, 352), "bluff_w"),
        ((-2176, 256, 0), (-1560, 1280, 480), "bluff_nw"),
    ]
    for lo, hi, n in rims:
        m.add_box(lo, hi, material=ROCK, face_materials={"top": DIRT}, texture_scale=0.5, label=f"rim_{n}")
        add_playerclip(m, (lo[0], lo[1], hi[2]), (hi[0], hi[1], SKY), label=f"clip_{n}")
    # Broken rock feet so the yard edge is not a row of square boxes.
    south = [(-1500, -1180, 84, 260), (-1180, -940, 130, 340), (-620, -300, 96, 230), (-300, 20, 150, 300),
             (20, 330, 80, 210), (330, 600, 140, 380)]
    for a, b, d, h in south:
        add_prism(m, [(-1376, 0), (-1376 + d, 0), (-1376 + d * 0.55, h * 0.6), (-1376, h)], a, b, axis="x",
                  material=ROCK, texture_scale=0.5, label="talus_s")
    for a, b, d, h in [(-1000, -760, 90, 280), (-760, -420, 150, 360), (-420, -60, 80, 240), (-60, 300, 170, 330),
                       (300, 640, 110, 420), (640, 860, 60, 260)]:
        add_prism(m, [(1280, 0), (1280, h), (1280 - d * 0.55, h * 0.6), (1280 - d, 0)], a, b, axis="x",
                  material=ROCK, texture_scale=0.5, label="talus_n")
    # Uneven crests break the flat rim tops against the sky.
    def crest(a, b, z, h, k, lo, hi, axis):
        w = b - a
        add_prism(m, [(a, z), (b, z), (a + w * (0.62 + k), z + h), (a + w * (0.2 + k), z + h * 0.8)], lo, hi,
                  axis=axis, material=ROCK, texture_scale=0.5, label="crest")

    for a, b, h, k in ((-2200, -1500, 120, 0.1), (-1500, -1000, 70, 0)):
        crest(a, b, 512, h, k, 1280, 1408, "y")
    for a, b, h, k in ((-1000, -520, 130, -0.1), (-520, 260, 60, 0.15)):
        crest(a, b, 384, h, k, 1280, 1408, "y")
    crest(340, 1240, 544, 110, 0.1, 1280, 1408, "y")
    for a, b, h, k in ((1300, 1800, 130, -0.15), (1800, 2300, 70, 0)):
        crest(a, b, 448, h, k, 1280, 1408, "y")
    crest(-2200, -1100, 416, 130, 0.12, -1504, -1376, "y")
    crest(-860, -160, 320, 110, 0, -1504, -1376, "y")
    crest(240, 900, 448, 90, -0.1, -1504, -1376, "y")
    for a, b, h, k in ((-1300, -500, 90, 0.1), (-420, 300, 140, 0), (300, 1200, 80, -0.1)):
        crest(a, b, 480, h, k, 2240, 2368, "x")
    crest(-440, 240, 352, 110, 0.05, -2100, -1580, "x")
    # Studio terrace and the cart climb.
    top = {"top": FLOOR}
    m.add_box((960, -1376, 0), (2240, 192, 128), material=CONC, face_materials=top, label="terrace_s")
    m.add_box((1088, 192, 0), (2240, 1280, 128), material=CONC, face_materials=top, label="terrace_n")
    m.add_box((928, 192, 0), (1088, 224, 128), material=CONC, label="terrace_lip")
    m.add_box((928, -1376, 0), (960, 192, 128), material=CONC, label="hall_footing")
    m.add_ramp((512, 224, 0), (1088, 480, 128), ascend_toward="+x", material=CONC, slope_material=FLOOR,
               label="cart_climb")
    add_stairs(m, (864, 784, 0), (1088, 1008, 128), ascend_toward="+x", material=CONC, tread_material=FLOOR,
               label="terrace_stairs")
    add_railing(m, [(1096, 488, 128), (1096, 776, 128)], label="terrace_rail")
    add_railing(m, [(1096, 1016, 128), (1096, 1272, 128)], label="terrace_rail2")


def _spawns(m):
    blu1 = add_multi_exit_spawn(
        m, "blu", (-2144, -1344, 0), (-1760, -832, 224), name="blu_loading", include_floor=False,
        wall_material=CONC_BLU, inner_material=CONC_BLU, floor_material=FLOOR, ceiling_material=ROOF,
        exits=[SpawnExit.centered("e", center=-1232, width=144, z0=0, z1=144, label="track"),
               SpawnExit.centered("e", center=-928, width=144, z0=0, z1=144, label="yard")],
        windows=[Opening("e", a0=-1128, a1=-1032, z0=56, z1=144, sill=True, glass_material=GLASS, label="blu_win")],
        lockers=[ResupplySpec("w", pos=-1088)], lock_during_setup=True)
    blu2 = add_multi_exit_spawn(
        m, "blu", (-1472, 800, 0), (-1088, 1216, 224), name="blu_mods", include_floor=False,
        wall_material=CONC_BLU, inner_material=CONC_BLU, floor_material=FLOOR, ceiling_material=ROOF,
        exits=[SpawnExit.centered("e", center=1104, width=144, z0=0, z1=144, label="north"),
               SpawnExit.centered("s", center=-1216, width=144, z0=0, z1=144, label="south")],
        lockers=[ResupplySpec("w", pos=1008)], start_disabled=True)
    red1 = add_multi_exit_spawn(
        m, "red", (1536, 816, 128), (1984, 1200, 352), name="red_greenroom", include_floor=False,
        wall_material=REDWALL, inner_material=CREAM, floor_material=FLOOR, ceiling_material=ROOF,
        exits=[SpawnExit.centered("w", center=1008, width=160, z0=128, z1=272, label="west"),
               SpawnExit.centered("s", center=1680, width=160, z0=128, z1=272, label="south")],
        lockers=[ResupplySpec("e", pos=1008, z=128)])
    red2 = add_multi_exit_spawn(
        m, "red", (1872, -1312, 128), (2208, -928, 352), name="red_backstage", include_floor=False,
        wall_material=REDWALL, inner_material=CREAM, floor_material=FLOOR, ceiling_material=ROOF,
        exits=[SpawnExit.centered("n", center=1952, width=128, z0=128, z1=272, label="gallery"),
               SpawnExit.centered("n", center=2128, width=128, z0=128, z1=272, label="lane")],
        lockers=[ResupplySpec("s", pos=2040, z=128)], start_disabled=True)
    for s in (blu1, blu2):
        m.add_box(s.mins, (s.maxs[0], s.maxs[1], 2), material=FLOOR, label=f"{s.name}_floor")
    for s in (blu1, blu2, red1, red2):
        lo, hi = s.mins, s.maxs
        add_detail(m, [Brush.box((lo[0] - 40, lo[1] - 40, hi[2] + 32), (hi[0] + 40, hi[1] + 40, hi[2] + 48),
                                 material=BEAM, label="eave")], label="eave")
        add_playerclip(m, (lo[0] - 32, lo[1] - 32, hi[2] + 48), (hi[0] + 32, hi[1] + 32, SKY), label=f"clip_{s.name}")
    return blu1, blu2, red1, red2


def _sign_yard(m):
    # The giant sign is the wall BLU must break. Bottom strokes are 64 HU, so the holes are vaultable.
    for ch, x in (("D", -1408), ("O", -960), ("U", -320), ("G", 128)):
        _pixels(m, BIG[ch], "1", "s", x, 384, -32, 64, 96, TEAL, f"sign_{ch}", front=YELLOW)
    m.add_box((-1088, -100, 0), (-960, -60, 320), material=CONC_BASE, label="sign_infill")
    m.add_box((448, -128, 0), (512, -32, 256), material=CONC_BASE, label="sign_end_wall")
    # Header truss over the cart gap ties the two halves together.
    for z in (344, 376):
        add_beam(m, (-640, -80, z), (-320, -80, z), 12, 12, BEAM, label="sign_truss")
    for x in (-640, -560, -480, -400):
        add_beam(m, (x, -80, 344), (x + 80, -80, 376), 6, 6, BEAM, label="sign_lace")
    add_playerclip(m, (-640, -90, 336), (-320, -70, 384), label="clip_truss")
    # RED scaffold behind D and O, with a BLU stair on the west bluff and a RED stair to the north.
    add_stairs(m, (-1560, -384, 0), (-1408, -160, 128), ascend_toward="+y", material=CONC, tread_material=FLOOR,
               rails="r", label="west_stair")
    add_deck(m, -1560, -160, -1408, 160, 128, label="scaffold_w")
    add_deck(m, -1408, -32, -720, 160, 128, joist_spacing=128, label="scaffold")
    add_stairs(m, (-1016, 160, 0), (-872, 384, 128), ascend_toward="-y", material=BEAM,
               tread_material=PLATE, solid=False, rails="lr", label="scaffold_stair")
    add_railing(m, [(-1556, 156, 128), (-1020, 156, 128)], label="scaffold_rail")
    add_railing(m, [(-868, 156, 128), (-724, 156, 128)], label="scaffold_rail2")
    for x in (-1552, -1400, -1216, -1040, -864, -744):
        m.add_box((x, 136, 0), (x + 16, 152, 118), material=BEAM, label="scaffold_leg")
    # Transformer block separates the scaffold view from the capture point.
    m.add_box((-720, 96, 0), (-608, 480, 288), material=CONC_BASE, label="transformer")
    m.add_box((-728, 88, 288), (-600, 488, 304), material=BEAM, label="transformer_cap")
    add_playerclip(m, (-728, 88, 304), (-600, 488, SKY), label="clip_transformer")
    for i, y in enumerate((150, 214, 330, 394)):
        m.add_prop(f"models/props_mining/computer_industrial0{i + 1}.mdl", (-608, y, 0))
    # Mail room: a walk-through shed beside the cart's first leg.
    add_shell(m, (-1216, -800, 0), (-832, -448, 176), openings=[
        Opening("w", -704, -560, 0, 136, label="mail_w"), Opening("n", -1104, -960, 0, 136, label="mail_n"),
        Opening("e", -688, -528, 0, 136, label="mail_e"),
        Opening("s", -1136, -912, 48, 128, sill=True, label="mail_s")],
        wall_material=CONC_BLU, inner_material=CONC, frame_material=BEAM, label="mail_room")
    add_gable_roof(m, -1216, -800, -832, -448, 176, 88, ridge_axis="x", roof_material=ROOF, wall_material=CONC,
                   label="mail_roof")
    add_playerclip(m, (-1232, -816, 280), (-816, -432, SKY), label="clip_mail")
    m.add_box((-1200, -784, 0), (-848, -464, 2), material=FLOOR, label="mail_floor")
    _lamp(m, -1024, -624, 150)
    # Chat's WASD keys: 64-high cover you can hop onto.
    for k, x, y in (("W", 0, -480), ("A", -160, -640), ("S", 0, -640), ("D", 160, -640)):
        m.add_box((x, y, 0), (x + 128, y + 128, 48), material=TEAL, label=f"key_{k}")
        add_detail(m, [Brush.box((x + 8, y + 8, 48), (x + 120, y + 120, 64), material=WHITE, label=f"key_{k}_cap")])
        w = len(SMALL[k][0]) * 8
        _pixels(m, SMALL[k], "1", "s", x + 64 - w / 2, 44, y, 8, 2, WHITE, f"key_{k}_s")
        caps = [Brush.box((x + 64 - w + c0 * 16, y + 104 - r1 * 16, 64), (x + 64 - w + c1 * 16, y + 104 - r0 * 16, 65),
                          material=TEAL, label=f"key_{k}_top") for c0, r0, c1, r1 in _rects(SMALL[k], "1")]
        add_detail(m, caps, label=f"key_{k}_top")


def _switchboard(m):
    add_shell(m, (-256, 640, 0), (192, 928, 144), openings=[
        Opening("s", -96, 64, 0, 128, label="sw_s"), Opening("n", -160, -16, 0, 128, label="sw_n"),
        Opening("w", 704, 848, 0, 128, label="sw_w"), Opening("s", -224, -136, 56, 120, sill=True, label="sw_win")],
        wall_material=CONC_RED, inner_material=CREAM, frame_material=BEAM, label="switchboard")
    add_deck(m, -272, 624, 208, 944, 160, thickness=16, skirt=16, top_material=FLOOR_DARK, world=True, label="sw_roof")
    add_stairs(m, (208, 720, 0), (432, 864, 160), ascend_toward="-x", material=BEAM, tread_material=PLATE,
               solid=False, rails="lr", label="sw_stair")
    m.add_box((-256, 632, 160), (64, 648, 296), material=TEAL, label="live_board")
    add_playerclip(m, (-256, 632, 296), (64, 648, 640), label="clip_live")
    rows = _word("LIVE")
    _pixels(m, rows, "1", "s", -96 - len(rows[0]) * 8, 270, 632, 16, 6, N_RED, "live_text")
    m.add_light((-96, 590, 230), color="255 60 40 260")
    add_railing(m, [(-268, 940, 160), (204, 940, 160)], label="sw_rail")
    for x in (40, 94, 148):
        m.add_prop("models/props_spytech/computer_wall03.mdl", (x, 907, 0), angles=(0, 270, 0))
    _lamp(m, -32, 784, 128)


def _store(m):
    add_shell(m, (512, -704, 0), (928, 224, 304), sides="nsw", openings=[
        Opening("s", 592, 752, 0, 144, label="store_s"), Opening("w", 0, 136, 0, 144, label="store_w"),
        Opening("w", -560, -240, 176, 256, sill=True, glass_material=GLASS, label="store_win"),
        Opening("s", 792, 896, 176, 256, sill=True, glass_material=GLASS, label="store_win_s")],
        wall_material=CONC_BASE, inner_material=CREAM, frame_material=BEAM, label="store")
    m.add_box((496, -720, 304), (928, 224, 320), material=ROOF, label="store_roof")
    add_detail(m, [Brush.box((484, -732, 296), (928, -704, 336), material=TEAL, label="store_fascia_s"),
                   Brush.box((484, -704, 296), (496, 224, 336), material=TEAL, label="store_fascia_w")])
    # Rosa the sea otter: a rooftop billboard facing the sign yard and the first point.
    m.add_box((508, -72, 344), (520, 200, 552), material=TEAL, label="otter_board")
    for y in (-40, 168):
        add_beam(m, (514, y, 320), (514, y, 344), 10, 10, BEAM, label="otter_post")
        add_beam(m, (640, y, 320), (524, y, 510), 8, 8, BEAM, label="otter_brace")
    for ch, mat in (("B", BROWN), ("L", CREAM), ("W", WHITE), ("K", TEAL)):
        _pixels(m, OTTER, ch, "w", 192, 544, 508, 16, 8 if ch != "K" else 6, mat, f"otter_{ch}")
    m.add_box((528, -688, 0), (928, 208, 2), material=FLOOR, label="store_floor")
    add_playerclip(m, (484, -732, 336), (928, 224, SKY), label="clip_store")
    add_stairs(m, (784, -336, 0), (928, -112, 128), ascend_toward="-y", material=BEAM, tread_material=PLATE,
               solid=False, rails="r", label="store_stair")
    add_deck(m, 768, -688, 928, -336, 128, joist_spacing=96, label="store_deck")
    add_railing(m, [(772, -340, 128), (772, -684, 128)], label="store_deck_rail")
    for y in (-672, -364):
        m.add_box((772, y, 0), (788, y + 16, 118), material=BEAM, label="store_leg")
    for y in (-448, -192):  # shop shelves split the lane into aisles
        m.add_box((592, y, 0), (616, y + 160, 96), material=BROWN, label="store_shelf")
        add_detail(m, [Brush.box((584, y - 4, z), (624, y + 164, z + 6), material=WHITE, label="shelf")
                       for z in (28, 60, 96)], label="shelf")
    for y in (-560, -240, 80):
        _lamp(m, 690, y, 280, "255 226 180 460")
    _lamp(m, 860, -500, 290, "255 226 180 300")
    return add_moving_gate(m, (936, -656, 128), (952, -512, 272), name="store_gate", material=DOOR, label="store_gate")


def _hall(m):
    add_shell(m, (928, -1376, 128), (1824, 224, 576), wall_thickness=32, openings=[
        Opening("n", 1088, 1344, 128, 352, label="hall_cart_door"),
        Opening("n", 1440, 1728, 384, 512, sill=True, glass_material=GLASS, label="hall_n_win"),
        Opening("w", -656, -512, 128, 272, label="hall_store_door"),
        Opening("e", 0, 144, 128, 272, label="hall_red_door"),
        Opening("e", -448, -336, 272, 400, label="hall_gallery_door")],
        wall_material=CREAM, inner_material=CREAM, frame_material=TEAL, label="hall")
    # Roof with an open skylight over the vault and the cart's bend.
    m.add_box((928, -1376, 576), (1152, 224, 608), material=ROOF, label="hall_roof_w")
    m.add_box((1664, -1376, 576), (1824, 224, 608), material=ROOF, label="hall_roof_e")
    m.add_box((1152, -1376, 576), (1664, -704, 608), material=ROOF, label="hall_roof_s")
    m.add_box((1152, -64, 576), (1664, 224, 608), material=ROOF, label="hall_roof_n")
    for y in (-576, -384, -192):
        add_beam(m, (1152, y, 588), (1664, y, 588), 12, 20, BEAM, label="skylight_rib")
    add_playerclip(m, (928, -1376, 576), (1824, 224, SKY), label="clip_hall")
    trim = [Brush.box((912, -720, 592), (928, 224, 632), material=TEAL, label="cornice_w"),
            Brush.box((912, 224, 592), (1840, 240, 632), material=TEAL, label="cornice_n")]
    for x in (944, 1376, 1776):
        trim.append(Brush.box((x, 224, 128), (x + 32, 236, 592), material=CONC, label="pilaster"))
    for y0, y1 in ((-1344, -672), (-496, 192)):  # RED interior dado
        trim.append(Brush.box((960, y0, 128), (964, y1, 176), material=REDWALL, label="dado_w"))
    for y0, y1 in ((-1152, -16), (160, 192)):
        trim.append(Brush.box((1788, y0, 128), (1792, y1, 176), material=REDWALL, label="dado_e"))
    add_detail(m, trim, label="hall_trim")
    # Blank yard-side wall gets the building's name, a base band and pilasters.
    rows = _word("STUDIO")
    _pixels(m, rows, "1", "w", -1040 + len(rows[0]) * 10, 500, 928, 20, 6, TEAL, "studio_name")
    side = [Brush.box((916, -1336, 128), (928, -776, 160), material=TEAL, label="hall_band"),
            Brush.box((912, -1376, 592), (928, -720, 632), material=TEAL, label="cornice_sw")]
    side += [Brush.box((908, y, 0), (928, y + 40, 592), material=CONC, label="pilaster_w") for y in (-1376, -776)]
    add_detail(m, side, label="hall_side")
    # Dish and mast on the roof, seen over the sign from BLU's first door.
    m.add_prop("models/props_spytech/satellite_dish001.mdl", (1050, -330, 608), angles=(0, -50, 0))
    # Tape vault: the B hold. The flat makes a defender pick entry or CRT.
    m.add_box((1120, -640, 128), (1408, -288, 272), material=TEAL, face_materials={"top": FLOOR_DARK}, label="vault")
    m.add_box((1216, -480, 272), (1408, -456, 448), material=BROWN, label="vault_flat")
    _pixels(m, _word("DOUG"), "1", "n", 1388, 400, -456, 8, 4, "PASSTIME/NEONS/NEON_ORANGE_SOLID", "vault_name")
    add_detail(m, [Brush.box((1408, -644, 256), (1414, -284, 276), material=WHITE, label="vault_edge_e"),
                   Brush.box((1120, -288, 256), (1408, -282, 276), material=WHITE, label="vault_edge_n")])
    add_stairs(m, (1168, -880, 128), (1312, -640, 272), ascend_toward="+y", material=CONC, tread_material=PLATE,
               rails="lr", label="vault_stair_s")
    add_stairs(m, (976, -384, 128), (1104, -144, 272), ascend_toward="-y", material=BEAM, tread_material=PLATE,
               solid=False, rails="l", label="vault_stair_w")
    add_deck(m, 960, -480, 1120, -384, 272, label="vault_landing")
    for y in (-600, -540, -400, -340):
        m.add_prop("models/props_spytech/computer_wall04.mdl", (1412, y, 128))
    for x in (1150, 1204, 1258, 1312, 1366):
        m.add_prop("models/props_spytech/computer_wall02.mdl", (x, -278, 128), angles=(0, 90, 0))
    # RED gallery over the last leg, with a hung flat hiding the stop.
    add_deck(m, 1664, -480, 1792, -224, 272, rails="w", label="gallery")
    m.add_box((1560, -496, 256), (1792, -480, 448), material=BROWN, label="gallery_flat")
    for x in (1568, 1776):
        add_beam(m, (x, -488, 448), (x, -488, 576), 6, 6, BEAM, label="flat_hanger")
    add_stairs(m, (1824, -304, 128), (1952, -64, 272), ascend_toward="-y", material=BEAM, tread_material=PLATE,
               solid=False, rails="l", label="lane_stair")
    add_deck(m, 1824, -464, 1952, -304, 272, rails="s", label="lane_landing")
    add_railing(m, [(1946, -448, 272), (1946, -324, 272)], label="lane_landing_rail")
    m.add_box((1932, -460, 128), (1948, -444, 262), material=BEAM, label="lane_leg")
    m.add_box((1824, 192, 128), (2240, 224, 384), material=CONC_RED, label="lane_end")
    add_playerclip(m, (1824, 192, 384), (2240, 224, SKY), label="clip_lane_end")
    # The CRT itself: brown cabinet, cream bezel, dark glass and chat's verdict.
    m.add_box((1344, -1344, 128), (1792, -1168, 464), material=BROWN, label="crt_cabinet")
    m.add_box((1360, -1168, 160), (1776, -1152, 448), material=TEAL, label="crt_glass")
    add_detail(m, [
        Brush.box((1344, -1168, 128), (1792, -1136, 176), material=CREAM, label="crt_bezel_b"),
        Brush.box((1344, -1168, 432), (1792, -1136, 464), material=CREAM, label="crt_bezel_t"),
        Brush.box((1344, -1168, 176), (1376, -1136, 432), material=CREAM, label="crt_bezel_l"),
        Brush.box((1712, -1168, 176), (1792, -1136, 432), material=CREAM, label="crt_bezel_r"),
        Brush.box((1728, -1136, 360), (1776, -1120, 408), material=BEAM, label="crt_knob1"),
        Brush.box((1728, -1136, 288), (1776, -1120, 336), material=BEAM, label="crt_knob2"),
        Brush.box((1736, -1136, 192), (1768, -1130, 208), material=N_RED, label="crt_power")], label="crt")
    for i, word in enumerate(("CHAT", "WINS")):
        rows = _word(word)
        w = len(rows[0]) * 16
        _pixels(m, rows, "1", "n", 1544 + w / 2, 408 - i * 112, -1152, 16, 6, N_GREEN, f"crt_{word}")
    add_beam(m, (1560, -1240, 464), (1470, -1240, 566), 6, 6, BEAM, label="antenna")
    add_beam(m, (1580, -1240, 464), (1670, -1240, 566), 6, 6, BEAM, label="antenna")
    for x in (1440, 1680):
        m.add_prop("models/props_spytech/control_room_console01.mdl", (x, -1070, 128), angles=(0, 0, 0))
    # Server corner west of the CRT.
    for x in (1010, 1064, 1118, 1172, 1226, 1280):
        m.add_prop("models/props_spytech/computer_wall.mdl", (x, -1338, 128), angles=(0, 90, 0))
    m.add_box((1040, -1120, 128), (1200, -1072, 224), material=TEAL, label="server_cover")
    for x, y, c in ((1216, 100, 520), (1568, 60, 460), (1040, -760, 460), (1130, -1200, 460), (1700, -640, 420),
                    (1420, -820, 520), (1040, -40, 420), (1730, -120, 420)):
        _lamp(m, x, y, 552 if x != 1040 else 520, f"255 222 176 {c + 260}")
    _lamp(m, 1040, -584, 440, "255 222 176 420")
    for y in (-700, -60):
        _lamp(m, 1848, y, 440, "255 222 176 300")


def _dressing(m):
    for mdl, x, y, yaw in (
        ("models/props_2fort/miningcrate001.mdl", 380, -960, 15),
        ("models/props_2fort/miningcrate001.mdl", -260, -980, -10),
        ("models/props_2fort/miningcrate001.mdl", -1330, -560, 5),
        ("models/props_2fort/miningcrate001.mdl", 360, 300 - 160, 20),
        ("models/props_2fort/miningcrate001.mdl", -860, 700, 10),
        ("models/props_2fort/miningcrate001.mdl", 620, 640, -12),
        ("models/props_2fort/miningcrate001.mdl", 1400, 560, 8),
    ):
        place_prop_on_ground(m, mdl, x, y, angles=(0, yaw, 0))
    for kind, x, y, top in (
        ("health_small", -1010, -600, 100), ("ammo_medium", -1080, -520, 100),
        ("health_medium", -1300, 60, 250), ("ammo_medium", 100, -200, 100),
        ("health_medium", 700, -40, 100), ("ammo_medium", 700, -620, 100),
        ("health_medium", 60, 860, 120), ("ammo_full", -200, 1100, 100),
        ("ammo_medium", 860, -400, 250), ("health_medium", 1040, -1220, 250),
        ("ammo_full", 1130, -1220, 250), ("health_medium", 1720, 100, 250),
        ("ammo_medium", 1160, -600, 500), ("health_small", 1500, 640, 250), ("ammo_medium", 1500, 700, 250),
    ):
        place_pickup_on_ground(m, kind, x, y, below_z=top)


def build() -> VMFMap:
    m = MapBuilder(skyname="sky_upward")
    _terrain(m)
    blu1, blu2, red1, red2 = _spawns(m)
    _sign_yard(m)
    _switchboard(m)
    gate = _store(m)
    _hall(m)
    _dressing(m)
    track = (
        TrackPlan((-1536, -1088, 0), heading=0.0).straight(1056).turn_left().straight(1440).turn_right()
        .straight(320).mark("The Sign").straight(672).straight(576, dz=128).straight(128)
        .turn_right().straight(512).turn_left().straight(352).turn_right().straight(512).mark("Chat's CRT")
    )
    pts, cps = track.to_payload_args()
    payload = m.add_payload_system(path_points=pts, checkpoints=cps, cart_style="bomb", timer_length=300,
                                   setup_length=60, time_bonus_per_cap=240, max_speed=90.0)
    configure_payload_stages(m, payload, stages=[
        PayloadStage(blu1, red1, blu_wave_time=3.0, red_wave_time=6.0),
        PayloadStage(blu2, red2, blu_wave_time=3.0, red_wave_time=8.0, on_enter_open=(gate,)),
    ], hook_names=("A", "B"))
    return m.build()
