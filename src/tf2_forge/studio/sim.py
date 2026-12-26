"""Approximate selected Payload I/O, doors and movers for offline analysis and review."""

import collections
import heapq
import math

import numpy as np

from .bsp import BSP

SEP = "\x1b"
MOVERS = {"func_door", "func_door_rotating", "func_movelinear", "func_water_analog"}

COMMON = {
    "kill",
    "killhierarchy",
    "setparent",
    "clearparent",
    "addoutput",
    "fireuser1",
    "fireuser2",
    "setparentattachment",
}
INPUTS = {
    "logic_relay": {"trigger", "enable", "disable", "toggle", "cancelpending"},
    "logic_branch": {"setvalue", "setvaluetest", "test", "toggle", "toggletest"},
    "logic_case": {"invalue", "pickrandom", "pickrandomshuffle"},
    "logic_timer": {"enable", "disable", "toggle", "firetimer", "resettimer"},
    "func_door": {"open", "close", "toggle", "lock", "unlock"},
    "func_door_rotating": {"open", "close", "toggle", "lock", "unlock"},
    "func_movelinear": {"open", "close", "setspeed", "setposition"},
    "func_water_analog": {"open", "close", "setspeed", "setposition"},
    "func_breakable": {"break", "sethealth", "addhealth", "removehealth"},
    "func_brush": {"enable", "disable", "toggle", "color", "alpha", "skin"},
    "prop_dynamic": {
        "enable",
        "disable",
        "turnon",
        "turnoff",
        "skin",
        "setanimation",
        "setdefaultanimation",
        "setbodygroup",
    },
    "ambient_generic": {"playsound", "stopsound", "togglesound", "volume", "fadein", "fadeout", "pitch"},
    "env_sprite": {"showsprite", "hidesprite", "togglesprite"},
    "env_shake": {"startshake", "stopshake"},
    "env_spark": {"sparkonce", "startspark", "stopspark"},
    "info_particle_system": {"start", "stop"},
    "trigger_hurt": {"enable", "disable", "toggle", "setdamage"},
    "trigger_multiple": {"enable", "disable", "toggle"},
    "trigger_capture_area": {"enable", "disable", "toggle", "setteamcancap", "setcontrolpoint", "capturecurrentcp"},
    "path_track": {"enablepath", "disablepath", "enablealternatepath", "disablealternatepath", "inpass"},
    "func_tracktrain": {
        "stop",
        "startforward",
        "startbackward",
        "resume",
        "setspeed",
        "setspeeddir",
        "setspeeddiraccel",
        "setspeedreal",
        "setmaxspeed",
    },
    "filter_activator_name": {"testactivator"},
    "team_train_watcher": {"setspeedforwardmodifier", "setnumtraincappers", "setstartnode", "settrain"},
    "team_control_point": {"setowner", "showmodel", "hidemodel", "roundactivate", "setlocked", "setunlocktime"},
    "team_control_point_master": {
        "setwinner",
        "roundspawn",
        "roundactivate",
        "setwinnerandforcecaps",
        "setcaplayoutcustompositionx",
    },
    "team_round_timer": {
        "addteamtime",
        "settime",
        "addtime",
        "pause",
        "resume",
        "restart",
        "enable",
        "disable",
        "setmaxtime",
        "setsetuptime",
        "showinhud",
    },
    "game_round_win": {"roundwin", "setteam"},
    "tf_gamerules": {
        "setredteamrespawnwavetime",
        "setblueteamrespawnwavetime",
        "addredteamrespawnwavetime",
        "addblueteamrespawnwavetime",
        "setredteamrole",
        "setblueteamrole",
        "setredteamgoalstring",
        "setblueteamgoalstring",
        "setrequiredobservertarget",
        "setstalemateontimelimit",
        "playvored",
        "playvoblue",
        "playvo",
        "handlemapevent",
    },
    "env_tonemap_controller": {
        "setbloomscale",
        "setautoexposuremin",
        "setautoexposuremax",
        "usedefaultautoexposure",
        "usedefaultbloomscale",
        "settonemaprate",
    },
    "info_player_teamspawn": {"enable", "disable", "toggle", "setteam", "roundspawn"},
    "func_regenerate": {"enable", "disable", "toggle", "setteam"},
    "trigger_teleport": {"enable", "disable", "toggle"},
    "func_respawnroom": {
        "setteam",
        "enable",
        "disable",
        "setactive",
        "setinactive",
        "toggleactive",
        "roundactivate",
    },
    "func_respawnroomvisualizer": {"enable", "disable", "toggle", "setsolid"},
    "info_observer_point": {"enable", "disable"},
    "func_nav_blocker": {"blocknav", "unblocknav"},
    "tf_point_nav_interface": {"recomputeblockers"},
    "func_areaportal": {"open", "close", "toggle"},
}


def rot(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    m = np.eye(4)
    if axis == "x":
        m[1:3, 1:3] = [[c, -s], [s, c]]
    elif axis == "y":
        m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    else:
        m[:2, :2] = [[c, -s], [s, c]]
    return m


def shift(v):
    m = np.eye(4)
    m[:3, 3] = v
    return m


def direction(angles):
    p, y = (math.radians(float(a)) for a in angles.split()[:2])
    return np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)])


class Node:
    """One live entity."""

    def __init__(self, i, e):
        self.i, self.e, self.cls = i, e, e.cls
        self.name = e.get("targetname", "").lower()
        self.on = e.get("startdisabled", "0") != "1"
        self.alive = True
        self.locked = e.get("startlocked", "0") == "1"
        self.out = []
        for k, v in e.kv:
            p = v.split(SEP) if SEP in v else v.split(",")
            if k.lower().startswith("on") and len(p) >= 5:
                self.out.append(
                    [
                        k.lower(),
                        p[0].lower(),
                        p[1].lower(),
                        ",".join(p[2:-2]),
                        float(p[-2] or 0),
                        int(float(p[-1] or -1)),
                    ]
                )
        self.parent = e.get("parentname", "").lower()
        self.frac = 0.0  # 0 = closed / authored start, 1 = open
        self.move = None  # (t0, f0, t1, f1)
        if self.cls == "func_door_rotating" and e.get("spawnpos", "0") == "1":
            self.frac = 1.0
        if self.cls in ("func_movelinear", "func_water_analog"):
            self.frac = float(e.get("startposition", 0) or 0)
        if self.cls == "env_sprite":
            self.on = (int(float(e.get("spawnflags", 0))) & 1) == 1
        if self.cls == "info_particle_system":
            self.on = e.get("start_active", "0") == "1"
        if self.cls == "ambient_generic":
            self.on = (int(float(e.get("spawnflags", 0))) & 16) == 0
        if self.cls == "path_track":
            self.on = (int(float(e.get("spawnflags", 0))) & 1) == 0
        self.value = e.get("initialvalue", "0")
        self.skin = int(float(e.get("skin", 0) or 0))
        self.team = e.get("point_default_owner", "0") if self.cls == "team_control_point" else e.get("teamnum", "0")


class Sim:
    def __init__(self, bsp, log=False):
        self.bsp = BSP(bsp) if isinstance(bsp, str) else bsp
        self.nodes = [Node(i, e) for i, e in enumerate(self.bsp.entities())]
        self.by = collections.defaultdict(list)
        for n in self.nodes:
            if n.name:
                self.by[n.name].append(n)
        self.models = self.bsp.models()
        self.t = 0.0
        self.q, self.seq = [], 0
        self.trace, self.problems = [], []
        self.verbose = log
        self.train = None
        self.current_cp = None
        self.captured, self.won = [], None
        self.waves, self.timer = {}, []
        self.modifier = 1.0
        for n in self.nodes:
            if n.cls == "trigger_capture_area":
                self.current_cp = n.e.get("area_cap_point", "").lower()
            if n.cls == "logic_auto":
                self.fire(n, "onmapspawn")
                self.fire(n, "onmultinewround")
        self.run(0.0)

    def active_spawns(self):
        """The live probe and graph must predict from the same round state."""
        teams = {"2": [], "3": []}
        for n in self.nodes:
            if n.cls != "info_player_teamspawn" or not n.alive or not n.on or n.team not in teams:
                continue
            if n.e.get("matchsummary", "0").strip() not in ("", "0"):
                continue
            assoc = n.e.get("controlpoint", "").lower()
            if assoc:
                cp = next((p for p in self.find(assoc) if p.cls == "team_control_point"), None)
                if cp and cp.team != n.team:
                    continue
            teams[n.team].append(n)
        return teams

    # -- lookup ------------------------------------------------------------------------------------------------------------
    def find(self, name):
        name = name.lower()
        if name.endswith("*"):
            return [n for n in self.nodes if n.name.startswith(name[:-1]) and n.alive]
        return [n for n in self.by.get(name, []) if n.alive]

    # -- queue -------------------------------------------------------------------------------------------------------------
    def push(self, delay, target, inp, param="", src=""):
        self.seq += 1
        heapq.heappush(self.q, (self.t + delay, self.seq, target, inp, param, src))

    def fire(self, n, output):
        for o in n.out:
            if o[0] == output.lower() and o[5] != 0:
                if o[5] > 0:
                    o[5] -= 1
                self.push(o[4], o[1], o[2], o[3], n.name or n.cls)

    def run(self, until):
        remaining = 100000
        while self.q and self.q[0][0] <= until + 1e-9:
            remaining -= 1
            if remaining < 0:
                raise ValueError("Exceeded the I/O simulation budget (cyclic outputs?)")
            t, _, target, inp, param, src = heapq.heappop(self.q)
            self.t = t
            if target == "!call" and callable(param):
                param()
                continue
            hit = self.find(target)
            if not hit:
                if target not in ("!activator", "!self", "!caller"):
                    self.problems.append(f"{t:.2f} {src} -> {target}.{inp}: no such entity")
                continue
            self.trace.append((round(t, 3), src, target, inp, param))
            if self.verbose:
                print(f"{t:8.2f}  {src!s:24} {target}.{inp}({param})")
            for n in hit:
                self.input(n, inp, param)
        self.t = until

    # -- inputs -------------------------------------------------------------------------------------------------------------
    def input(self, n, inp, param):
        c = n.cls
        if inp not in COMMON and inp not in INPUTS.get(c, ()):
            self.problems.append(f"{self.t:.2f} {n.name} ({c}) has no input {inp}")
            return
        if inp in ("kill", "killhierarchy"):
            self.kill(n)
        elif inp == "clearparent":
            n.frozen = self.matrix(n)
            n.parent = ""
        elif c == "filter_activator_name" and inp == "testactivator" and self.train:
            match = self.train["node"].name == n.e.get("filtername", "").lower()
            self.fire(n, "onpass" if match else "onfail")
        elif c == "logic_relay":
            if inp == "trigger" and n.on:
                self.fire(n, "ontrigger")
                if int(float(n.e.get("spawnflags", 0))) & 1:
                    n.alive = False  # once only: the relay removes itself, queued outputs still run
            elif inp in ("enable", "disable"):
                n.on = inp == "enable"
        elif c == "logic_branch":
            if inp.startswith("setvalue"):
                n.value = param
            if inp.endswith("test"):
                self.fire(n, "ontrue" if n.value not in ("0", "") else "onfalse")
        elif c in MOVERS and inp in ("lock", "unlock"):
            n.locked = inp == "lock"
        elif c in MOVERS and inp in ("open", "close"):
            self.start_move(n, 1.0 if inp == "open" else 0.0)
        elif c == "func_breakable" and inp == "break":
            self.fire(n, "onbreak")
            n.alive = False
        elif inp in ("toggle", "toggleactive"):
            n.on = not n.on
        elif inp in (
            "enable",
            "setactive",
            "turnon",
            "showsprite",
            "start",
            "playsound",
            "enablepath",
            "startspark",
        ):
            n.on = True
        elif (
            inp in ("disable", "setinactive", "turnoff", "hidesprite", "stop", "stopsound", "disablepath", "stopspark")
            and c != "func_tracktrain"
        ):
            n.on = False
        elif c == "func_nav_blocker":
            n.on = inp == "blocknav"
        elif inp == "skin":
            n.skin = int(param)
        elif inp == "setteam":
            n.team = param
        elif inp == "setspeedforwardmodifier":
            self.modifier = float(param)
        elif inp == "setcontrolpoint":
            self.current_cp = param.lower()
        elif inp == "capturecurrentcp":
            cp = self.current_cp
            self.captured.append((round(self.t, 2), cp))
            for m in self.find(cp):
                m.team = "3"
                self.fire(m, "oncapteam2")
        elif inp == "setowner":
            n.team = param
        elif inp == "addteamtime":
            self.timer.append((round(self.t, 2), param))
        elif inp.endswith("respawnwavetime"):
            self.waves[inp] = param
        elif inp == "roundwin":
            self.won = (round(self.t, 2), n.e.get("teamnum"))

    def kill(self, n):
        n.alive = False
        for m in self.nodes:
            if m.alive and n.name and m.parent == n.name:
                self.kill(m)

    # -- movement -----------------------------------------------------------------------------------------------------------
    def travel(self, n):
        e = n.e
        if n.cls == "func_door_rotating":
            return float(e.get("distance", 90))
        if n.cls == "func_door":
            m = self.models[int(e["model"][1:])]
            size = (
                m["maxs"].astype(float) - m["mins"]
            )  # the engine grows the bounds by one unit at each side and takes off 2 again
            return abs(float(np.abs(direction(e.get("movedir", "0 0 0"))) @ size)) - float(e.get("lip", 0) or 0)
        return float(e.get("movedistance", 0))

    def duration(self, n):
        return self.travel(n) / max(1e-3, float(n.e.get("speed", 100)))

    def fraction(self, n, t=None):
        t = self.t if t is None else t
        if n.move is None:
            return n.frac
        t0, f0, t1, f1 = n.move
        if t >= t1:
            return f1
        return f0 + (f1 - f0) * (t - t0) / max(1e-6, t1 - t0)

    def start_move(self, n, goal):
        # A same-tick reversal must cancel the pending move, even before the door has moved.
        destination = n.move[3] if n.move is not None else n.frac
        if abs(goal - destination) < 1e-6:
            return
        f = self.fraction(n)
        self.fire(n, "onopen" if goal else "onclose")
        d = self.duration(n) * abs(goal - f)
        n.move = (self.t, f, self.t + d, goal)

        def done(n=n, mv=n.move):
            if n.alive and n.move == mv:
                n.frac, n.move = goal, None
                self.fire(n, "onfullyopen" if goal else "onfullyclosed")

        self.push(d, "!call", "", done)

    def own(self, n):
        """Motion of the entity itself relative to its authored pose."""
        e = n.e
        if n.cls in MOVERS:
            f = self.fraction(n)
            if f == 0:
                return None
            if n.cls == "func_door_rotating":
                fl = int(float(e.get("spawnflags", 0)))
                ax = "x" if fl & 64 else "y" if fl & 128 else "z"
                o = np.array(e.origin)
                return shift(o) @ rot(ax, self.travel(n) * f * (-1 if fl & 2 else 1)) @ shift(-o)
            return shift(direction(e.get("movedir", "0 0 0")) * self.travel(n) * f)
        if self.train is not None and n is self.train["node"]:
            return self.train["matrix"]
        return None

    def matrix(self, n, ancestors=()):
        if n.i in ancestors:
            raise ValueError(f"Cyclic parent relationship at {n.name}")
        if hasattr(n, "frozen"):
            return n.frozen
        m = self.own(n)
        if n.parent:
            ps = self.by.get(n.parent, [])
            if ps:
                q = self.matrix(ps[0], ancestors + (n.i,))
                if q is not None:
                    m = q if m is None else q @ m
        return m

    def visible(self, n):
        if not n.alive:
            return False
        if n.cls in ("func_brush", "prop_dynamic", "env_sprite"):
            return n.on
        return True

    def solid(self, n):
        """Can players bump into it? A func_brush may be told never to be solid (1) or to stay solid when it is switched off (2)."""
        if n.cls == "func_brush" and n.alive and n.e.get("solidity", "0") != "0":
            return n.e["solidity"] == "2"
        return self.visible(n)

    def setup_over(self):
        """The setup time runs out."""
        for n in self.nodes:
            if n.cls == "team_round_timer":
                self.fire(n, "onsetupfinished")

    # -- the train ------------------------------------------------------------------------------------------------------------
    def watcher(self):
        return next(n for n in self.nodes if n.cls == "team_train_watcher" and n.on)

    def chain(self, start=None):
        start = start or self.watcher().e["start_node"].lower()
        out, cur, seen = [], self.by[start][0], set()
        while cur is not None and cur.i not in seen:
            out.append(cur)
            seen.add(cur.i)
            nx = self.by.get(cur.e.get("target", "").lower(), [])
            cur = nx[0] if nx else None
        return out

    def ride(self, speed=90.0, stop_after=None, until=1e9, start_time=0.0, on_node=None):
        """Push the cart from the first node; waits at disabled nodes. Returns [(time, node)]."""
        ch = self.chain()
        tr = self.find(self.watcher().e["train"])[0]
        base = np.array(ch[0].e.origin)
        times = []
        t = start_time
        self.run(t)
        d0 = np.array(ch[1].e.origin) - base
        head0 = math.degrees(math.atan2(d0[1], d0[0]))
        for i, n in enumerate(ch):
            if i:
                a, b = np.array(ch[i - 1].e.origin), np.array(n.e.origin)
                waited = 0
                while not n.on:
                    self.run(self.t + 0.1)
                    waited += 0.1
                    if waited > 120:
                        self.problems.append(f"cart stuck before {n.name}")
                        return times
                if speed * self.modifier <= 0:
                    raise ValueError("Cannot predict motion at non-positive cart speed")
                t = float(max(t, self.t) + np.linalg.norm(b - a) / (speed * self.modifier))
                self.run(t)
            d = (np.array(ch[i + 1].e.origin) - np.array(n.e.origin)) if i + 1 < len(ch) else d0
            d0 = d
            yaw, pitch = (
                math.degrees(math.atan2(d[1], d[0])),
                -math.degrees(math.atan2(d[2], math.hypot(d[0], d[1]))),
            )
            p = np.array(n.e.origin)
            o = np.array(tr.e.origin)
            self.train = {
                "node": tr,
                "matrix": shift(p + [0, 0, 1]) @ rot("z", yaw) @ rot("y", pitch) @ rot("z", -head0) @ shift(-o),
                "pos": p,
            }
            times.append((round(t, 2), n.name))
            self.fire(n, "onpass")
            self.run(t)
            if on_node:
                on_node(self, n, t)
            if n.name == self.watcher().e["goal_node"].lower() or (stop_after and n.name == stop_after):
                break
            if not tr.alive or t > until:
                break
        return times
