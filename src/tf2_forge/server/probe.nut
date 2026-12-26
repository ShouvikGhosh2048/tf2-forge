// Runs only in the disposable Forge listen-server map. The Python driver
// substitutes a nonce, expected map and validated entity names before launch.
local expected = @MAP@
if (GetMapName() != expected) return
local points = @POINTS@
local train = @TRAIN@
local round = @ROUND@
local bots = @BOTS@
local observeUntil = 0.0
local deadline = Time() + @TIMEOUT@
local phase = 0
local next = Time() + 1.0
local stage = 0
local last = 0.0
local settings = {}
function ForgeLog(text) {
    printl(@PREFIX@ + " " + text)
}
local players = function() {
    local list = []
    local p = null
    while (p = Entities.FindByClassname(p, "player")) {
        if (p != GetListenServerHost() && p.IsAlive() && (p.GetTeam() == 2 || p.GetTeam() == 3))
            list.append(p)
    }
    return list
}
local roomBounds = function(pos) {
    local rooms = "-"
    local r = null
    while (r = Entities.FindByClassname(r, "func_respawnroom")) {
        local lo = r.GetOrigin() + r.GetBoundingMins()
        local hi = r.GetOrigin() + r.GetBoundingMaxs()
        if (pos.x >= lo.x && pos.x <= hi.x && pos.y >= lo.y && pos.y <= hi.y &&
            pos.z >= lo.z - 1 && pos.z <= hi.z) {
            rooms += "," + r.GetTeam() + "=" + r.GetName()
        }
    }
    return rooms
}
local finish = function(result) {
    phase = -1
    SendToConsole("tf_bot_kick all")
    SendToConsole("bot_kick all")
    foreach (key, value in settings) Convars.SetValue(key, value)
    SendToConsole("sv_cheats 0")
    ForgeLog(result)
    return -1
}
local tick = function() {
    if (phase == -1) return -1
    if (Time() > deadline) return finish("FAIL timeout " + phase)
    if (Time() < next) return 0.15
    local host = GetListenServerHost()
    if (!host) return 0.25
    if (phase == 0) {
        foreach (key, val in {mp_teams_unbalance_limit=0, mp_autoteambalance=0,
                              mp_disable_respawn_times=1, tf_bot_quota=0, mp_allowspectators=1}) {
            settings[key] <- Convars.GetStr(key)
            Convars.SetValue(key, val)
        }
        SendToConsole("jointeam spectator")
        if (bots) {
            SendToConsole("tf_bot_add 4 red")
            SendToConsole("tf_bot_add 4 blue")
        } else {
            SendToConsole("bot -team red -class soldier -name ForgeRed")
            SendToConsole("bot -team blue -class heavy -name ForgeBlue")
        }
        ForgeLog("JOIN")
        phase = 1
        next = Time() + 3.0
    } else if (phase == 1) {
        SendToConsole("mp_waitingforplayers_cancel 1")
        phase = 2
        next = Time() + 5.0
    } else if (phase == 7) {
        if (Time() >= observeUntil) return finish("DONE")
        local cart = Entities.FindByName(null, train)
        if (!cart) return finish("FAIL missing_cart")
        ForgeLog("CART 0 " + cart.GetOrigin().ToKVString())
        foreach (p in players()) {
            local pos = p.GetOrigin()
            ForgeLog("BOT " + p.GetTeam() + " " + p.entindex() + " " + pos.ToKVString() + " " + Time() + " " + roomBounds(pos))
        }
        return 1.0
    } else if (phase == 2 || phase == 4) {
        local group = players()
        local red = false, blu = false
        foreach (p in group) {
            if (p.GetTeam() == 2) red = true
            if (p.GetTeam() == 3) blu = true
        }
        if (!red || !blu) return 0.25
        if (bots) {
            local timer = Entities.FindByClassname(null, "team_round_timer")
            if (timer && NetProps.GetPropInt(timer, "m_nState") == 0)
                EntFireByHandle(timer, "SetTime", "2", 0.0, null, null)
            observeUntil = Time() + 40
            phase = 7
            return 0.1
        }
        foreach (p in group) {
            local pos = p.GetOrigin()
            ForgeLog("SPAWN " + stage + " " + p.GetTeam() + " " + p.GetPlayerClass() + " " + pos.ToKVString() + " " + Time() + " " + roomBounds(pos))
        }
        if (!round || phase == 4) return finish("DONE")
        if (stage == 0) {
            local timer = Entities.FindByClassname(null, "team_round_timer")
            if (timer && NetProps.GetPropInt(timer, "m_nState") == 0)
                EntFireByHandle(timer, "SetTime", "2", 0.0, null, null)
        }
        phase = 3
        next = Time() + 3.0
    } else if (phase == 3) {
        local cp = Entities.FindByName(null, points[stage])
        if (!cp) return finish("FAIL missing_checkpoint")
        if (cp.GetTeam() == 3) {
            stage++
            ForgeLog("CAP " + stage)
            if (stage == points.len()) {
                phase = 5
                next = Time() + 1.0
            } else {
                phase = 6
                next = Time() + 1.5
            }
            return 0.2
        }
        // Deliberately assisted push. Spawn witnesses are collected before
        // the first reposition and after each intervening respawn.
        local cart = Entities.FindByName(null, train)
        if (!cart) return finish("FAIL missing_cart")
        local here = cart.GetOrigin()
        if (Time() - last > 1.0) {
            ForgeLog("CART " + stage + " " + here.ToKVString())
            last = Time()
        }
        foreach (p in players()) {
            if (p.GetTeam() == 3) {
                p.SetAbsOrigin(here + Vector(0, 0, @HEIGHT@))
                p.SetAbsVelocity(Vector(0, 0, 0))
            }
        }
    } else if (phase == 6) {
        foreach (p in players()) p.ForceRespawn()
        phase = 2
        next = Time() + 1.0
    } else if (phase == 5) {
        local cp = Entities.FindByName(null, points[0])
        if (cp && cp.GetTeam() == 2) {
            ForgeLog("RESET")
            phase = 4
            next = Time() + 1.5
        }
    }
    return 0.12
}
local world = Entities.FindByClassname(null, "worldspawn")
world.ValidateScriptScope()
world.GetScriptScope().ForgeTick <- function() {
    try {
        return tick()
    } catch (problem) {
        return finish("FAIL " + problem)
    }
}
ForgeLog("START " + expected)
AddThinkToEnt(world, "ForgeTick")
