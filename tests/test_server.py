"""Unit tests for Source RCON client, automated .nav state machine, and dedicated server manager."""

from __future__ import annotations

import contextlib
import json
import math
import os
import socket
import struct
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

from tf2_forge.cli import build_parser, main as cli_main
from tf2_forge.config import TF2Install
from tf2_forge.server.dedicated import (
    ManagedServerState,
    _redact_command,
    get_server_status,
    load_server_state,
    resolve_rcon_target,
    save_server_state,
    start_dedicated_server,
    stop_dedicated_server,
    sync_map_to_dedicated_server,
)
from tf2_forge.server.launcher import _check_nav_status, _redact_secret, launch_or_reload_map
from tf2_forge.server.nav import NAV_MAGIC, _wait_for_valid_nav_file, generate_nav_mesh, inspect_nav_file
from tf2_forge.server.rcon import (
    SERVERDATA_AUTH,
    SERVERDATA_AUTH_RESPONSE,
    SERVERDATA_EXECCOMMAND,
    SERVERDATA_RESPONSE_VALUE,
    RCONAuthError,
    RCONClient,
    RCONPacket,
    parse_status_output,
    rcon_exec,
)


def _build_nav_bytes(
    *,
    version: int = 16,
    sub_version: int = 2,
    save_bsp_size: int = 123456,
    is_analyzed: bool = True,
    places: tuple[str, ...] = ("Spawn", "Mid"),
    has_unnamed_areas: bool = True,
    area_count: int = 42,
) -> bytes:
    buf = bytearray()
    buf.extend(struct.pack("<II", NAV_MAGIC, version))
    if version >= 10:
        buf.extend(struct.pack("<I", sub_version))
    if version >= 4:
        buf.extend(struct.pack("<I", save_bsp_size))
    if version >= 14:
        buf.extend(struct.pack("<B", 1 if is_analyzed else 0))
    if version >= 5:
        buf.extend(struct.pack("<H", len(places)))
        for place in places:
            encoded = place.encode("ascii") + b"\x00"
            buf.extend(struct.pack("<H", len(encoded)))
            buf.extend(encoded)
        if version > 11:
            buf.extend(struct.pack("<B", 1 if has_unnamed_areas else 0))
    buf.extend(struct.pack("<I", area_count))
    return bytes(buf)


SAMPLE_STATUS_OUTPUT = """hostname: TF2 Forge Local Server
version : 9876543/24 9876543 secure
udp/ip  : 127.0.0.1:27015  (public ip: 127.0.0.1)
map     : koth_forge_arena at: 0 x, 0 y, 0 z
players : 1 humans, 2 bots (24 max)
# userid name                uniqueid            connected ping loss state
#      2 "ForgePlayer"       [U:1:123456]        01:23       5    0 active
#      3 "ScoutBot"          BOT                                      active
#      4 "SoldierBot"        BOT                                      active
"""


class _FakeSourceRCONServer:
    """Minimal multi-packet Source RCON server over loopback TCP for deterministic tests."""

    def __init__(self, password: str = "secret", responses: dict[str, list[bytes]] | None = None) -> None:
        self.password = password
        self.responses = responses or {}
        self.commands_received: list[str] = []
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self.port = self._sock.getsockname()[1]
        self._sock.listen(5)
        self._sock.settimeout(0.2)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def __enter__(self) -> _FakeSourceRCONServer:
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)

    def _recv_exact(self, conn: socket.socket, n: int) -> bytes | None:
        buf = bytearray()
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf)

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_client, args=(conn,), daemon=True).start()

    def _handle_client(self, conn: socket.socket) -> None:
        with conn:
            conn.settimeout(2.0)
            authed = False
            while not self._stop.is_set():
                try:
                    hdr = self._recv_exact(conn, 4)
                    if hdr is None:
                        return
                    (size,) = struct.unpack("<i", hdr)
                    payload = self._recv_exact(conn, size)
                    if payload is None:
                        return
                except OSError:
                    return

                pkt = RCONPacket.decode(payload)
                if pkt.packet_type == SERVERDATA_AUTH:
                    # Source sends an empty SERVERDATA_RESPONSE_VALUE before SERVERDATA_AUTH_RESPONSE.
                    conn.sendall(RCONPacket(pkt.packet_id, SERVERDATA_RESPONSE_VALUE, b"").encode())
                    if pkt.body.decode("utf-8", errors="ignore") == self.password:
                        authed = True
                        conn.sendall(RCONPacket(pkt.packet_id, SERVERDATA_AUTH_RESPONSE, b"").encode())
                    else:
                        conn.sendall(RCONPacket(-1, SERVERDATA_AUTH_RESPONSE, b"").encode())
                elif pkt.packet_type == SERVERDATA_EXECCOMMAND and authed:
                    cmd = pkt.body.decode("utf-8", errors="replace")
                    self.commands_received.append(cmd)
                    if cmd.strip().lower() == "quit":
                        return
                    chunks = self.responses.get(cmd, [f"ok:{cmd}\n".encode("utf-8")])
                    for chunk in chunks:
                        conn.sendall(RCONPacket(pkt.packet_id, SERVERDATA_RESPONSE_VALUE, chunk).encode())
                elif pkt.packet_type == SERVERDATA_RESPONSE_VALUE and authed:
                    # Standard Source sentinel mirror + 0x00010000 terminator packet.
                    conn.sendall(RCONPacket(pkt.packet_id, SERVERDATA_RESPONSE_VALUE, b"").encode())
                    conn.sendall(
                        RCONPacket(pkt.packet_id, SERVERDATA_RESPONSE_VALUE, b"\x00\x01\x00\x00").encode()
                    )


class TestSourceRCON(unittest.TestCase):
    def test_auth_multipacket_and_empty_responses(self) -> None:
        responses = {
            "status": [SAMPLE_STATUS_OUTPUT[:120].encode("utf-8"), SAMPLE_STATUS_OUTPUT[120:].encode("utf-8")],
            "sv_cheats 1": [b""],
        }
        with _FakeSourceRCONServer(password="tf2_secret", responses=responses) as srv:
            with RCONClient("127.0.0.1", srv.port, "tf2_secret", timeout=3.0) as client:
                status = client.get_status()
                self.assertEqual(status.hostname, "TF2 Forge Local Server")
                self.assertEqual(status.map_name, "koth_forge_arena")
                self.assertEqual(status.humans, 1)
                self.assertEqual(status.bots, 2)
                self.assertEqual(status.max_players, 24)
                self.assertEqual(len(status.players), 3)
                self.assertFalse(status.players[0].is_bot)
                self.assertEqual(status.players[0].ping, 5)
                self.assertTrue(status.players[1].is_bot)

                # Empty output completes immediately via sentinel without waiting for socket timeout.
                t0 = time.monotonic()
                empty = client.execute("sv_cheats 1")
                self.assertEqual(empty, "")
                self.assertLess(time.monotonic() - t0, 1.0)

                # `quit` closes the socket cleanly.
                self.assertEqual(client.execute("quit"), "")
                self.assertFalse(client.connected)
                self.assertFalse(client.authenticated)

    def test_rcon_timeout_validation_rejects_non_finite(self) -> None:
        with self.assertRaises(ValueError):
            RCONClient("127.0.0.1", 27015, "pw", timeout=math.nan)
        with self.assertRaises(ValueError):
            RCONClient("127.0.0.1", 27015, "pw", timeout=math.inf)

    def test_bad_password_raises_auth_error_and_rcon_exec_diagnostic(self) -> None:
        with _FakeSourceRCONServer(password="correct_pw") as srv:
            with self.assertRaises(RCONAuthError):
                with RCONClient("127.0.0.1", srv.port, "wrong_pw", timeout=2.0):
                    pass

            res = rcon_exec("status", host="127.0.0.1", port=srv.port, password="wrong_pw", timeout=2.0)
            self.assertFalse(res.ok)
            self.assertEqual(res.diagnostics[0].code, "RCON_AUTH_FAILED")

    def test_parse_status_output_direct(self) -> None:
        st = parse_status_output(SAMPLE_STATUS_OUTPUT)
        self.assertEqual(st.map_name, "koth_forge_arena")
        self.assertEqual(st.humans, 1)
        self.assertEqual(st.bots, 2)
        self.assertEqual([p.name for p in st.players], ["ForgePlayer", "ScoutBot", "SoldierBot"])


class TestNavInspectionAndStateMachine(unittest.TestCase):
    def test_inspect_nav_header_and_launcher_nav_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "TF2"
            maps_dir = root / "tf" / "maps"
            maps_dir.mkdir(parents=True)
            install = TF2Install(root=root)

            bsp = maps_dir / "koth_test.bsp"
            bsp.write_bytes(b"VBSP" + b"\x00" * 996)  # 1000 bytes

            # Missing nav
            self.assertEqual(_check_nav_status(install, "koth_test", bsp, bots=4)[0].code, "NAV_MISSING")

            # Corrupt nav
            nav = maps_dir / "koth_test.nav"
            nav.write_bytes(b"NOTANAVFILE123456789")
            with self.assertRaises(ValueError):
                inspect_nav_file(nav)
            self.assertEqual(_check_nav_status(install, "koth_test", bsp, bots=4)[0].code, "NAV_INVALID")

            # Empty nav (0 areas)
            nav.write_bytes(_build_nav_bytes(save_bsp_size=1000, area_count=0))
            self.assertEqual(_check_nav_status(install, "koth_test", bsp, bots=4)[0].code, "NAV_EMPTY")

            # Stale nav (BSP size mismatch)
            nav.write_bytes(_build_nav_bytes(save_bsp_size=999, area_count=30))
            self.assertEqual(_check_nav_status(install, "koth_test", bsp, bots=4)[0].code, "NAV_POSSIBLY_STALE")

            # Fresh valid nav
            nav.write_bytes(_build_nav_bytes(save_bsp_size=1000, area_count=64, places=("RedSpawn", "Mid")))
            info = inspect_nav_file(nav)
            self.assertEqual(info.version, 16)
            self.assertEqual(info.sub_version, 2)
            self.assertEqual(info.save_bsp_size, 1000)
            self.assertTrue(info.is_analyzed)
            self.assertEqual(info.place_count, 2)
            self.assertEqual(info.area_count, 64)
            self.assertTrue(info.matches_bsp(bsp))
            self.assertEqual(_check_nav_status(install, "koth_test", bsp, bots=4), [])

    def test_generate_nav_up_to_date_and_hijack_and_backup_restore(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "TF2"
            maps_dir = root / "tf" / "maps"
            (root / "tf" / "cfg").mkdir(parents=True)
            maps_dir.mkdir(parents=True)
            (root / "tf_win64.exe").write_bytes(b"")
            log_path = root / "tf" / "console.log"
            log_path.write_text("", encoding="utf-8")
            install = TF2Install(root=root)

            bsp = maps_dir / "koth_test.bsp"
            bsp.write_bytes(b"X" * 2048)
            nav = maps_dir / "koth_test.nav"
            old_bytes = _build_nav_bytes(save_bsp_size=2048, area_count=12)
            nav.write_bytes(old_bytes)

            # Fast path: already up to date when force=False
            res_skip = generate_nav_mesh(install, "koth_test", force=False)
            self.assertTrue(res_skip.ok)
            self.assertEqual(res_skip.state, "up_to_date")
            self.assertEqual(res_skip.nav_info.area_count if res_skip.nav_info else 0, 12)

            # Force regeneration via hijack: fake TF2 writes console phases + new .nav file
            new_bytes = _build_nav_bytes(save_bsp_size=2048, area_count=88)
            copy_dest = Path(tmp) / "build_copy" / "koth_test.nav"

            def _fake_send(_install: TF2Install, cmds: list[str]) -> Path:
                if "nav_generate" in cmds:
                    for command in ("tf_bot_quota 0", "tf_bot_kick all", "bot_kick all"):
                        self.assertLess(cmds.index(command), cmds.index("nav_generate"))
                    with log_path.open("a", encoding="utf-8") as f:
                        f.write("Sampling walkable space...\nCreating navigation areas...\nAnalyzing...\n")
                        f.write("Navigation map 'maps/koth_test.nav' saved.\n")
                    nav.write_bytes(new_bytes)
                cfg = root / "tf" / "cfg" / "fake_nav.cfg"
                cfg.write_text("", encoding="ascii")
                return cfg

            with patch("tf2_forge.server.nav.is_tf2_running", return_value=True), patch(
                "tf2_forge.server.nav.tf2_hijack_lock", side_effect=lambda **_: contextlib.nullcontext()
            ), patch("tf2_forge.server.nav._send_hijack_cfg", side_effect=_fake_send), patch(
                "tf2_forge.server.nav.time.sleep", return_value=None
            ):
                res = generate_nav_mesh(
                    install,
                    "koth_test",
                    force=True,
                    reload_map=False,
                    timeout=10.0,
                    copy_to=copy_dest,
                )
            self.assertTrue(res.ok)
            self.assertEqual(res.state, "done")
            self.assertEqual(res.nav_info.area_count if res.nav_info else 0, 88)
            self.assertIn("sampling", res.observed_phases)
            self.assertIn("saved", res.observed_phases)
            self.assertTrue(copy_dest.is_file())

            # Failure restores backed-up .nav even when a partial/corrupt replacement was written
            def _fake_fail_send(_install: TF2Install, cmds: list[str]) -> Path:
                if "nav_generate" in cmds:
                    nav.write_bytes(b"PARTIAL_CORRUPT_NAV")
                    with log_path.open("a", encoding="utf-8") as f:
                        f.write("No valid walkable seed positions.\n")
                cfg = root / "tf" / "cfg" / "fake_fail.cfg"
                cfg.write_text("", encoding="ascii")
                return cfg

            with patch("tf2_forge.server.nav.is_tf2_running", return_value=True), patch(
                "tf2_forge.server.nav.tf2_hijack_lock", side_effect=lambda **_: contextlib.nullcontext()
            ), patch("tf2_forge.server.nav._send_hijack_cfg", side_effect=_fake_fail_send), patch(
                "tf2_forge.server.nav.time.sleep", return_value=None
            ):
                res_fail = generate_nav_mesh(install, "koth_test", force=True, reload_map=False, timeout=5.0)
            self.assertFalse(res_fail.ok)
            self.assertEqual(res_fail.state, "failed")
            self.assertEqual(res_fail.diagnostics[0].code, "NAV_GENERATE_FAILED")
            # Original 88-area nav file must be restored over the corrupt replacement!
            self.assertTrue(nav.is_file())
            self.assertEqual(inspect_nav_file(nav).area_count, 88)
            self.assertEqual(list(maps_dir.glob("*.forge_bak_*")), [])

    def test_generate_nav_via_rcon(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "TF2"
            maps_dir = root / "tf" / "maps"
            maps_dir.mkdir(parents=True)
            install = TF2Install(root=root)

            bsp = maps_dir / "koth_forge_arena.bsp"
            bsp.write_bytes(b"B" * 4096)
            nav = maps_dir / "koth_forge_arena.nav"

            responses = {
                "status": [SAMPLE_STATUS_OUTPUT.encode("utf-8")],
                "sv_cheats 1": [b""],
                "tf_bot_quota 0": [b""],
                "nav_generate": [b"Generating...\n"],
            }
            with _FakeSourceRCONServer(password="pw", responses=responses) as srv:
                def _write_nav_later() -> None:
                    time.sleep(0.15)
                    nav.write_bytes(_build_nav_bytes(save_bsp_size=4096, area_count=55))

                writer = threading.Thread(target=_write_nav_later, daemon=True)
                writer.start()
                res = generate_nav_mesh(
                    install,
                    "koth_forge_arena",
                    reload_map=False,
                    timeout=6.0,
                    rcon_host="127.0.0.1",
                    rcon_port=srv.port,
                    rcon_password="pw",
                )
                writer.join(timeout=2.0)

            self.assertTrue(res.ok)
            self.assertEqual(res.transport, "rcon")
            self.assertEqual(res.state, "done")
            self.assertEqual(res.nav_info.area_count if res.nav_info else 0, 55)
            self.assertTrue(res.bsp_size_matches)

    def test_wait_for_valid_nav_file_rejects_unanalyzed_at_deadline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            nav = Path(tmp) / "koth_unanalyzed.nav"
            nav.write_bytes(_build_nav_bytes(save_bsp_size=100, is_analyzed=False, area_count=20))
            fake_clock = [0.0]

            def fake_sleep(dt: float) -> None:
                fake_clock[0] += dt

            with (
                patch("tf2_forge.server.nav.time.monotonic", side_effect=lambda: fake_clock[0]),
                patch("tf2_forge.server.nav.time.sleep", side_effect=fake_sleep),
            ):
                info, err = _wait_for_valid_nav_file(nav, timeout=1.0, poll_interval=1.0, require_analyzed=True)
                self.assertIsNone(info)
                self.assertIsNone(err)

                # Allowed when require_analyzed=False
                fake_clock[0] = 0.0
                info2, err2 = _wait_for_valid_nav_file(nav, timeout=1.0, poll_interval=1.0, require_analyzed=False)
                self.assertIsNotNone(info2)
                self.assertIsNone(err2)


class TestDedicatedServerAndCLI(unittest.TestCase):
    def test_state_redaction_and_rcon_target_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "srv.json"
            state = ManagedServerState(
                pid=9999,
                host="127.0.0.1",
                port=27020,
                rcon_password="super_secret_password",
                map_name="koth_forge_arena",
                ds_dir=tmp,
            )
            save_server_state(state, state_path)
            loaded = load_server_state(state_path)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            public = loaded.to_public_dict()
            self.assertNotIn("rcon_password", public)
            self.assertTrue(public["has_rcon_password"])

            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("TF2_FORGE_RCON_HOST", None)
                os.environ.pop("TF2_FORGE_RCON_PORT", None)
                os.environ.pop("TF2_FORGE_RCON_PASSWORD", None)
                h, p, pw = resolve_rcon_target(state_path=state_path)
                self.assertEqual((h, p, pw), ("127.0.0.1", 27020, "super_secret_password"))

                h2, p2, pw2 = resolve_rcon_target(host="10.0.0.2", port=27099, password="override", state_path=state_path)
                self.assertEqual((h2, p2, pw2), ("10.0.0.2", 27099, "override"))

    def test_start_sync_status_and_graceful_stop_dedicated_server(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "tf2_ds"
            (ds_dir / "tf" / "maps").mkdir(parents=True)
            (ds_dir / "srcds_win64.exe").write_bytes(b"")
            (ds_dir / "srcds_run").write_bytes(b"")

            src_bsp = Path(tmp) / "koth_forge_arena.bsp"
            src_bsp.write_bytes(b"BSPDATA")
            src_nav = Path(tmp) / "koth_forge_arena.nav"
            src_nav.write_bytes(_build_nav_bytes(save_bsp_size=7, area_count=10))
            state_path = Path(tmp) / "state.json"

            responses = {
                "status": [SAMPLE_STATUS_OUTPUT.encode("utf-8")],
                "changelevel koth_forge_arena": [b"Changing level...\n"],
            }
            with _FakeSourceRCONServer(password="ds_pw", responses=responses) as srv:
                fake_proc = MagicMock()
                fake_proc.pid = 424242
                running_flag = {"alive": True}

                def _fake_running(pid: int) -> bool:
                    return pid == 424242 and running_flag["alive"]

                with patch("tf2_forge.server.dedicated.subprocess.Popen", return_value=fake_proc), patch(
                    "tf2_forge.server.dedicated.is_srcds_pid_running", side_effect=_fake_running
                ):
                    start_res = start_dedicated_server(
                        "koth_forge_arena",
                        ds_dir=ds_dir,
                        bsp_path=src_bsp,
                        nav_path=src_nav,
                        host="127.0.0.1",
                        port=srv.port,
                        rcon_password="ds_pw",
                        bots=4,
                        ready_timeout=5.0,
                        log_dir=Path(tmp) / "logs",
                        state_path=state_path,
                    )
                    self.assertTrue(start_res.ok)
                    self.assertTrue(start_res.rcon_ready)
                    self.assertNotIn("ds_pw", start_res.command)
                    self.assertIn("<REDACTED>", start_res.command)
                    self.assertTrue((ds_dir / "tf" / "maps" / "koth_forge_arena.bsp").is_file())
                    self.assertTrue((ds_dir / "tf" / "maps" / "koth_forge_arena.nav").is_file())
                    cfg_text = (ds_dir / "tf" / "cfg" / "tf2_forge_server.cfg").read_text(encoding="utf-8")
                    self.assertIn("tf_bot_quota 4", cfg_text)

                    # Sync + changelevel
                    sync_res = sync_map_to_dedicated_server(
                        ds_dir,
                        "koth_forge_arena",
                        bsp_path=src_bsp,
                        rcon_host="127.0.0.1",
                        rcon_port=srv.port,
                        rcon_password="ds_pw",
                        changelevel=True,
                    )
                    self.assertTrue(sync_res["ok"])
                    self.assertTrue(sync_res["changed_level"])
                    self.assertIn("changelevel koth_forge_arena", srv.commands_received)

                    # Status
                    st_res = get_server_status(ds_dir=ds_dir, state_path=state_path)
                    self.assertTrue(st_res.managed_running)
                    self.assertTrue(st_res.rcon_connected)
                    self.assertEqual(st_res.server_status.map_name if st_res.server_status else None, "koth_forge_arena")

                    # Graceful stop via RCON `quit`
                    def _mark_exited_soon() -> None:
                        time.sleep(0.1)
                        running_flag["alive"] = False

                    t = threading.Thread(target=_mark_exited_soon, daemon=True)
                    t.start()
                    stop_res = stop_dedicated_server(timeout=3.0, state_path=state_path)
                    t.join(timeout=2.0)
                    self.assertTrue(stop_res.ok)
                    self.assertIn("quit", srv.commands_received)
                    self.assertIsNone(load_server_state(state_path))

    def test_launcher_usercon_flags_and_password_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "TF2"
            (root / "tf" / "maps").mkdir(parents=True)
            (root / "tf_win64.exe").write_bytes(b"")
            (root / "tf" / "maps" / "koth_test.bsp").write_bytes(b"BSP")
            install = TF2Install(root=root)

            with patch("tf2_forge.server.launcher.is_tf2_running", return_value=False), patch(
                "tf2_forge.server.launcher.steam_executable", return_value=None
            ), patch("tf2_forge.server.launcher.subprocess.Popen") as mock_popen:
                res = launch_or_reload_map(
                    install,
                    "koth_test",
                    rcon_password="listen_pw",
                    rcon_port=27018,
                )
            self.assertTrue(res.ok)
            self.assertIn("-usercon", res.command)
            self.assertIn("27018", res.command)
            self.assertNotIn("listen_pw", res.command)
            self.assertIn("<REDACTED>", res.command)
            called_cmd = mock_popen.call_args[0][0]
            self.assertIn("listen_pw", called_cmd)
            cfg_text = (root / "tf" / "cfg" / "tf2_forge_play.cfg").read_text(encoding="utf-8")
            self.assertIn('rcon_password "listen_pw"', cfg_text)

    def test_cli_maps_nav_inspect_and_server_rcon(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["maps", "nav", "koth_forge_arena", "--force", "--launch", "--json"])
        self.assertTrue(args.force)
        self.assertTrue(args.launch)

        s_args = parser.parse_args(["server", "rcon", "tf_bot_quota", "6", "--port", "27015", "--json"])
        self.assertEqual(s_args.rcon_command, ["tf_bot_quota", "6"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "TF2"
            maps_dir = root / "tf" / "maps"
            maps_dir.mkdir(parents=True)
            (maps_dir / "koth_demo.bsp").write_bytes(b"A" * 512)
            (maps_dir / "koth_demo.nav").write_bytes(_build_nav_bytes(save_bsp_size=512, area_count=33))

            buf = StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["--tf2-dir", str(root), "maps", "nav", "koth_demo", "--inspect-only", "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["ok"])
            self.assertTrue(payload["bsp_size_matches"])
            self.assertEqual(payload["nav_info"]["area_count"], 33)

        with _FakeSourceRCONServer(password="cli_pw", responses={"status": [SAMPLE_STATUS_OUTPUT.encode("utf-8")]}) as srv:
            buf2 = StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(
                    [
                        "server",
                        "rcon",
                        "status",
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(srv.port),
                        "--password",
                        "cli_pw",
                        "--json",
                    ]
                )
            self.assertEqual(rc2, 0)
            payload2 = json.loads(buf2.getvalue())
            self.assertTrue(payload2["ok"])
            self.assertIn("koth_forge_arena", payload2["output"])

    def test_cli_managed_state_routing_for_server_sync_and_maps_nav_rcon(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client_root = Path(tmp) / "ClientTF2"
            (client_root / "tf" / "maps").mkdir(parents=True)
            (client_root / "tf" / "maps" / "koth_managed.bsp").write_bytes(b"CLIENT_BSP")

            ds_dir = Path(tmp) / "CustomDS"
            ds_maps = ds_dir / "tf" / "maps"
            ds_maps.mkdir(parents=True)
            (ds_dir / "srcds_win64.exe").write_bytes(b"")
            (ds_dir / "srcds_run").write_bytes(b"")

            state = ManagedServerState(
                pid=11111,
                host="127.0.0.1",
                port=27031,
                rcon_password="managed_pw",
                map_name="koth_managed",
                ds_dir=str(ds_dir),
            )

            # S2: `server sync` uses managed state's custom ds_dir even without --ds-dir.
            with patch("tf2_forge.cli.load_server_state", return_value=state), patch(
                "tf2_forge.server.dedicated.load_server_state", return_value=state
            ):
                buf = StringIO()
                with redirect_stdout(buf):
                    rc = cli_main(["--tf2-dir", str(client_root), "server", "sync", "koth_managed", "--json"])
            self.assertEqual(rc, 0)
            sync_payload = json.loads(buf.getvalue())
            self.assertTrue(sync_payload["ok"])
            self.assertEqual(Path(sync_payload["installed_bsp_path"]), ds_maps / "koth_managed.bsp")

            # S3 + S4: `maps nav --use-rcon` resolves managed RCON overrides AND targets managed ds_dir/tf/maps.
            (ds_maps / "koth_managed.nav").write_bytes(
                _build_nav_bytes(save_bsp_size=len(b"CLIENT_BSP"), area_count=19)
            )
            with patch("tf2_forge.cli.load_server_state", return_value=state), patch(
                "tf2_forge.server.dedicated.load_server_state", return_value=state
            ):
                buf2 = StringIO()
                with redirect_stdout(buf2):
                    rc2 = cli_main(
                        [
                            "--tf2-dir",
                            str(client_root),
                            "maps",
                            "nav",
                            "koth_managed",
                            "--use-rcon",
                            "--rcon-host",
                            "127.0.0.1",
                            "--json",
                        ]
                    )
            self.assertEqual(rc2, 0)
            nav_payload = json.loads(buf2.getvalue())
            self.assertTrue(nav_payload["ok"])
            self.assertEqual(nav_payload["transport"], "rcon")
            self.assertEqual(nav_payload["state"], "up_to_date")
            self.assertEqual(Path(nav_payload["nav_path"]), ds_maps / "koth_managed.nav")

    def test_sync_same_file_and_exact_password_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "ds"
            ds_maps = ds_dir / "tf" / "maps"
            ds_maps.mkdir(parents=True)
            bsp = ds_maps / "koth_same.bsp"
            nav = ds_maps / "koth_same.nav"
            bsp.write_bytes(b"BSPDATA")
            nav.write_bytes(_build_nav_bytes(save_bsp_size=7, area_count=5))

            res = sync_map_to_dedicated_server(ds_dir, "koth_same", bsp_path=bsp, nav_path=nav)
            self.assertTrue(res["ok"])
            self.assertEqual(Path(res["installed_bsp_path"]), bsp)
            self.assertEqual(Path(res["installed_nav_path"]), nav)

        # Redaction only replaces the argument following +rcon_password, never unrelated flags like "tf" or "0".
        cmd = ["srcds.exe", "-game", "tf", "+sv_pure", "0", "+rcon_password", "tf", "+map", "koth_test"]
        self.assertEqual(
            _redact_command(cmd, "tf"),
            ["srcds.exe", "-game", "tf", "+sv_pure", "0", "+rcon_password", "<REDACTED>", "+map", "koth_test"],
        )
        self.assertEqual(
            _redact_secret(cmd, "tf"),
            ["srcds.exe", "-game", "tf", "+sv_pure", "0", "+rcon_password", "<REDACTED>", "+map", "koth_test"],
        )


if __name__ == "__main__":
    unittest.main()
