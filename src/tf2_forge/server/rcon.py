"""Pure-Python Source RCON TCP client and `status` output parser.

Implements Valve's Source RCON binary framing protocol (zero external dependencies),
including multi-packet response reassembly via the standard `SERVERDATA_RESPONSE_VALUE`
sentinel handshake and graceful handling of Source's pre-auth empty response packet.
"""

from __future__ import annotations

import math
import re
import socket
import struct
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from tf2_forge.maps.validate import Diagnostic

SERVERDATA_RESPONSE_VALUE = 0
SERVERDATA_EXECCOMMAND = 2
SERVERDATA_AUTH_RESPONSE = 2
SERVERDATA_AUTH = 3

MAX_PACKET_BODY_BYTES = 4096
MAX_RECV_PACKET_SIZE = 1024 * 1024  # 1 MiB safety limit
_END_SENTINEL_PAYLOAD = b"\x00\x01\x00\x00"


class RCONError(Exception):
    """Base error for Source RCON communication."""


class RCONConnectionError(RCONError):
    """Raised when the TCP connection to the RCON server fails or drops."""


class RCONAuthError(RCONError):
    """Raised when the RCON server rejects the supplied password."""


class RCONTimeoutError(RCONError):
    """Raised when an RCON operation exceeds the configured timeout."""


@dataclass(frozen=True, slots=True)
class RCONPacket:
    """Single Source RCON wire packet."""

    packet_id: int
    packet_type: int
    body: bytes = b""

    def encode(self) -> bytes:
        if len(self.body) > MAX_PACKET_BODY_BYTES:
            raise ValueError(
                f"RCON packet body ({len(self.body)} bytes) exceeds max {MAX_PACKET_BODY_BYTES} bytes."
            )
        payload = struct.pack("<ii", self.packet_id, self.packet_type) + self.body + b"\x00\x00"
        return struct.pack("<i", len(payload)) + payload

    @classmethod
    def decode(cls, payload: bytes) -> RCONPacket:
        if len(payload) < 10:
            raise RCONError(f"Malformed RCON packet: expected >= 10 bytes, got {len(payload)}.")
        packet_id, packet_type = struct.unpack("<ii", payload[:8])
        # Strip the two standard null terminators at the end of payload.
        body = payload[8:-2]
        return cls(packet_id=packet_id, packet_type=packet_type, body=body)


@dataclass(frozen=True, slots=True)
class StatusPlayer:
    """Single player or bot entry parsed from Source `status` output."""

    userid: int
    name: str
    uniqueid: str
    is_bot: bool
    connected: str | None = None
    ping: int | None = None
    loss: int | None = None
    state: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "userid": self.userid,
            "name": self.name,
            "uniqueid": self.uniqueid,
            "is_bot": self.is_bot,
            "connected": self.connected,
            "ping": self.ping,
            "loss": self.loss,
            "state": self.state,
        }


@dataclass(slots=True)
class ServerStatus:
    """Structured summary parsed from a TF2 `status` console response."""

    hostname: str | None = None
    version: str | None = None
    address: str | None = None
    map_name: str | None = None
    humans: int = 0
    bots: int = 0
    max_players: int = 0
    players: list[StatusPlayer] = field(default_factory=list)
    raw: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "hostname": self.hostname,
            "version": self.version,
            "address": self.address,
            "map_name": self.map_name,
            "humans": self.humans,
            "bots": self.bots,
            "max_players": self.max_players,
            "players": [p.to_dict() for p in self.players],
        }


@dataclass(slots=True)
class RCONExecResult:
    """Structured result for one or more RCON commands."""

    ok: bool
    host: str
    port: int
    command: str
    output: str = ""
    elapsed_seconds: float = 0.0
    diagnostics: list[Diagnostic] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "host": self.host,
            "port": self.port,
            "command": self.command,
            "output": self.output,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }


_STATUS_FIELD_RE = re.compile(r"^\s*(hostname|version|udp/ip|map|players)\s*:\s*(.+?)\s*$")
_STATUS_PLAYERS_RE = re.compile(
    r"(?:(?P<humans>\d+)\s+humans?,\s*(?P<bots>\d+)\s+bots?|(?P<total>\d+))\s*\((?P<max>\d+)\s+max\)",
    re.IGNORECASE,
)
_STATUS_PLAYER_LINE_RE = re.compile(
    r'^#\s+(?P<userid>\d+)\s+"(?P<name>[^"]*)"\s+(?P<rest>.+?)\s*$'
)


def parse_status_output(text: str) -> ServerStatus:
    """Parse TF2 / Source Engine `status` command output into a `ServerStatus`."""
    status = ServerStatus(raw=text)
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_field = _STATUS_FIELD_RE.match(line)
        if m_field:
            key = m_field.group(1).lower()
            val = m_field.group(2).strip()
            if key == "hostname":
                status.hostname = val
            elif key == "version":
                status.version = val
            elif key == "udp/ip":
                status.address = val
            elif key == "map":
                # Example: "pl_upward at: 0 x, 0 y, 0 z"
                status.map_name = val.split()[0] if val.split() else None
            elif key == "players":
                pm = _STATUS_PLAYERS_RE.search(val)
                if pm:
                    if pm.group("humans") is not None:
                        status.humans = int(pm.group("humans"))
                        status.bots = int(pm.group("bots"))
                    elif pm.group("total") is not None:
                        status.humans = int(pm.group("total"))
                    status.max_players = int(pm.group("max"))
            continue

        m_player = _STATUS_PLAYER_LINE_RE.match(line)
        if m_player:
            userid = int(m_player.group("userid"))
            name = m_player.group("name")
            tokens = m_player.group("rest").split()
            if not tokens:
                continue
            uniqueid = tokens[0]
            is_bot = uniqueid.upper() == "BOT"
            if is_bot:
                state = tokens[1] if len(tokens) > 1 else None
                status.players.append(
                    StatusPlayer(userid=userid, name=name, uniqueid=uniqueid, is_bot=True, state=state)
                )
            else:
                connected = tokens[1] if len(tokens) > 1 else None
                ping = int(tokens[2]) if len(tokens) > 2 and tokens[2].isdigit() else None
                loss = int(tokens[3]) if len(tokens) > 3 and tokens[3].isdigit() else None
                state = tokens[4] if len(tokens) > 4 else None
                status.players.append(
                    StatusPlayer(
                        userid=userid,
                        name=name,
                        uniqueid=uniqueid,
                        is_bot=False,
                        connected=connected,
                        ping=ping,
                        loss=loss,
                        state=state,
                    )
                )

    return status


class RCONClient:
    """Synchronous Source Engine RCON client."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 27015,
        password: str = "",
        *,
        timeout: float = 5.0,
    ) -> None:
        if port <= 0 or port > 65535:
            raise ValueError(f"Invalid RCON port: {port}")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError(f"timeout must be a finite number > 0, got {timeout}")
        self.host = host
        self.port = int(port)
        self.password = password
        self.timeout = float(timeout)
        self._sock: socket.socket | None = None
        self._authenticated = False
        self._next_id = 1

    def __enter__(self) -> RCONClient:
        try:
            self.connect()
            self.authenticate()
        except Exception:
            self.close()
            raise
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def connected(self) -> bool:
        return self._sock is not None

    @property
    def authenticated(self) -> bool:
        return self._authenticated

    def _alloc_id(self) -> int:
        pid = self._next_id
        self._next_id = 1 if self._next_id >= 0x7FFF0000 else self._next_id + 1
        return pid

    def connect(self) -> None:
        if self._sock is not None:
            return
        try:
            sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
            sock.settimeout(self.timeout)
            self._sock = sock
        except socket.timeout as exc:
            raise RCONTimeoutError(
                f"Timed out connecting to RCON server at {self.host}:{self.port} after {self.timeout:.1f}s."
            ) from exc
        except OSError as exc:
            raise RCONConnectionError(
                f"Could not connect to RCON server at {self.host}:{self.port}: {exc}"
            ) from exc

    def close(self) -> None:
        self._authenticated = False
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def _send_packet(self, packet: RCONPacket) -> None:
        if self._sock is None:
            raise RCONConnectionError("RCON client is not connected.")
        try:
            self._sock.sendall(packet.encode())
        except socket.timeout as exc:
            raise RCONTimeoutError(f"Timed out sending RCON packet to {self.host}:{self.port}.") from exc
        except OSError as exc:
            raise RCONConnectionError(f"Failed sending RCON packet: {exc}") from exc

    def _recv_exact(self, n: int, *, timeout: float | None = None) -> bytes:
        if self._sock is None:
            raise RCONConnectionError("RCON client is not connected.")
        prev_timeout = self._sock.gettimeout()
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        buf = bytearray()
        try:
            while len(buf) < n:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise RCONTimeoutError(
                            f"Timed out waiting for RCON response from {self.host}:{self.port}."
                        )
                    self._sock.settimeout(remaining)
                chunk = self._sock.recv(n - len(buf))
                if not chunk:
                    raise RCONConnectionError("RCON connection closed by remote host.")
                buf.extend(chunk)
            return bytes(buf)
        except socket.timeout as exc:
            raise RCONTimeoutError(
                f"Timed out waiting for RCON response from {self.host}:{self.port}."
            ) from exc
        except OSError as exc:
            raise RCONConnectionError(f"Failed reading from RCON socket: {exc}") from exc
        finally:
            if timeout is not None and self._sock is not None:
                try:
                    self._sock.settimeout(prev_timeout)
                except OSError:
                    pass

    def _read_packet(self, *, timeout: float | None = None) -> RCONPacket:
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        header = self._recv_exact(4, timeout=timeout)
        (size,) = struct.unpack("<i", header)
        if size < 10 or size > MAX_RECV_PACKET_SIZE:
            raise RCONError(f"Invalid RCON packet size {size} (must be between 10 and {MAX_RECV_PACKET_SIZE}).")
        payload_timeout = max(0.001, deadline - time.monotonic()) if deadline is not None else None
        payload = self._recv_exact(size, timeout=payload_timeout)
        return RCONPacket.decode(payload)

    def authenticate(self) -> None:
        if self._sock is None:
            self.connect()
        auth_id = self._alloc_id()
        self._send_packet(RCONPacket(auth_id, SERVERDATA_AUTH, self.password.encode("utf-8")))

        # Source servers send an empty SERVERDATA_RESPONSE_VALUE before SERVERDATA_AUTH_RESPONSE.
        for _ in range(16):
            pkt = self._read_packet()
            if pkt.packet_type == SERVERDATA_RESPONSE_VALUE:
                continue
            if pkt.packet_type == SERVERDATA_AUTH_RESPONSE:
                if pkt.packet_id == -1:
                    self._authenticated = False
                    raise RCONAuthError(
                        f"RCON authentication failed on {self.host}:{self.port} (bad password or banned IP)."
                    )
                if pkt.packet_id == auth_id:
                    self._authenticated = True
                    return
                raise RCONAuthError(
                    f"Unexpected RCON auth response id {pkt.packet_id} (expected {auth_id})."
                )
        raise RCONAuthError("Did not receive SERVERDATA_AUTH_RESPONSE from RCON server.")

    def execute(self, command: str, *, multi_packet: bool = True) -> str:
        """Execute a console command and return its decoded text output."""
        if not self._authenticated or self._sock is None:
            raise RCONError("RCON client must be connected and authenticated before executing commands.")

        cmd_bytes = command.encode("utf-8")
        if len(cmd_bytes) > MAX_PACKET_BODY_BYTES:
            raise ValueError(
                f"RCON command exceeds {MAX_PACKET_BODY_BYTES} bytes ({len(cmd_bytes)} bytes)."
            )

        is_shutdown_cmd = command.strip().lower().split()[:1] in (["quit"], ["_restart"])
        cmd_id = self._alloc_id()
        self._send_packet(RCONPacket(cmd_id, SERVERDATA_EXECCOMMAND, cmd_bytes))

        if not multi_packet:
            try:
                pkt = self._read_packet()
                return pkt.body.decode("utf-8", errors="replace")
            except RCONConnectionError:
                if is_shutdown_cmd:
                    self.close()
                    return ""
                raise

        sentinel_id = self._alloc_id()
        try:
            self._send_packet(RCONPacket(sentinel_id, SERVERDATA_RESPONSE_VALUE, b""))
        except RCONConnectionError:
            if is_shutdown_cmd:
                self.close()
                return ""
            raise

        chunks: list[bytes] = []
        saw_cmd_packet = False
        deadline = time.monotonic() + self.timeout

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if saw_cmd_packet:
                    break
                raise RCONTimeoutError(
                    f"Timed out after {self.timeout:.1f}s waiting for response to `{command}`."
                )

            try:
                pkt = self._read_packet(timeout=remaining)
            except RCONTimeoutError:
                if saw_cmd_packet:
                    break
                raise
            except RCONConnectionError:
                # Commands like `quit` terminate the server immediately and close the socket.
                if is_shutdown_cmd:
                    self.close()
                    break
                raise

            if pkt.packet_id == cmd_id and pkt.packet_type == SERVERDATA_RESPONSE_VALUE:
                saw_cmd_packet = True
                if pkt.body:
                    chunks.append(pkt.body)
                continue

            if pkt.packet_id == sentinel_id:
                if pkt.body == _END_SENTINEL_PAYLOAD:
                    break
                # SRCDS mirrors the empty sentinel packet, followed immediately by `\x00\x01\x00\x00`.
                # Drain the optional second sentinel packet briefly so it doesn't pollute the next call.
                try:
                    tail_timeout = min(0.15, max(0.02, deadline - time.monotonic()))
                    tail = self._read_packet(timeout=tail_timeout)
                    if tail.packet_id == cmd_id and tail.body:
                        chunks.append(tail.body)
                except (RCONTimeoutError, RCONConnectionError):
                    pass
                break

        return b"".join(chunks).decode("utf-8", errors="replace")

    def execute_many(self, commands: Sequence[str]) -> list[str]:
        """Execute a sequence of commands over the same RCON session."""
        return [self.execute(cmd) for cmd in commands]

    def get_status(self) -> ServerStatus:
        """Execute `status` and return a parsed `ServerStatus`."""
        return parse_status_output(self.execute("status"))


def rcon_exec(
    command: str,
    *,
    host: str = "127.0.0.1",
    port: int = 27015,
    password: str = "",
    timeout: float = 5.0,
) -> RCONExecResult:
    """Connect, authenticate, execute `command`, and return a structured `RCONExecResult`."""
    t0 = time.monotonic()
    try:
        with RCONClient(host=host, port=port, password=password, timeout=timeout) as client:
            output = client.execute(command)
        return RCONExecResult(
            ok=True,
            host=host,
            port=port,
            command=command,
            output=output,
            elapsed_seconds=time.monotonic() - t0,
        )
    except RCONAuthError as exc:
        return RCONExecResult(
            ok=False,
            host=host,
            port=port,
            command=command,
            elapsed_seconds=time.monotonic() - t0,
            diagnostics=[
                Diagnostic(
                    code="RCON_AUTH_FAILED",
                    severity="error",
                    stage="rcon",
                    message=str(exc),
                    next_action="Verify --password / rcon_password matches the running server configuration.",
                )
            ],
        )
    except RCONTimeoutError as exc:
        return RCONExecResult(
            ok=False,
            host=host,
            port=port,
            command=command,
            elapsed_seconds=time.monotonic() - t0,
            diagnostics=[
                Diagnostic(
                    code="RCON_TIMEOUT",
                    severity="error",
                    stage="rcon",
                    message=str(exc),
                    next_action="Confirm the server is responsive and not stalled on a map load or nav_generate.",
                )
            ],
        )
    except (RCONConnectionError, RCONError) as exc:
        return RCONExecResult(
            ok=False,
            host=host,
            port=port,
            command=command,
            elapsed_seconds=time.monotonic() - t0,
            diagnostics=[
                Diagnostic(
                    code="RCON_CONNECTION_FAILED",
                    severity="error",
                    stage="rcon",
                    message=str(exc),
                    next_action=(
                        "Start a server with `tf2-forge server start <map>` or launch TF2 with "
                        "`tf2-forge play <map> --rcon-password <password>`."
                    ),
                )
            ],
        )
