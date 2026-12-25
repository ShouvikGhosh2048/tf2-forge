"""Local `127.0.0.1` HTTP server, live file-watch auto-reload, Agent Notes API, and HTML exporter."""

from __future__ import annotations

import json
import math
import os
import threading
import time
import urllib.parse
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from tf2_forge.assets import AssetCatalog, inspect_asset
from tf2_forge.bsp import extract_bsp_palette
from tf2_forge.config import TF2Install
from tf2_forge.preview.mdl_mesh import extract_mdl_mesh
from tf2_forge.preview.scene import CURATED_GAMEPLAY_ITEMS, PreviewScene, build_preview_scene

_UI_TEMPLATE_PATH = Path(__file__).with_name("ui.html")


def _load_ui_html() -> str:
    return _UI_TEMPLATE_PATH.read_text(encoding="utf-8")


def render_preview_html(
    scene: PreviewScene | None = None,
    *,
    live_mode: bool = True,
) -> str:
    """Render the standalone studio HTML, optionally embedding `scene` for offline export."""
    html = _load_ui_html()
    boot = {
        "liveMode": live_mode,
        "initialScene": scene.to_dict() if scene is not None else None,
        "curatedItems": CURATED_GAMEPLAY_ITEMS,
    }
    # Prevent `</script>` inside JSON strings from terminating the inline script tag.
    boot_json = json.dumps(boot, separators=(",", ":")).replace("</", "<\\/")
    return html.replace("__TF2_FORGE_BOOT__", boot_json)


def export_standalone_html(
    scene: PreviewScene,
    out_path: str | Path,
) -> Path:
    """Write a 100% self-contained offline HTML preview snapshot of `scene`."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    html = render_preview_html(scene, live_mode=False)
    dest.write_text(html, encoding="utf-8")
    return dest.resolve()


class _PreviewState:
    """Thread-safe live map scene cache, file-watcher signature, asset catalog, and Agent Pins store."""

    def __init__(
        self,
        source: str | Path | None,
        *,
        nav_path: str | Path | None = None,
        install: TF2Install | None = None,
        catalog: AssetCatalog | None = None,
        include_prop_meshes: bool = True,
        sightline_warn_hu: float = 1400.0,
        notes_dir: Path | None = None,
    ) -> None:
        self.source = source
        self.nav_path = Path(nav_path) if nav_path is not None else None
        self.install = install
        self.catalog = catalog
        self.include_prop_meshes = include_prop_meshes
        self.sightline_warn_hu = sightline_warn_hu
        self._lock = threading.RLock()
        self._mesh_cache: dict[str, dict[str, Any] | None] = {}
        self._version = 0
        self._last_sig: tuple[float, float] = (-1.0, -1.0)
        self._scene: PreviewScene | None = None
        self._scene_json_bytes: bytes = b"{}"
        self._notes_dir = notes_dir if notes_dir is not None else (Path("build") / "preview")

        # Build initial scene eagerly so startup errors surface immediately
        self.refresh_if_changed(force=True)

    @property
    def map_name(self) -> str:
        return self._scene.map_name if self._scene else "map"

    @property
    def notes_path(self) -> Path:
        return (self._notes_dir / f"{self.map_name}.notes.json").resolve()

    def _compute_mtime_sig(self) -> tuple[float, float]:
        src_mtime = 0.0
        src_raw = self._scene.source_path if (self._scene is not None and self._scene.source_path) else self.source
        if src_raw is not None:
            p = Path(src_raw)
            if p.is_file():
                try:
                    src_mtime = p.stat().st_mtime
                except OSError:
                    pass
        nav_mtime = 0.0
        nav_p = self.nav_path
        if nav_p is None and self.install is not None and self._scene is not None:
            cand = self.install.maps_dir / f"{self._scene.map_name}.nav"
            if cand.is_file():
                nav_p = cand
        if nav_p is not None and nav_p.is_file():
            try:
                nav_mtime = nav_p.stat().st_mtime
            except OSError:
                pass
        return (src_mtime, nav_mtime)

    def poll_version(self) -> dict[str, Any]:
        with self._lock:
            sig = self._compute_mtime_sig()
            changed = sig != self._last_sig
            error: str | None = None
            if changed:
                try:
                    self.refresh_if_changed(force=True)
                except Exception as exc:
                    self._last_sig = sig
                    changed = False
                    error = str(exc)
            out: dict[str, Any] = {
                "version": self._version,
                "changed": changed,
                "map_name": self.map_name,
                "notes_path": str(self.notes_path),
            }
            if error is not None:
                out["error"] = error
            return out

    def refresh_if_changed(self, *, force: bool = False) -> PreviewScene:
        with self._lock:
            sig = self._compute_mtime_sig()
            if not force and self._scene is not None and sig == self._last_sig:
                return self._scene
            scene = build_preview_scene(
                self.source,
                nav_path=self.nav_path,
                install=self.install,
                catalog=self.catalog,
                include_prop_meshes=self.include_prop_meshes,
                sightline_warn_hu=self.sightline_warn_hu,
            )
            self._scene = scene
            self._last_sig = self._compute_mtime_sig()
            self._version += 1
            payload = scene.to_dict()
            payload["version"] = self._version
            payload["notes_path"] = str(self.notes_path)
            self._scene_json_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            return scene

    def get_scene_bytes(self) -> bytes:
        with self._lock:
            self.refresh_if_changed(force=False)
            return self._scene_json_bytes

    def load_notes(self) -> list[dict[str, Any]]:
        with self._lock:
            p = self.notes_path
            if not p.is_file():
                return []
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return data
                if isinstance(data, dict) and isinstance(data.get("pins"), list):
                    return data["pins"]
                return []
            except (OSError, ValueError):
                return []

    def _save_notes(self, pins: list[dict[str, Any]]) -> None:
        p = self.notes_path
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "map_name": self.map_name,
            "source_path": self._scene.source_path if self._scene else None,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "pins": pins,
        }
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, p)

    def add_note(self, item: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            pins = self.load_notes()
            pos = item.get("pos", [0.0, 0.0, 0.0])
            if not isinstance(pos, (list, tuple)) or len(pos) != 3:
                raise ValueError("`pos` must be a 3-element [x, y, z] list.")
            pos_xyz = [round(float(pos[0]), 1), round(float(pos[1]), 1), round(float(pos[2]), 1)]
            if not all(math.isfinite(v) for v in pos_xyz):
                raise ValueError("`pos` coordinates must be finite numbers.")
            camera_out: dict[str, Any] | None = None
            raw_cam = item.get("camera")
            if isinstance(raw_cam, dict):
                cam_mode = str(raw_cam.get("mode", "fly"))
                if cam_mode == "2d" and isinstance(raw_cam.get("target"), (list, tuple)) and len(raw_cam["target"]) == 3:
                    target_xyz = [round(float(v), 1) for v in raw_cam["target"]]
                    dist_val = round(float(raw_cam.get("dist", 1200.0)), 1)
                    if not all(math.isfinite(v) for v in (*target_xyz, dist_val)):
                        raise ValueError("`camera` values must be finite numbers.")
                    camera_out = {
                        "mode": "2d",
                        "target": target_xyz,
                        "dist": dist_val,
                    }
                elif isinstance(raw_cam.get("pos"), (list, tuple)) and len(raw_cam["pos"]) == 3:
                    cam_pos = [round(float(v), 1) for v in raw_cam["pos"]]
                    cam_yaw = round(float(raw_cam.get("yaw", 0.0)), 1)
                    cam_pitch = round(float(raw_cam.get("pitch", 0.0)), 1)
                    if not all(math.isfinite(v) for v in (*cam_pos, cam_yaw, cam_pitch)):
                        raise ValueError("`camera` values must be finite numbers.")
                    camera_out = {
                        "mode": "fly",
                        "pos": cam_pos,
                        "yaw": cam_yaw,
                        "pitch": cam_pitch,
                    }
            raw_id = item.get("id")
            pin_id = str(raw_id).strip() if raw_id else f"pin_{uuid.uuid4().hex[:8]}"
            pin = {
                "id": pin_id,
                "pos": pos_xyz,
                "text": str(item.get("text", "")).strip(),
                "context": str(item.get("context", "")).strip(),
                "asset": str(item.get("asset", "")).strip() or None,
                "camera": camera_out,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            pins.append(pin)
            self._save_notes(pins)
            return pin

    def delete_note(self, pin_id: str) -> bool:
        with self._lock:
            pins = self.load_notes()
            kept = [p for p in pins if p.get("id") != pin_id]
            if len(kept) == len(pins):
                return False
            self._save_notes(kept)
            return True

    def clear_notes(self) -> None:
        with self._lock:
            self._save_notes([])

    def get_asset_mesh(self, model_path: str) -> dict[str, Any] | None:
        key = model_path.replace("\\", "/").strip().lstrip("/").lower()
        if not key:
            return None
        if not key.endswith(".mdl"):
            key += ".mdl"
        with self._lock:
            if key in self._mesh_cache:
                return self._mesh_cache[key]
        if self.catalog is None:
            return None
        mesh = extract_mdl_mesh(self.catalog, key, preferred_lod=0, max_triangles=8000)
        out = mesh.to_dict() if mesh is not None else None
        with self._lock:
            self._mesh_cache[key] = out
        return out


def _make_handler(state: _PreviewState) -> type[BaseHTTPRequestHandler]:
    html_bytes = render_preview_html(None, live_mode=True).encode("utf-8")

    class PreviewHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # Keep terminal clean while serving

        def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
            self._send_bytes(
                json.dumps(obj, separators=(",", ":")).encode("utf-8"),
                "application/json; charset=utf-8",
                status=status,
            )

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                self._send_bytes(html_bytes, "text/html; charset=utf-8")
                return

            if path == "/api/scene":
                self._send_bytes(state.get_scene_bytes(), "application/json; charset=utf-8")
                return

            if path == "/api/poll":
                self._send_json(state.poll_version())
                return

            if path == "/api/notes":
                self._send_json({"ok": True, "notes_path": str(state.notes_path), "pins": state.load_notes()})
                return

            if path == "/api/assets/items":
                self._send_json({"ok": True, "items": CURATED_GAMEPLAY_ITEMS})
                return

            if path == "/api/assets/search":
                if state.catalog is None:
                    self._send_json({"ok": False, "error": "TF2 asset catalog not loaded.", "results": []})
                    return
                query = (qs.get("q") or [""])[0]
                kind = (qs.get("kind") or ["model"])[0] or None
                shader = (qs.get("shader") or [""])[0] or None
                prefix = (qs.get("prefix") or [""])[0] or None
                try:
                    limit = max(1, min(200, int((qs.get("limit") or ["60"])[0])))
                except ValueError:
                    limit = 60
                entries, total = state.catalog.search(
                    query,
                    kind=kind if kind != "all" else None,
                    shader=shader,
                    prefix=prefix,
                    limit=limit,
                )
                self._send_json(
                    {
                        "ok": True,
                        "total": total,
                        "shown": len(entries),
                        "results": [
                            {
                                "path": e.path,
                                "kind": e.kind,
                                "ext": e.extension,
                                "size": e.size,
                                "source": e.source,
                            }
                            for e in entries
                        ],
                    }
                )
                return

            if path == "/api/assets/info":
                asset_path = (qs.get("path") or [""])[0]
                if state.catalog is None or not asset_path:
                    self._send_json({"ok": False, "error": "Missing catalog or path."}, status=HTTPStatus.BAD_REQUEST)
                    return
                entry = state.catalog.get(asset_path)
                if entry is None:
                    self._send_json({"ok": False, "error": f"Asset not found: {asset_path}"}, status=HTTPStatus.NOT_FOUND)
                    return
                try:
                    info = inspect_asset(entry)
                except (OSError, ValueError) as exc:
                    self._send_json({"ok": False, "error": f"Failed to inspect asset: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                    return
                self._send_json({"ok": True, "info": info})
                return

            if path == "/api/assets/mesh":
                model_path = (qs.get("path") or [""])[0]
                if not model_path:
                    self._send_json({"ok": False, "error": "Missing path."}, status=HTTPStatus.BAD_REQUEST)
                    return
                mesh = state.get_asset_mesh(model_path)
                if mesh is None:
                    self._send_json({"ok": False, "error": f"Model not found: {model_path}"}, status=HTTPStatus.NOT_FOUND)
                    return
                self._send_json({"ok": True, "mesh": mesh})
                return

            if path == "/api/assets/from-map":
                map_arg = (qs.get("map") or [""])[0].strip()
                if state.install is None or not map_arg:
                    self._send_json({"ok": False, "error": "Missing TF2 install or map name."}, status=HTTPStatus.BAD_REQUEST)
                    return
                maps_root = state.install.maps_dir.resolve()
                fname = map_arg if map_arg.lower().endswith(".bsp") else f"{map_arg}.bsp"
                bsp_path = (maps_root / fname).resolve()
                if maps_root not in bsp_path.parents or bsp_path.suffix.lower() != ".bsp" or not bsp_path.is_file():
                    self._send_json({"ok": False, "error": f"BSP not found: {map_arg}"}, status=HTTPStatus.NOT_FOUND)
                    return
                try:
                    pal = extract_bsp_palette(bsp_path, catalog=state.catalog, include_tools=False)
                except (OSError, ValueError) as exc:
                    self._send_json({"ok": False, "error": f"Invalid BSP: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(
                    {
                        "ok": True,
                        "map": bsp_path.stem,
                        "skyname": pal.skyname,
                        "brush_materials": pal.brush_materials[:40],
                        "static_props": pal.static_props[:40],
                    }
                )
                return

            self._send_json({"ok": False, "error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/api/notes":
                self._send_json({"ok": False, "error": "Not found"}, status=HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json({"ok": False, "error": "Invalid Content-Length"}, status=HTTPStatus.BAD_REQUEST)
                return
            if length < 0:
                self._send_json({"ok": False, "error": "Invalid Content-Length"}, status=HTTPStatus.BAD_REQUEST)
                return
            if length > 65536:
                self._send_json(
                    {"ok": False, "error": "Request body too large"},
                    status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                )
                return
            raw = self.rfile.read(length) if length > 0 else b""
            try:
                data = json.loads(raw.decode("utf-8"))
            except ValueError:
                self._send_json({"ok": False, "error": "Invalid JSON body"}, status=HTTPStatus.BAD_REQUEST)
                return
            if not isinstance(data, dict):
                self._send_json({"ok": False, "error": "JSON body must be an object"}, status=HTTPStatus.BAD_REQUEST)
                return
            try:
                pin = state.add_note(data)
            except (ValueError, TypeError) as exc:
                self._send_json({"ok": False, "error": f"Invalid note payload: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json({"ok": True, "pin": pin, "notes_path": str(state.notes_path)}, status=HTTPStatus.CREATED)

        def do_DELETE(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/api/notes":
                self._send_json({"ok": False, "error": "Not found"}, status=HTTPStatus.NOT_FOUND)
                return
            qs = urllib.parse.parse_qs(parsed.query)
            pin_id = (qs.get("id") or [""])[0]
            if pin_id == "all":
                state.clear_notes()
                self._send_json({"ok": True, "cleared": True})
                return
            removed = state.delete_note(pin_id)
            self._send_json({"ok": removed, "id": pin_id}, status=HTTPStatus.OK if removed else HTTPStatus.NOT_FOUND)

    return PreviewHandler


def create_preview_server(
    source: str | Path | None = None,
    *,
    nav_path: str | Path | None = None,
    install: TF2Install | None = None,
    catalog: AssetCatalog | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    include_prop_meshes: bool = True,
    sightline_warn_hu: float = 1400.0,
    notes_dir: Path | None = None,
) -> tuple[ThreadingHTTPServer, _PreviewState]:
    """Create a bound `ThreadingHTTPServer` for the live 2D/3D previewer without blocking."""
    state = _PreviewState(
        source,
        nav_path=nav_path,
        install=install,
        catalog=catalog,
        include_prop_meshes=include_prop_meshes,
        sightline_warn_hu=sightline_warn_hu,
        notes_dir=notes_dir,
    )
    server = ThreadingHTTPServer((host, port), _make_handler(state))
    server.daemon_threads = True
    return server, state


def run_preview_server(
    source: str | Path | None = None,
    *,
    nav_path: str | Path | None = None,
    install: TF2Install | None = None,
    catalog: AssetCatalog | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    include_prop_meshes: bool = True,
    sightline_warn_hu: float = 1400.0,
) -> None:
    """Run the local 2D/3D previewer server until Ctrl+C."""
    server, state = create_preview_server(
        source,
        nav_path=nav_path,
        install=install,
        catalog=catalog,
        host=host,
        port=port,
        include_prop_meshes=include_prop_meshes,
        sightline_warn_hu=sightline_warn_hu,
    )
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}/"
    print(f"[OK] tf2-forge preview running for `{state.map_name}` -> {url}")
    print(f"     Agent pins saved to: {state.notes_path}")
    print("     Live file-watch enabled (auto-reloads on .py/.vmf/.nav edits). Press Ctrl+C to stop.")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping preview server.")
    finally:
        server.server_close()
