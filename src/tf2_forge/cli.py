"""Command-line interface for tf2-forge."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Sequence

from tf2_forge import __version__
from tf2_forge.assets import ASSET_KIND_BY_EXT, AssetCatalog, inspect_asset
from tf2_forge.bsp import extract_bsp_palette
from tf2_forge.config import TF2Install, find_tf2_install
from tf2_forge.maps.builder import load_map_script
from tf2_forge.maps.compiler import CompileProfile, compile_map
from tf2_forge.maps.validate import (
    SKYBOX_SUFFIXES,
    Diagnostic,
    validate_vmf_assets,
    validate_vmf_structure,
)
from tf2_forge.preview import build_preview_scene, export_standalone_html, run_preview_server
from tf2_forge.server.capture import (
    capture_current,
    capture_flythrough_video,
    capture_payload_run,
    capture_payload_surround,
    capture_realtime_video,
    capture_shot,
    capture_startmovie_video,
    extract_map_track_points,
    linear_flythrough_waypoints,
    orbit_waypoints,
    path_flythrough_waypoints,
)
from tf2_forge.server.controller import (
    VALID_CLASSES,
    player_join,
    player_move,
    player_walk_to,
    test_spawn_exit,
)
from tf2_forge.server.dedicated import (
    DEFAULT_RCON_HOST,
    DEFAULT_RCON_PORT,
    find_dedicated_server,
    find_steamcmd,
    get_server_status,
    install_dedicated_server,
    load_server_state,
    resolve_rcon_target,
    start_dedicated_server,
    stop_dedicated_server,
    sync_map_to_dedicated_server,
)
from tf2_forge.server.launcher import BOT_DIFFICULTY_VALUE, launch_or_reload_map
from tf2_forge.server.nav import generate_nav_mesh, inspect_nav_file
from tf2_forge.server.rcon import rcon_exec

VALID_KINDS = tuple(sorted(set(ASSET_KIND_BY_EXT.values()) | {"other"}))
VALID_PROFILES: tuple[CompileProfile, ...] = ("draft", "fast", "final")
VALID_DIFFICULTIES = tuple(BOT_DIFFICULTY_VALUE.keys())
KNOWN_TOOLS = (
    "vbsp",
    "vvis",
    "vrad",
    "bspzip",
    "studiomdl",
    "vtex",
    "vtf2tga",
    "vpk",
    "hammer",
    "shadercompile",
    "demoinfo",
)


def format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            return f"{int(value)} {unit}" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def _normalize_limit(limit: int) -> int | None:
    if limit < 0:
        raise ValueError("--limit must be >= 0 (0 = unlimited).")
    return None if limit == 0 else limit


def _load_catalog(args: argparse.Namespace) -> tuple[TF2Install, AssetCatalog, float]:
    install = find_tf2_install(args.tf2_dir)
    t0 = time.perf_counter()
    catalog = AssetCatalog.from_install(
        install,
        include_hl2=not args.no_hl2,
        include_custom=not args.no_custom,
    )
    elapsed = time.perf_counter() - t0
    return install, catalog, elapsed


def _print_diagnostics(diagnostics: list[Diagnostic]) -> None:
    for d in diagnostics:
        tag = "ERROR" if d.severity == "error" else "WARN "
        print(f"  [{tag}] {d.code} ({d.stage}): {d.message}")
        if d.next_action:
            print(f"          Next: {d.next_action}")


def cmd_env(args: argparse.Namespace) -> int:
    install = find_tf2_install(args.tf2_dir)
    vpks = install.discover_vpk_archives(
        include_hl2=not args.no_hl2,
        include_custom=not args.no_custom,
    )
    tools = {name: str(p) if (p := install.tool_path(name)) else None for name in KNOWN_TOOLS}
    steamcmd_path = find_steamcmd()
    ds_dir = find_dedicated_server()

    vpk_archives = [
        {"mount": mount, "path": str(path), "size_bytes": path.stat().st_size}
        for mount, path in vpks
    ]
    payload = {
        "ok": True,
        "tf2_root": str(install.root),
        "tf_dir": str(install.tf_dir),
        "bin_dir": str(install.bin_dir),
        "steamcmd": str(steamcmd_path) if steamcmd_path else None,
        "dedicated_server": str(ds_dir) if ds_dir else None,
        "vpk_archives": vpk_archives,
        "tools": tools,
    }

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print(f"TF2 Root : {install.root}")
    print(f"Bin Dir  : {install.bin_dir}")
    print(f"SteamCMD : {steamcmd_path or 'NOT INSTALLED'}")
    print(f"Dedicated: {ds_dir or 'NOT INSTALLED'}")
    print(f"\nVPK Archives ({len(vpk_archives)}):")
    for item in vpk_archives:
        print(f"  - {item['mount']:<34} {format_bytes(item['size_bytes']):>10}")
    print("\nCompiler & Asset Tools:")
    for name, resolved in tools.items():
        status = "OK" if resolved else "MISSING"
        print(f"  - {name:<15} {status}")
    return 0


# ---------------------------------------------------------------------------
# `assets` commands
# ---------------------------------------------------------------------------


def cmd_assets_stats(args: argparse.Namespace) -> int:
    _, catalog, elapsed = _load_catalog(args)
    stats = catalog.stats()
    stats["load_seconds"] = round(elapsed, 3)

    if args.json:
        print(json.dumps(stats, indent=2))
        return 0

    print(
        f"Loaded {stats['total_assets']:,} assets ({format_bytes(stats['total_bytes'])}) "
        f"from {len(stats['sources'])} sources in {elapsed:.2f}s\n"
    )
    print("By Kind:")
    for kind, count in stats["by_kind"].items():
        print(f"  {kind:<14} {count:>8,}")

    print("\nBy Source:")
    for source, count in stats["by_source"].items():
        print(f"  {source:<36} {count:>8,}")

    print("\nTop Extensions:")
    for ext, count in stats["top_extensions"].items():
        print(f"  .{ext:<13} {count:>8,}")
    return 0


def cmd_assets_search(args: argparse.Namespace) -> int:
    limit = _normalize_limit(args.limit)
    _, catalog, elapsed = _load_catalog(args)
    skyboxes = args.kind == "skybox"
    results, total = catalog.search(
        args.query,
        kind="material" if skyboxes else args.kind,
        ext=args.ext,
        prefix=(args.prefix or "materials/skybox/") if skyboxes else args.prefix,
        source=args.source,
        shader=args.shader,
        use_regex=args.regex,
        limit=None if skyboxes else limit,
    )
    if skyboxes:
        # Show one representative VMT per usable six-sided sky.
        results = [
            item for item in results
            if item.path.lower().startswith("materials/skybox/") and item.path.lower().endswith("ft.vmt")
            and all(catalog.get(item.path[:-6] + face + ".vmt") for face in SKYBOX_SUFFIXES)
        ]
        total = len(results)
        results = results[:limit]

    if args.json:
        payload = {
            "total": total,
            "shown": len(results),
            "load_seconds": round(elapsed, 3),
            "results": [
                {
                    "path": r.path,
                    **({"skyname": r.path.split("/")[-1][:-6]} if skyboxes else {}),
                    "kind": r.kind,
                    "extension": r.extension,
                    "size": r.size,
                    "source": r.source,
                }
                for r in results
            ],
        }
        print(json.dumps(payload, indent=2))
        return 0

    if not results:
        print("No matching assets found.")
        return 0

    for item in results:
        if skyboxes:
            print(item.path.split("/")[-1][:-6])
        else:
            print(f"{item.kind:<10} {format_bytes(item.size):>10}  {item.path}")

    shown = len(results)
    if total > shown:
        print(f"\nShowing {shown:,} of {total:,} matches (use --limit 0 for all). [{elapsed:.2f}s]")
    else:
        print(f"\n{total:,} match(es). [{elapsed:.2f}s]")
    return 0


def cmd_assets_tree(args: argparse.Namespace) -> int:
    limit = _normalize_limit(args.limit)
    _, catalog, elapsed = _load_catalog(args)
    nodes = catalog.tree(args.prefix, kind=args.kind, ext=args.ext)
    total = len(nodes)
    shown_nodes = nodes if limit is None else nodes[:limit]

    if args.json:
        payload = {
            "prefix": args.prefix,
            "total": total,
            "load_seconds": round(elapsed, 3),
            "nodes": [
                {
                    "name": n.name,
                    "is_dir": n.is_dir,
                    "file_count": n.file_count,
                    "total_bytes": n.total_bytes,
                }
                for n in shown_nodes
            ],
        }
        print(json.dumps(payload, indent=2))
        return 0

    if not shown_nodes:
        print(f"No entries under '{args.prefix or '/'}'.")
        return 0

    header = args.prefix.strip("/") or "/"
    print(f"{header}  ({total} item(s), loaded in {elapsed:.2f}s)\n")
    for node in shown_nodes:
        if node.is_dir:
            print(
                f"  [DIR]  {node.name + '/':<40} {node.file_count:>7,} files  "
                f"({format_bytes(node.total_bytes)})"
            )
        else:
            print(f"  [FILE] {node.name:<40} {format_bytes(node.total_bytes):>10}")

    if total > len(shown_nodes):
        print(f"\nShowing {len(shown_nodes)} of {total} items (use --limit 0 for all).")
    return 0


def cmd_assets_info(args: argparse.Namespace) -> int:
    _, catalog, _ = _load_catalog(args)
    entry = catalog.get(args.path)
    if entry is None:
        if args.json:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": {"code": "ASSET_NOT_FOUND", "message": f"Asset not found: {args.path}"},
                    },
                    indent=2,
                )
            )
        else:
            print(f"Asset not found: {args.path}", file=sys.stderr)
        return 1

    info = inspect_asset(entry)
    if args.json:
        print(json.dumps(info, indent=2))
        return 0

    print(f"Path      : {info['path']}")
    print(f"Kind      : {info['kind']} (.{info['extension'] or 'none'})")
    print(f"Source    : {info['source']}")
    print(f"Size      : {format_bytes(info['size'])} ({info['size']:,} bytes)")
    if "crc32" in info:
        print(f"CRC32     : {info['crc32']}")

    if "mdl" in info:
        m = info["mdl"]
        print("\nStudioModel (.mdl):")
        print(f"  Version       : {m['version']}")
        print(f"  Internal Name : {m['internal_name']}")
        print(f"  Hull Size (HU): {m['hull_size_hu']}  (min={m['hull_min']}, max={m['hull_max']})")
        print(f"  View Size (HU): {m['view_size_hu']}")
        print(f"  Bones         : {m['bones']}")
        print(f"  Flags         : {m['flags']}")

    if "vtf" in info:
        v = info["vtf"]
        print("\nValve Texture (.vtf):")
        print(f"  Version      : {v['version']}")
        print(f"  Resolution   : {v['width']}x{v['height']}")
        print(f"  Format       : {v['format']}")
        print(f"  Mipmaps      : {v['mipmaps']}")
        print(f"  Frames       : {v['frames']}")
        print(f"  Reflectivity : {v['reflectivity']}")

    if "vmt" in info:
        vmt = info["vmt"]
        print("\nMaterial (.vmt):")
        print(f"  Shader : {vmt['shader']}")
        for k, val in vmt["params"].items():
            print(f"  {k:<16} = {val}")

    if "preview" in info:
        print("\nPreview:")
        for line in info["preview"].splitlines():
            print(f"  {line}")

    return 0


def cmd_assets_check(args: argparse.Namespace) -> int:
    _, catalog, _ = _load_catalog(args)
    results = catalog.check(args.paths)
    missing = [raw for raw, entry in results if entry is None]

    if args.json:
        payload = {
            "ok": len(missing) == 0,
            "missing_count": len(missing),
            "results": [
                {
                    "query": raw,
                    "exists": entry is not None,
                    "resolved_path": entry.path if entry else None,
                    "source": entry.source if entry else None,
                }
                for raw, entry in results
            ],
        }
        print(json.dumps(payload, indent=2))
        return 0 if not missing else 1

    for raw, entry in results:
        if entry is not None:
            resolved_note = f" -> {entry.path}" if entry.path.lower() != raw.lower() else ""
            print(f"[OK]      {raw}{resolved_note}  ({entry.source})")
        else:
            print(f"[MISSING] {raw}")

    return 0 if not missing else 1


def cmd_assets_extract(args: argparse.Namespace) -> int:
    limit = _normalize_limit(args.limit)
    _, catalog, _ = _load_catalog(args)
    out_dir = Path(args.output)

    exact = catalog.get(args.target)
    if exact is not None and not any(ch in args.target for ch in "*?["):
        targets = [exact]
        total = 1
    else:
        targets, total = catalog.search(args.target, kind=args.kind, limit=limit)

    if not targets:
        raise FileNotFoundError(f"No matching assets to extract for: {args.target}")

    if total > len(targets):
        raise ValueError(
            f"Matched {total:,} assets, exceeding --limit {len(targets)}. "
            "Narrow your pattern or pass --limit 0 to extract all."
        )

    written = catalog.extract(targets, out_dir)
    if args.json:
        print(json.dumps({"ok": True, "extracted": [str(p) for p in written]}, indent=2))
        return 0

    print(f"Extracted {len(written)} file(s) to {out_dir.resolve()}:")
    for p in written[:20]:
        print(f"  {p}")
    if len(written) > 20:
        print(f"  ... and {len(written) - 20} more")
    return 0


def cmd_assets_from_map(args: argparse.Namespace) -> int:
    limit = _normalize_limit(args.limit)
    install, catalog, elapsed = _load_catalog(args)
    raw_target = args.map
    candidate = Path(raw_target)
    if candidate.is_file():
        bsp_path = candidate
    else:
        name = raw_target if raw_target.lower().endswith(".bsp") else f"{raw_target}.bsp"
        bsp_path = install.maps_dir / name

    palette = extract_bsp_palette(
        bsp_path,
        catalog=catalog,
        query=args.query,
        include_tools=args.include_tools,
        include_packed=args.include_packed,
    )

    if args.json:
        payload = palette.to_dict(limit=limit)
        payload["load_seconds"] = round(elapsed, 3)
        print(json.dumps(payload, indent=2))
        return 0

    print(f"Map Palette: {palette.map_name} (VBSP v{palette.version}, loaded in {elapsed:.2f}s)")
    print(f"  Skybox : {palette.skyname or '(none)'}")
    if palette.sun:
        print(
            "  Sun    : "
            + ", ".join(f"{k}={v}" for k, v in palette.sun.items())
        )

    def _show_section(title: str, items: list[str]) -> None:
        shown = items if limit is None else items[:limit]
        print(f"\n{title} ({len(items)}):")
        if not shown:
            print("  (none)")
            return
        for item in shown:
            print(f"  {item}")
        if len(items) > len(shown):
            print(f"  ... showing {len(shown)} of {len(items)} (use --limit 0 for all)")

    _show_section("Brush Materials (LightmappedGeneric)", palette.brush_materials)
    _show_section("Static Props (.mdl)", palette.static_props)
    if palette.blend_materials:
        _show_section("Displacement Blend Materials (WorldVertexTransition)", palette.blend_materials)
    if palette.skipped_packed_materials or palette.skipped_packed_props:
        print(
            f"\nNote: skipped {palette.skipped_packed_materials} map-packed material(s) and "
            f"{palette.skipped_packed_props} map-packed prop(s) not in mounted TF2 VPKs "
            "(pass --include-packed to view them)."
        )
    return 0


# ---------------------------------------------------------------------------
# `maps` & `play` commands
# ---------------------------------------------------------------------------


def cmd_maps_list(args: argparse.Namespace) -> int:
    maps_dir = Path(args.dir)
    found: list[dict[str, str]] = []
    if maps_dir.is_dir():
        for p in sorted(maps_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".py", ".vmf"} and not p.name.startswith("_"):
                found.append({"name": p.stem, "kind": p.suffix.lstrip(".").lower(), "path": str(p)})

    if args.json:
        print(json.dumps({"ok": True, "dir": str(maps_dir.resolve()), "maps": found}, indent=2))
        return 0

    if not found:
        print(f"No map scripts (.py) or .vmf files found in {maps_dir}.")
        return 0

    print(f"Maps in {maps_dir}:")
    for item in found:
        print(f"  - {item['name']:<24} ({item['kind']})  {item['path']}")
    return 0


def cmd_maps_validate(args: argparse.Namespace) -> int:
    src = Path(args.source).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Map source not found: {src}")

    if src.suffix.lower() != ".py":
        raise ValueError(
            f"maps validate requires a Python map script (.py), got {src.name!r}. "
            "Use `tf2-forge maps build <file.vmf> --profile draft --check-assets` to validate and test-compile a raw .vmf."
        )

    vmf = load_map_script(src)
    diagnostics: list[Diagnostic] = list(validate_vmf_structure(vmf))
    if args.check_assets:
        _, catalog, _ = _load_catalog(args)
        diagnostics.extend(validate_vmf_assets(vmf, catalog))

    ok = not any(d.severity == "error" for d in diagnostics)
    if args.json:
        print(
            json.dumps(
                {
                    "ok": ok,
                    "source_path": str(src),
                    "checked_assets": bool(args.check_assets),
                    "diagnostics": [d.to_dict() for d in diagnostics],
                },
                indent=2,
            )
        )
        return 0 if ok else 1

    if ok and not diagnostics:
        print(f"[OK] {src.name} passed validation.")
    elif ok:
        print(f"[OK] {src.name} passed with {len(diagnostics)} warning(s):")
        _print_diagnostics(diagnostics)
    else:
        print(f"[FAIL] {src.name} failed validation:")
        _print_diagnostics(diagnostics)
    return 0 if ok else 1


def cmd_maps_build(args: argparse.Namespace) -> int:
    install = find_tf2_install(args.tf2_dir)
    catalog = None
    if args.check_assets:
        catalog = AssetCatalog.from_install(
            install,
            include_hl2=not args.no_hl2,
            include_custom=not args.no_custom,
        )

    res = compile_map(
        args.source,
        install,
        build_root=args.build_dir,
        profile=args.profile,
        check_assets=args.check_assets,
        install_to_tf=args.install,
        timeout_seconds=args.timeout,
        catalog=catalog,
    )

    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.ok else 1

    status = "OK" if res.ok else "FAIL"
    print(f"[{status}] {res.map_name} (profile={res.profile}, {res.elapsed_seconds:.2f}s)")
    for st in res.stages:
        st_label = "OK" if st.ok else ("TIMEOUT" if st.timed_out else f"FAIL({st.returncode})")
        print(f"  stage {st.name:<5}: {st_label:<10} ({st.elapsed_seconds:.2f}s)  log={st.log_path}")
    if res.bsp_path and res.bsp_path.is_file():
        print(f"  bsp        : {res.bsp_path} ({format_bytes(res.bsp_path.stat().st_size)})")
    if res.installed_bsp_path:
        print(f"  installed  : {res.installed_bsp_path}")
    if res.diagnostics:
        print("Diagnostics:")
        _print_diagnostics(res.diagnostics)

    return 0 if res.ok else 1


def cmd_maps_nav(args: argparse.Namespace) -> int:
    install = find_tf2_install(args.tf2_dir)
    target_path = Path(args.target)
    is_source_file = target_path.suffix.lower() in {".py", ".vmf"}

    if is_source_file and not args.inspect_only:
        catalog = None
        if args.check_assets:
            catalog = AssetCatalog.from_install(
                install,
                include_hl2=not args.no_hl2,
                include_custom=not args.no_custom,
            )
        compile_res = compile_map(
            target_path,
            install,
            build_root=args.build_dir,
            profile=args.profile,
            check_assets=args.check_assets,
            install_to_tf=True,
            catalog=catalog,
        )
        if not compile_res.ok:
            if args.json:
                print(json.dumps(compile_res.to_dict(), indent=2))
            else:
                print(f"[FAIL] Build failed for {compile_res.map_name}:")
                _print_diagnostics(compile_res.diagnostics)
            return 1
        map_name = compile_res.map_name
    else:
        map_name = target_path.stem

    rcon_host = args.rcon_host
    rcon_port = args.rcon_port
    rcon_password = args.rcon_password
    if args.use_rcon:
        rcon_host, rcon_port, rcon_password = resolve_rcon_target(
            host=rcon_host,
            port=rcon_port,
            password=rcon_password,
        )

    effective_rcon_port = rcon_port if rcon_port is not None else DEFAULT_RCON_PORT
    ds_dir_path: Path | None = Path(args.ds_dir) if args.ds_dir else None
    if ds_dir_path is None and rcon_host is not None and rcon_password is not None:
        state = load_server_state()
        if state is not None and state.ds_dir and state.host == rcon_host and state.port == effective_rcon_port:
            ds_dir_path = Path(state.ds_dir)

    maps_dir = (ds_dir_path / "tf" / "maps") if ds_dir_path is not None else install.maps_dir
    if args.inspect_only:
        nav_path = target_path if target_path.suffix.lower() == ".nav" and target_path.is_file() else (maps_dir / f"{map_name}.nav")
        bsp_path = maps_dir / f"{map_name}.bsp"
        if not nav_path.is_file():
            payload = {
                "ok": False,
                "map_name": map_name,
                "nav_path": str(nav_path),
                "diagnostics": [
                    Diagnostic(
                        code="NAV_MISSING",
                        severity="error",
                        stage="nav",
                        message=f"No navigation mesh found at {nav_path}.",
                        next_action=f"Generate one with `tf2-forge maps nav {map_name}`.",
                    ).to_dict()
                ],
            }
            if args.json:
                print(json.dumps(payload, indent=2))
            else:
                print(f"[FAIL] No navigation mesh found at {nav_path}")
            return 1

        info = inspect_nav_file(nav_path)
        bsp_match = info.matches_bsp(bsp_path)
        payload = {
            "ok": True,
            "map_name": map_name,
            "nav_info": info.to_dict(),
            "bsp_size_matches": bsp_match,
        }
        if args.json:
            print(json.dumps(payload, indent=2))
            return 0

        print(f"[OK] {nav_path.name} ({format_bytes(info.file_size_bytes)})")
        print(f"     version={info.version}.{info.sub_version}  analyzed={info.is_analyzed}  areas={info.area_count}  places={info.place_count}")
        print(f"     save_bsp_size={info.save_bsp_size}  matches_bsp={bsp_match}")
        return 0

    res = generate_nav_mesh(
        install,
        map_name,
        force=args.force,
        incremental=args.incremental,
        launch=args.launch,
        reload_map=not args.no_reload,
        timeout=args.timeout,
        copy_to=Path(args.copy_to) if args.copy_to else None,
        rcon_host=rcon_host,
        rcon_port=effective_rcon_port,
        rcon_password=rcon_password,
        maps_dir_override=maps_dir if ds_dir_path is not None else None,
    )

    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.ok else 1

    if not res.ok:
        print(f"[FAIL] Nav generation failed for `{map_name}` (state={res.state}, transport={res.transport}):")
        _print_diagnostics(res.diagnostics)
        return 1

    label = "Up to date" if res.state == "up_to_date" else "Generated"
    print(f"[OK] {label} nav mesh for `{map_name}` ({res.elapsed_seconds:.1f}s via {res.transport}) -> {res.nav_path}")
    if res.nav_info:
        print(
            f"     version={res.nav_info.version}.{res.nav_info.sub_version}  "
            f"analyzed={res.nav_info.is_analyzed}  areas={res.nav_info.area_count}  "
            f"bsp_match={res.bsp_size_matches}"
        )
    if res.copied_to:
        print(f"     copied_to: {res.copied_to}")
    if res.diagnostics:
        _print_diagnostics(res.diagnostics)
    return 0


# ---------------------------------------------------------------------------
# `server` dedicated hosting & RCON commands
# ---------------------------------------------------------------------------


def _resolve_optional_build_target(
    target: str,
    args: argparse.Namespace,
) -> tuple[str, Path | None, TF2Install | None, int | None]:
    """Build `.py`/`.vmf` map targets when passed to `server start`/`server sync`."""
    target_path = Path(target)
    is_source_file = target_path.suffix.lower() in {".py", ".vmf"}
    install: TF2Install | None = None
    if args.tf2_dir is not None:
        install = find_tf2_install(args.tf2_dir)
    else:
        try:
            install = find_tf2_install(None)
        except FileNotFoundError:
            install = None

    if is_source_file:
        if install is None:
            raise FileNotFoundError(
                "Building a .py/.vmf map script requires a local TF2 installation for vbsp/vvis/vrad."
            )
        catalog = None
        if args.check_assets:
            catalog = AssetCatalog.from_install(
                install,
                include_hl2=not args.no_hl2,
                include_custom=not args.no_custom,
            )
        compile_res = compile_map(
            target_path,
            install,
            build_root=args.build_dir,
            profile=args.profile,
            check_assets=args.check_assets,
            install_to_tf=False,
            catalog=catalog,
        )
        if not compile_res.ok or compile_res.bsp_path is None:
            if args.json:
                print(json.dumps(compile_res.to_dict(), indent=2))
            else:
                print(f"[FAIL] Build failed for {compile_res.map_name}:")
                _print_diagnostics(compile_res.diagnostics)
            return compile_res.map_name, None, install, 1
        return compile_res.map_name, compile_res.bsp_path, install, None

    if target_path.suffix.lower() == ".bsp" and target_path.is_file():
        return target_path.stem, target_path, install, None
    return target_path.stem, None, install, None


def cmd_server_status(args: argparse.Namespace) -> int:
    res = get_server_status(
        host=args.host,
        port=args.port,
        password=args.password,
        ds_dir=Path(args.ds_dir) if args.ds_dir else None,
        timeout=args.timeout,
    )
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    print(f"SteamCMD         : {res.steamcmd_path or 'NOT INSTALLED'}")
    print(f"Dedicated Server : {res.ds_dir or 'NOT INSTALLED'}")
    print(f"Managed Running  : {res.managed_running}")
    if res.state:
        print(f"  PID / Target   : {res.state.pid} ({res.state.host}:{res.state.port}, map={res.state.map_name})")
        if res.state.log_path:
            print(f"  Log            : {res.state.log_path}")
    print(f"RCON Connected   : {res.rcon_connected} ({res.host}:{res.port})")
    if res.server_status:
        st = res.server_status
        print(
            f"  Live Status    : map={st.map_name}  players={st.humans} humans, {st.bots} bots "
            f"({st.max_players} max)"
        )
        if st.hostname:
            print(f"  Hostname       : {st.hostname}")
    if res.diagnostics:
        _print_diagnostics(res.diagnostics)
    return 0


def cmd_server_install(args: argparse.Namespace) -> int:
    res = install_dedicated_server(
        ds_dir=Path(args.ds_dir) if args.ds_dir else None,
        steamcmd_path=Path(args.steamcmd) if args.steamcmd else None,
        download_steamcmd=not args.no_download_steamcmd,
        validate=not args.no_validate,
        timeout=args.timeout,
    )
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.ok else 1

    if not res.ok:
        print("[FAIL] TF2 Dedicated Server installation failed:")
        _print_diagnostics(res.diagnostics)
        return 1
    print(f"[OK] Installed TF2 Dedicated Server -> {res.ds_dir} ({res.srcds_path})")
    return 0


def cmd_server_start(args: argparse.Namespace) -> int:
    map_name, bsp_path, client_install, fail_rc = _resolve_optional_build_target(args.target, args)
    if fail_rc is not None:
        return fail_rc

    res = start_dedicated_server(
        map_name,
        ds_dir=Path(args.ds_dir) if args.ds_dir else None,
        bsp_path=bsp_path,
        client_install=client_install,
        host=args.host,
        port=args.port,
        rcon_password=args.password,
        hostname=args.hostname,
        maxplayers=args.maxplayers,
        bots=args.bots,
        difficulty=args.difficulty,
        cheats=args.cheats,
        sv_lan=not args.public,
        insecure=args.insecure,
        wait_ready=not args.no_wait,
        ready_timeout=args.timeout,
    )
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.ok else 1

    if not res.ok:
        print(f"[FAIL] Could not start dedicated server on `{map_name}`:")
        _print_diagnostics(res.diagnostics)
        return 1

    assert res.state is not None
    print(
        f"[OK] Started TF2 Dedicated Server (PID {res.state.pid}) on {res.state.host}:{res.state.port} "
        f"map=`{map_name}` rcon_ready={res.rcon_ready}"
    )
    if res.state.log_path:
        print(f"     Log: {res.state.log_path}")
    if res.diagnostics:
        _print_diagnostics(res.diagnostics)
    return 0


def cmd_server_stop(args: argparse.Namespace) -> int:
    res = stop_dedicated_server(timeout=args.timeout, force=args.force)
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.ok else 1

    if not res.ok:
        print("[FAIL] Could not stop managed dedicated server:")
        _print_diagnostics(res.diagnostics)
        return 1
    print("[OK] Stopped managed TF2 Dedicated Server.")
    if res.diagnostics:
        _print_diagnostics(res.diagnostics)
    return 0


def cmd_server_sync(args: argparse.Namespace) -> int:
    map_name, bsp_path, client_install, fail_rc = _resolve_optional_build_target(args.target, args)
    if fail_rc is not None:
        return fail_rc

    state = load_server_state()
    ds_dir = find_dedicated_server(args.ds_dir or (state.ds_dir if state and state.ds_dir else None))
    if ds_dir is None:
        diag = Diagnostic(
            code="SRCDS_NOT_FOUND",
            severity="error",
            stage="server",
            message="Could not locate TF2 Dedicated Server directory.",
            next_action="Run `tf2-forge server install` or pass `--ds-dir <path>`.",
        )
        if args.json:
            print(json.dumps({"ok": False, "diagnostics": [diag.to_dict()]}, indent=2))
        else:
            print(f"[FAIL] {diag.message}")
            print(f"       Next: {diag.next_action}")
        return 1

    host, port, pw = resolve_rcon_target(host=args.host, port=args.port, password=args.password)
    res = sync_map_to_dedicated_server(
        ds_dir,
        map_name,
        bsp_path=bsp_path,
        client_install=client_install,
        rcon_host=host if args.changelevel else None,
        rcon_port=port if args.changelevel else None,
        rcon_password=pw if args.changelevel else None,
        changelevel=args.changelevel,
    )
    if args.json:
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1

    if not res["ok"]:
        print(f"[FAIL] Could not sync `{map_name}` to dedicated server:")
        for d in res.get("diagnostics", []):
            print(f"  [ERROR] {d['code']}: {d['message']}")
        return 1
    print(f"[OK] Synced `{map_name}` -> {res['installed_bsp_path']}")
    if res["installed_nav_path"]:
        print(f"     Nav: {res['installed_nav_path']}")
    if res["changed_level"]:
        print(f"     RCON: changelevel {map_name} sent.")
    return 0


def cmd_server_rcon(args: argparse.Namespace) -> int:
    host, port, pw = resolve_rcon_target(host=args.host, port=args.port, password=args.password)
    command = " ".join(args.rcon_command).strip()
    if not command:
        raise ValueError("RCON command must not be empty.")
    res = rcon_exec(command, host=host, port=port, password=pw, timeout=args.timeout)
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.ok else 1

    if not res.ok:
        print(f"[FAIL] RCON `{command}` failed on {host}:{port}:")
        _print_diagnostics(res.diagnostics)
        return 1
    if res.output:
        print(res.output, end="" if res.output.endswith("\n") else "\n")
    return 0


def cmd_play(args: argparse.Namespace) -> int:
    install = find_tf2_install(args.tf2_dir)
    target = args.target
    target_path = Path(target)
    suffix = target_path.suffix.lower()
    is_source_file = suffix in {".py", ".vmf"}

    compile_res = None
    compiled_bsp: Path | None = None
    if is_source_file:
        catalog = None
        if args.check_assets:
            catalog = AssetCatalog.from_install(
                install,
                include_hl2=not args.no_hl2,
                include_custom=not args.no_custom,
            )
        compile_res = compile_map(
            target_path,
            install,
            build_root=args.build_dir,
            profile=args.profile,
            check_assets=args.check_assets,
            install_to_tf=False,
            catalog=catalog,
        )
        if not compile_res.ok or compile_res.bsp_path is None:
            if args.json:
                print(json.dumps(compile_res.to_dict(), indent=2))
            else:
                print(f"[FAIL] Build failed for {compile_res.map_name}:")
                _print_diagnostics(compile_res.diagnostics)
            return 1
        map_name = compile_res.map_name
        compiled_bsp = compile_res.bsp_path
    else:
        map_name = target_path.stem
        if suffix == ".bsp" and target_path.is_file():
            compiled_bsp = target_path

    launch_res = launch_or_reload_map(
        install,
        map_name,
        compiled_bsp=compiled_bsp,
        bots=args.bots,
        difficulty=args.difficulty,
        cheats=args.cheats,
        windowed=not args.fullscreen,
        width=args.width,
        height=args.height,
        insecure=args.insecure,
        rcon_password=args.rcon_password,
        rcon_port=args.rcon_port,
        public=args.public,
    )

    if args.json:
        payload = launch_res.to_dict()
        if compile_res is not None:
            payload["build"] = compile_res.to_dict()
        print(json.dumps(payload, indent=2))
        return 0 if launch_res.ok else 1

    if not launch_res.ok:
        print(f"[FAIL] Could not {launch_res.mode} {map_name}:")
        _print_diagnostics(launch_res.diagnostics)
        return 1

    verb = "Reloaded" if launch_res.mode == "reloaded" else "Launched"
    print(f"[OK] {verb} TF2 on map `{map_name}` ({launch_res.installed_bsp_path})")
    if args.bots > 0:
        print(f"     Bots: {args.bots} ({args.difficulty})")
    if launch_res.diagnostics:
        _print_diagnostics(launch_res.diagnostics)
    return 0


# ---------------------------------------------------------------------------
# `capture` commands
# ---------------------------------------------------------------------------


def cmd_capture_current(args: argparse.Namespace) -> int:
    install = find_tf2_install(args.tf2_dir)
    res = capture_current(
        install,
        out_path=args.out,
        no_hud=args.no_hud,
        quality=args.quality,
        timeout=args.timeout,
    )
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.ok else 1

    if not res.ok:
        print("[FAIL] Could not capture current view:")
        _print_diagnostics(res.diagnostics)
        return 1

    print(f"[OK] Captured current view -> {res.image_path}")
    if res.observed_pose:
        print(
            f"     Observed (getpos): pos={res.observed_pose.pos} "
            f"angles={res.observed_pose.angles}"
        )
    else:
        print(f"     Pose metadata: {res.metadata_status}")
    if res.diagnostics:
        _print_diagnostics(res.diagnostics)
    return 0


def cmd_capture_shot(args: argparse.Namespace) -> int:
    install = find_tf2_install(args.tf2_dir)
    pos = (args.pos[0], args.pos[1], args.pos[2])
    look_at = (args.look_at[0], args.look_at[1], args.look_at[2]) if args.look_at else None
    angles = (args.angles[0], args.angles[1], args.angles[2]) if args.angles else None

    res = capture_shot(
        install,
        pos=pos,
        look_at=look_at,
        angles=angles,
        out_path=args.out,
        no_hud=not args.keep_hud,
        quality=args.quality,
        settle_seconds=args.settle,
        timeout=args.timeout,
    )
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.ok else 1

    if not res.ok:
        print("[FAIL] Could not capture shot:")
        _print_diagnostics(res.diagnostics)
        return 1

    print(f"[OK] Captured shot -> {res.image_path}")
    if res.requested_pose:
        print(
            f"     Requested: pos={res.requested_pose.pos} "
            f"angles={res.requested_pose.angles}"
        )
    if res.observed_pose:
        print(
            f"     Observed : pos={res.observed_pose.pos} "
            f"angles={res.observed_pose.angles} ({res.observed_pose.source})"
        )
    print(f"     HUD restore: {res.restoration_status} | Note: player is now in spectator.")
    if res.diagnostics:
        _print_diagnostics(res.diagnostics)
    return 0


def cmd_capture_video(args: argparse.Namespace) -> int:
    install = find_tf2_install(args.tf2_dir)
    mode = args.mode

    if mode in ("realtime", "startmovie"):
        pos = (args.pos[0], args.pos[1], args.pos[2]) if args.pos else None
        look_at = (args.look_at[0], args.look_at[1], args.look_at[2]) if args.look_at else None
        angles = (args.angles[0], args.angles[1], args.angles[2]) if args.angles else None
        fps = args.fps if args.fps is not None else 60
        no_hud = bool(args.no_hud) and not bool(args.keep_hud)

        if mode == "realtime":
            duration = args.duration if args.duration is not None else 8.0
            res = capture_realtime_video(
                install,
                duration=duration,
                fps=fps,
                pos=pos,
                look_at=look_at,
                angles=angles,
                drive_cart=args.drive_cart,
                no_hud=no_hud,
                out_path=args.out,
            )
        else:
            duration = args.duration if args.duration is not None else 5.0
            res = capture_startmovie_video(
                install,
                duration=duration,
                fps=fps,
                pos=pos,
                look_at=look_at,
                angles=angles,
                drive_cart=args.drive_cart,
                no_hud=no_hud,
                out_path=args.out,
            )
    else:
        has_orbit = args.orbit is not None
        has_linear = args.from_pos is not None or args.to_pos is not None
        has_follow = args.follow_map is not None
        modes = sum([has_orbit, has_linear, has_follow])
        if modes > 1:
            raise ValueError("Specify only one of --orbit, --from/--to, or --follow-map.")
        if has_follow:
            pts = extract_map_track_points(args.follow_map)
            waypoints = path_flythrough_waypoints(
                pts,
                frames=args.frames,
                offset_z=args.height if args.height is not None else 160.0,
            )
        elif has_orbit:
            if args.radius is None or args.height is None:
                raise ValueError("--orbit requires --radius and --height.")
            center = (args.orbit[0], args.orbit[1], args.orbit[2])
            waypoints = orbit_waypoints(
                center,
                radius=args.radius,
                height=args.height,
                frames=args.frames,
                start_deg=args.start_deg,
                sweep_deg=args.sweep_deg,
            )
        elif has_linear:
            if args.from_pos is None or args.to_pos is None or args.look_at is None:
                raise ValueError("Linear flythrough requires --from, --to, and --look-at.")
            waypoints = linear_flythrough_waypoints(
                (args.from_pos[0], args.from_pos[1], args.from_pos[2]),
                (args.to_pos[0], args.to_pos[1], args.to_pos[2]),
                (args.look_at[0], args.look_at[1], args.look_at[2]),
                frames=args.frames,
            )
        else:
            raise ValueError(
                "Specify `--mode realtime|startmovie`, `--follow-map maps/<pl_map>.py`, "
                "`--orbit CX CY CZ --radius R --height Z`, or `--from ... --to ... --look-at ...`."
            )

        res = capture_flythrough_video(
            install,
            waypoints=waypoints,
            out_path=args.out,
            fps=args.fps if args.fps is not None else 15,
            no_hud=not args.keep_hud,
            quality=args.quality,
            settle_seconds=args.settle,
        )

    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.ok else 1

    if not res.ok:
        print(f"[FAIL] Could not capture {res.mode} video:")
        _print_diagnostics(res.diagnostics)
        return 1

    print(
        f"[OK] Captured {res.mode} video ({res.frame_count} frames, {res.duration_seconds:.2f}s @ {res.output_fps}fps) "
        f"-> {res.video_path}"
    )
    print(f"     HUD restore: {res.restoration_status} | {res.note}")
    if res.diagnostics:
        _print_diagnostics(res.diagnostics)
    return 0


def cmd_capture_payload_run(args: argparse.Namespace) -> int:
    install = find_tf2_install(args.tf2_dir)
    target = args.target
    target_path = Path(target)
    if target_path.suffix.lower() in {".py", ".vmf"}:
        compile_res = compile_map(target_path, install, profile="fast", install_to_tf=True)
        if not compile_res.ok:
            if args.json:
                print(json.dumps(compile_res.to_dict(), indent=2))
            else:
                print(f"[FAIL] Build failed for {compile_res.map_name}:")
                _print_diagnostics(compile_res.diagnostics)
            return 1
        map_name = compile_res.map_name
    else:
        map_name = target_path.stem

    no_hud: bool | None = None
    if args.no_hud:
        no_hud = True
    elif args.keep_hud:
        no_hud = False

    allow_reteleport: bool | None = True if args.allow_reteleport else (False if args.strict_ride else None)

    if args.camera == "surround":
        views = [v.strip().lower() for v in args.views.split(",") if v.strip()]
        if not views:
            raise ValueError("--views must specify at least one directional view (e.g. forward,right,back,left).")
        runs = capture_payload_surround(
            install,
            map_name,
            views=views,
            out_dir=args.out,
            cappers=args.cappers,
            timescale=args.timescale,
            fps=args.fps,
            max_duration=args.max_duration,
            no_hud=no_hud,
            allow_reteleport=allow_reteleport,
            cam_height=args.cam_height,
        )
        ok = all(r.ok for r in runs)
        if args.json:
            print(
                json.dumps(
                    {
                        "ok": ok,
                        "map_name": map_name,
                        "camera_mode": "surround",
                        "runs": [r.to_dict() for r in runs],
                    },
                    indent=2,
                )
            )
            return 0 if ok else 1
        for r in runs:
            status = "OK" if r.ok else "FAIL"
            print(
                f"[{status}] {r.map_name} ({r.camera_mode}): {r.progress_percent:.1f}% "
                f"({len(r.checkpoints_reached)}/{r.checkpoints_total} CPs, goal={r.reached_goal}) -> {r.video_path}"
            )
            if r.diagnostics:
                _print_diagnostics(r.diagnostics)
        return 0 if ok else 1

    res = capture_payload_run(
        install,
        map_name,
        camera_mode=args.camera,
        cappers=args.cappers,
        timescale=args.timescale,
        fps=args.fps,
        max_duration=args.max_duration,
        no_hud=no_hud,
        reload_map=not args.no_reload,
        allow_reteleport=allow_reteleport,
        out_path=args.out,
        cam_height=args.cam_height,
    )
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.ok else 1

    if not res.ok:
        print(f"[FAIL] Could not record payload-run for {res.map_name}:")
        _print_diagnostics(res.diagnostics)
        return 1

    print(
        f"[OK] Recorded {res.map_name} ({res.camera_mode}, {res.wall_duration_seconds:.1f}s @ {res.output_fps}fps, "
        f"{res.timescale:g}x): {res.progress_percent:.1f}% "
        f"({len(res.checkpoints_reached)}/{res.checkpoints_total} CPs, goal={res.reached_goal}, "
        f"reteleports={res.bot_reteleports}) -> {res.video_path}"
    )
    if res.diagnostics:
        _print_diagnostics(res.diagnostics)
    return 0


# ---------------------------------------------------------------------------
# `player` controller commands
# ---------------------------------------------------------------------------


def cmd_player_join(args: argparse.Namespace) -> int:
    install = find_tf2_install(args.tf2_dir)
    res = player_join(install, team=args.team, player_class=args.player_class)
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.ok else 1
    if not res.ok:
        print(f"[FAIL] Could not join {args.team}:")
        _print_diagnostics(res.diagnostics)
        return 1
    print(f"[OK] Joined {args.team} ({args.player_class}) -> pos={res.end_pose.pos if res.end_pose else None}")
    return 0


def cmd_player_move(args: argparse.Namespace) -> int:
    install = find_tf2_install(args.tf2_dir)
    res = player_move(
        install,
        action=args.direction,
        duration=args.duration,
        yaw=args.yaw,
        pitch=args.pitch,
        jump=args.jump,
        duck=args.duck,
    )
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.ok and not res.stuck else 1
    status = "STUCK" if res.stuck else ("OK" if res.ok else "FAIL")
    print(
        f"[{status}] Moved {args.direction} for {args.duration:.2f}s "
        f"(horiz={res.horizontal_moved_hu:.1f} HU, 3d={res.distance_moved_hu:.1f} HU) "
        f"-> pos={res.end_pose.pos if res.end_pose else None}"
    )
    if res.diagnostics:
        _print_diagnostics(res.diagnostics)
    return 0 if res.ok and not res.stuck else 1


def cmd_player_walk(args: argparse.Namespace) -> int:
    install = find_tf2_install(args.tf2_dir)
    waypoints = [(pt[0], pt[1], pt[2]) for pt in args.to]
    res = player_walk_to(
        install,
        waypoints,
        step_seconds=args.step,
        arrival_radius=args.radius,
        timeout=args.timeout,
        auto_jump=not args.no_jump,
    )
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.ok else 1
    status = "OK" if res.ok else "FAIL"
    print(
        f"[{status}] Walked {res.waypoints_reached}/{res.waypoints_total} waypoints "
        f"({res.total_distance_hu:.1f} HU in {res.elapsed_seconds:.1f}s, stuck={res.stuck})"
    )
    if res.diagnostics:
        _print_diagnostics(res.diagnostics)
    return 0 if res.ok else 1


def cmd_player_test_spawn(args: argparse.Namespace) -> int:
    install = find_tf2_install(args.tf2_dir)
    res = test_spawn_exit(
        install,
        team=args.team,
        player_class=args.player_class,
        walk_seconds=args.duration,
        min_move_hu=args.min_distance,
    )
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.ok else 1
    status = "OK" if res.ok else "FAIL"
    print(
        f"[{status}] Spawn exit test ({args.team}/{args.player_class}): moved {res.displacement_hu:.1f} HU "
        f"(start={res.start_pose.pos if res.start_pose else None} -> end={res.end_pose.pos if res.end_pose else None})"
    )
    if res.diagnostics:
        _print_diagnostics(res.diagnostics)
    return 0 if res.ok else 1


# ---------------------------------------------------------------------------
# `preview` 2D/3D web map & nav-mesh previewer (`#12`)
# ---------------------------------------------------------------------------


def cmd_preview(args: argparse.Namespace) -> int:
    install: TF2Install | None = None
    catalog: AssetCatalog | None = None
    if args.tf2_dir is not None:
        install = find_tf2_install(args.tf2_dir)
    else:
        try:
            install = find_tf2_install(None)
        except FileNotFoundError:
            install = None
    if install is not None and not args.no_assets:
        catalog = AssetCatalog.from_install(
            install,
            include_hl2=not args.no_hl2,
            include_custom=not args.no_custom,
        )

    if args.export or args.json:
        scene = build_preview_scene(
            args.target,
            nav_path=args.nav,
            install=install,
            catalog=catalog,
            include_prop_meshes=not args.no_meshes,
            sightline_warn_hu=args.sightline_warn,
        )
        exported_path: Path | None = None
        if args.export:
            exported_path = export_standalone_html(scene, args.export)

        if args.json:
            payload: dict[str, object] = {
                "ok": True,
                "map_name": scene.map_name,
                "source_path": scene.source_path,
                "exported_html": str(exported_path) if exported_path else None,
                "bounds": {
                    "min": [round(v, 1) for v in scene.bounds_min],
                    "max": [round(v, 1) for v in scene.bounds_max],
                },
                "stats": scene.stats,
                "sightlines": scene.sightlines,
                "diagnostics": scene.diagnostics,
            }
            print(json.dumps(payload, indent=2))
            return 0

        assert exported_path is not None
        print(f"[OK] Exported standalone 2D/3D preview -> {exported_path}")
        print(
            f"     brushes={scene.stats['world_brush_count']}  props={scene.stats['prop_count']} "
            f"({scene.stats['prop_meshes_loaded']} 3D meshes)  nav={scene.stats['nav_area_count']} "
            f"(snags={scene.stats['nav_snag_count']})  sightlines={scene.stats['sightline_count']} "
            f"(warnings={scene.stats['sightline_warnings']})"
        )
        return 0

    run_preview_server(
        args.target,
        nav_path=args.nav,
        install=install,
        catalog=catalog,
        host=args.host,
        port=args.port,
        open_browser=not args.no_open,
        include_prop_meshes=not args.no_meshes,
        sightline_warn_hu=args.sightline_warn,
    )
    return 0


# ---------------------------------------------------------------------------
# Parser & Entry Point
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tf2-forge",
        description="Unified creator toolkit and asset explorer for Team Fortress 2.",
    )
    parser.add_argument("--version", action="version", version=f"tf2-forge {__version__}")
    parser.add_argument(
        "--tf2-dir",
        default=None,
        help="Path to Team Fortress 2 installation (defaults to auto-detect / TF2_DIR).",
    )
    parser.add_argument(
        "--no-hl2",
        action="store_true",
        help="Exclude shared hl2/ VPK archives.",
    )
    parser.add_argument(
        "--no-custom",
        action="store_true",
        help="Exclude tf/custom/ VPKs and loose mod folders.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # `tf2-forge env`
    p_env = subparsers.add_parser("env", help="Inspect detected TF2 install, VPKs, and tools.")
    p_env.add_argument("--json", action="store_true", help="Output as JSON.")
    p_env.set_defaults(func=cmd_env)

    # `tf2-forge assets ...`
    p_assets = subparsers.add_parser("assets", help="Explore TF2 VPK & custom assets.")
    assets_sub = p_assets.add_subparsers(dest="assets_command", required=True)

    p_stats = assets_sub.add_parser("stats", help="Show asset counts by kind, source, and ext.")
    p_stats.add_argument("--json", action="store_true", help="Output as JSON.")
    p_stats.set_defaults(func=cmd_assets_stats)

    p_search = assets_sub.add_parser("search", help="Search assets by keywords, glob, or regex.")
    p_search.add_argument("query", nargs="?", default="", help="Keywords, glob, or regex pattern.")
    p_search.add_argument("--kind", choices=(*VALID_KINDS, "skybox"), help="Filter by kind, or list complete skyboxes.")
    p_search.add_argument("--ext", help="Filter by file extension (e.g. mdl, vmt, vtf, wav).")
    p_search.add_argument("--prefix", help="Filter by virtual path prefix (e.g. models/props_2fort).")
    p_search.add_argument("--source", help="Filter by mount source (e.g. tf2_misc, hl2, custom).")
    p_search.add_argument("--regex", action="store_true", help="Treat query as a regex.")
    p_search.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Max results to display (0 = unlimited, default: 50).",
    )
    p_search.add_argument(
        "--shader",
        default=None,
        help="Filter .vmt materials by exact shader name (e.g. LightmappedGeneric).",
    )
    p_search.add_argument("--json", action="store_true", help="Output as JSON.")
    p_search.set_defaults(func=cmd_assets_search)

    p_tree = assets_sub.add_parser("tree", help="Browse virtual directories and file counts.")
    p_tree.add_argument("prefix", nargs="?", default="", help="Virtual directory prefix.")
    p_tree.add_argument("--kind", choices=VALID_KINDS, help="Filter by asset kind.")
    p_tree.add_argument("--ext", help="Filter by file extension.")
    p_tree.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Max entries to display (0 = unlimited, default: 100).",
    )
    p_tree.add_argument("--json", action="store_true", help="Output as JSON.")
    p_tree.set_defaults(func=cmd_assets_tree)

    p_info = assets_sub.add_parser(
        "info",
        help="Inspect asset metadata (.mdl dimensions, .vtf resolution, .vmt shader/params).",
    )
    p_info.add_argument("path", help="Virtual path (or Hammer material name like concrete/concretewall001a).")
    p_info.add_argument("--json", action="store_true", help="Output as JSON.")
    p_info.set_defaults(func=cmd_assets_info)

    p_check = assets_sub.add_parser("check", help="Verify whether one or more asset paths exist.")
    p_check.add_argument("paths", nargs="+", help="Virtual asset paths to verify.")
    p_check.add_argument("--json", action="store_true", help="Output as JSON.")
    p_check.set_defaults(func=cmd_assets_check)

    p_extract = assets_sub.add_parser("extract", help="Extract an asset or pattern from VPKs.")
    p_extract.add_argument("target", help="Exact virtual path or search/glob pattern.")
    p_extract.add_argument("-o", "--output", required=True, help="Output directory.")
    p_extract.add_argument("--kind", choices=VALID_KINDS, help="Filter by asset kind for patterns.")
    p_extract.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Safety cap for pattern extraction (0 = unlimited, default: 100).",
    )
    p_extract.add_argument("--json", action="store_true", help="Output as JSON.")
    p_extract.set_defaults(func=cmd_assets_extract)

    p_fmap = assets_sub.add_parser(
        "from-map",
        help="Extract skybox, sun lighting, brush materials, and static props from an installed .bsp map.",
    )
    p_fmap.add_argument("map", help="Map name (e.g. pl_upward, ctf_2fort) or path to a .bsp file.")
    p_fmap.add_argument("--query", default="", help="Optional multi-term filter on materials/props.")
    p_fmap.add_argument(
        "--limit",
        type=int,
        default=30,
        help="Max items per section (0 = unlimited, default: 30).",
    )
    p_fmap.add_argument("--include-tools", action="store_true", help="Include tools/* materials.")
    p_fmap.add_argument(
        "--include-packed",
        action="store_true",
        help="Include custom assets packed inside the BSP that are not in mounted VPKs.",
    )
    p_fmap.add_argument("--json", action="store_true", help="Output as JSON.")
    p_fmap.set_defaults(func=cmd_assets_from_map)

    # `tf2-forge maps ...`
    p_maps = subparsers.add_parser("maps", help="Validate and compile programmatic TF2 maps.")
    maps_sub = p_maps.add_subparsers(dest="maps_command", required=True)
    from tf2_forge.studio_cli import register
    register(maps_sub, assets_sub)

    p_mlist = maps_sub.add_parser("list", help="List map scripts (.py) and .vmf files.")
    p_mlist.add_argument("--dir", default="maps", help="Directory to scan (default: maps).")
    p_mlist.add_argument("--json", action="store_true", help="Output as JSON.")
    p_mlist.set_defaults(func=cmd_maps_list)

    p_mval = maps_sub.add_parser("validate", help="Validate a Python map script structure (and optionally assets).")
    p_mval.add_argument("source", help="Path to a Python map script (`def build() -> VMFMap`).")
    p_mval.add_argument(
        "--check-assets",
        action="store_true",
        help="Also verify skybox faces, materials, and models exist in mounted TF2/HL2/custom catalog.",
    )
    p_mval.add_argument("--json", action="store_true", help="Output as JSON.")
    p_mval.set_defaults(func=cmd_maps_validate)

    p_mbuild = maps_sub.add_parser("build", help="Compile a map script or .vmf into a .bsp.")
    p_mbuild.add_argument("source", help="Path to a Python map script (`def build() -> VMFMap`) or .vmf.")
    p_mbuild.add_argument(
        "--profile",
        choices=VALID_PROFILES,
        default="fast",
        help="Compile profile: draft (vbsp only), fast (default), or final.",
    )
    p_mbuild.add_argument(
        "--check-assets",
        action="store_true",
        help="Verify skybox faces, materials, and models exist in asset catalog before compiling.",
    )
    p_mbuild.add_argument(
        "--install",
        action="store_true",
        help="Copy the newly compiled .bsp into TF2's tf/maps/ directory.",
    )
    p_mbuild.add_argument(
        "--build-dir",
        default="build",
        help="Staging root directory for per-map clean builds (default: build).",
    )
    p_mbuild.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Per-stage compiler timeout in seconds.",
    )
    p_mbuild.add_argument("--json", action="store_true", help="Output as JSON.")
    p_mbuild.set_defaults(func=cmd_maps_build)

    p_mnav = maps_sub.add_parser(
        "nav",
        help="Generate, verify, or inspect a TF2 .nav navigation mesh for bots.",
    )
    p_mnav.add_argument(
        "target",
        help="Map name (e.g. koth_forge_arena), .py/.vmf map script (auto-built), or .nav file (with --inspect-only).",
    )
    p_mnav.add_argument("--inspect-only", action="store_true", help="Inspect existing .nav header without generating.")
    p_mnav.add_argument("--force", action="store_true", help="Regenerate even if an up-to-date .nav already exists.")
    p_mnav.add_argument("--incremental", action="store_true", help="Use nav_generate_incremental + nav_analyze + nav_save.")
    p_mnav.add_argument("--launch", action="store_true", help="Launch TF2 automatically if not already running.")
    p_mnav.add_argument("--no-reload", action="store_true", help="Skip reloading the map before nav_generate.")
    p_mnav.add_argument("--timeout", type=float, default=180.0, help="Nav generation timeout in seconds (default: 180).")
    p_mnav.add_argument("--copy-to", default=None, help="Optional extra destination path to copy the verified .nav.")
    p_mnav.add_argument("--use-rcon", action="store_true", help="Drive nav_generate via RCON (uses managed server state if host/password omitted).")
    p_mnav.add_argument("--rcon-host", default=None, help="RCON host (enables RCON transport when paired with --rcon-password).")
    p_mnav.add_argument("--rcon-port", type=int, default=None, help=f"RCON port (default: {DEFAULT_RCON_PORT}).")
    p_mnav.add_argument("--rcon-password", default=None, help="RCON password.")
    p_mnav.add_argument("--ds-dir", default=None, help="Dedicated server root directory (when generating nav on srcds).")
    p_mnav.add_argument("--profile", choices=VALID_PROFILES, default="fast", help="Compile profile if target is .py/.vmf.")
    p_mnav.add_argument("--check-assets", action="store_true", help="Validate assets if compiling .py/.vmf.")
    p_mnav.add_argument("--build-dir", default="build", help="Build staging directory (default: build).")
    p_mnav.add_argument("--json", action="store_true", help="Output as JSON.")
    p_mnav.set_defaults(func=cmd_maps_nav)

    # `tf2-forge server ...`
    p_srv = subparsers.add_parser(
        "server",
        help="Manage a local TF2 Dedicated Server (SteamCMD/srcds) and execute Source RCON commands.",
    )
    srv_sub = p_srv.add_subparsers(dest="server_command", required=True)

    p_sstat = srv_sub.add_parser("status", help="Show SteamCMD/srcds paths, managed server state, and live RCON status.")
    p_sstat.add_argument("--host", default=None, help=f"RCON host (default: managed state or {DEFAULT_RCON_HOST}).")
    p_sstat.add_argument("--port", type=int, default=None, help=f"RCON port (default: managed state or {DEFAULT_RCON_PORT}).")
    p_sstat.add_argument("--password", default=None, help="RCON password (default: managed state or TF2_FORGE_RCON_PASSWORD).")
    p_sstat.add_argument("--ds-dir", default=None, help="Explicit TF2 Dedicated Server directory.")
    p_sstat.add_argument("--timeout", type=float, default=3.0, help="RCON status timeout in seconds (default: 3).")
    p_sstat.add_argument("--json", action="store_true", help="Output as JSON.")
    p_sstat.set_defaults(func=cmd_server_status)

    p_sinst = srv_sub.add_parser("install", help="Install or update TF2 Dedicated Server (App ID 232250) via SteamCMD.")
    p_sinst.add_argument("--ds-dir", default=None, help="Target install directory for TF2 Dedicated Server.")
    p_sinst.add_argument("--steamcmd", default=None, help="Path to existing steamcmd executable.")
    p_sinst.add_argument("--no-download-steamcmd", action="store_true", help="Fail instead of auto-downloading SteamCMD on Windows.")
    p_sinst.add_argument("--no-validate", action="store_true", help="Skip SteamCMD `validate` step.")
    p_sinst.add_argument("--timeout", type=float, default=1800.0, help="SteamCMD timeout in seconds (default: 1800).")
    p_sinst.add_argument("--json", action="store_true", help="Output as JSON.")
    p_sinst.set_defaults(func=cmd_server_install)

    p_sstart = srv_sub.add_parser("start", help="Start a local TF2 Dedicated Server (srcds) with RCON enabled.")
    p_sstart.add_argument("target", help="Map name, .bsp, or .py/.vmf map script (auto-compiled & synced).")
    p_sstart.add_argument("--ds-dir", default=None, help="TF2 Dedicated Server directory (auto-detected if omitted).")
    p_sstart.add_argument("--host", default=DEFAULT_RCON_HOST, help=f"Bind/RCON IP (default: {DEFAULT_RCON_HOST}).")
    p_sstart.add_argument("--port", type=int, default=DEFAULT_RCON_PORT, help=f"Server/RCON port (default: {DEFAULT_RCON_PORT}).")
    p_sstart.add_argument("--password", default=None, help="RCON password (auto-generated securely if omitted).")
    p_sstart.add_argument("--hostname", default="TF2 Forge Local Server", help="Server hostname.")
    p_sstart.add_argument("--maxplayers", type=int, default=24, help="Max player slots (default: 24).")
    p_sstart.add_argument("--bots", type=int, default=0, help="Initial tf_bot_quota (default: 0).")
    p_sstart.add_argument("--difficulty", choices=VALID_DIFFICULTIES, default="normal", help="Bot difficulty (default: normal).")
    p_sstart.add_argument("--cheats", action="store_true", help="Enable sv_cheats 1.")
    p_sstart.add_argument("--public", action="store_true", help="Set sv_lan 0 (default is sv_lan 1 for safe local dev).")
    p_sstart.add_argument("--insecure", action="store_true", help="Pass -insecure (disables VAC).")
    p_sstart.add_argument("--no-wait", action="store_true", help="Return immediately without waiting for RCON readiness.")
    p_sstart.add_argument("--timeout", type=float, default=35.0, help="RCON readiness timeout in seconds (default: 35).")
    p_sstart.add_argument("--profile", choices=VALID_PROFILES, default="fast", help="Compile profile if target is .py/.vmf.")
    p_sstart.add_argument("--check-assets", action="store_true", help="Validate assets if compiling .py/.vmf.")
    p_sstart.add_argument("--build-dir", default="build", help="Build staging directory (default: build).")
    p_sstart.add_argument("--json", action="store_true", help="Output as JSON.")
    p_sstart.set_defaults(func=cmd_server_start)

    p_sstop = srv_sub.add_parser("stop", help="Gracefully stop the managed TF2 Dedicated Server via RCON quit.")
    p_sstop.add_argument("--timeout", type=float, default=10.0, help="Wait timeout in seconds (default: 10).")
    p_sstop.add_argument("--force", action="store_true", help="Terminate the managed srcds PID if graceful RCON quit times out.")
    p_sstop.add_argument("--json", action="store_true", help="Output as JSON.")
    p_sstop.set_defaults(func=cmd_server_stop)

    p_ssync = srv_sub.add_parser("sync", help="Sync a map's .bsp (and .nav) into the dedicated server and optionally changelevel.")
    p_ssync.add_argument("target", help="Map name, .bsp, or .py/.vmf map script.")
    p_ssync.add_argument("--ds-dir", default=None, help="TF2 Dedicated Server directory.")
    p_ssync.add_argument("--changelevel", action="store_true", help="Switch the running server to this map via RCON changelevel.")
    p_ssync.add_argument("--host", default=None, help="RCON host.")
    p_ssync.add_argument("--port", type=int, default=None, help="RCON port.")
    p_ssync.add_argument("--password", default=None, help="RCON password.")
    p_ssync.add_argument("--profile", choices=VALID_PROFILES, default="fast", help="Compile profile if target is .py/.vmf.")
    p_ssync.add_argument("--check-assets", action="store_true", help="Validate assets if compiling .py/.vmf.")
    p_ssync.add_argument("--build-dir", default="build", help="Build staging directory (default: build).")
    p_ssync.add_argument("--json", action="store_true", help="Output as JSON.")
    p_ssync.set_defaults(func=cmd_server_sync)

    p_srcon = srv_sub.add_parser("rcon", help="Execute a console command on a TF2 server over Source RCON.")
    p_srcon.add_argument("rcon_command", nargs="+", help="Console command to execute (e.g. status, changelevel koth_forge_arena).")
    p_srcon.add_argument("--host", default=None, help=f"RCON host (default: managed state or {DEFAULT_RCON_HOST}).")
    p_srcon.add_argument("--port", type=int, default=None, help=f"RCON port (default: managed state or {DEFAULT_RCON_PORT}).")
    p_srcon.add_argument("--password", default=None, help="RCON password (default: managed state or TF2_FORGE_RCON_PASSWORD).")
    p_srcon.add_argument("--timeout", type=float, default=5.0, help="RCON timeout in seconds (default: 5).")
    p_srcon.add_argument("--json", action="store_true", help="Output as JSON.")
    p_srcon.set_defaults(func=cmd_server_rcon)

    # `tf2-forge play <target>`
    p_play = subparsers.add_parser(
        "play",
        help="Build (if given a .py/.vmf) and launch or hot-reload TF2 via -hijack.",
    )
    p_play.add_argument(
        "target",
        help="Python map script (.py), .vmf file (auto-compiled), or installed map name.",
    )
    p_play.add_argument("--profile", choices=VALID_PROFILES, default="fast", help="Compile profile (default: fast).")
    p_play.add_argument("--check-assets", action="store_true", help="Validate assets before compiling.")
    p_play.add_argument("--build-dir", default="build", help="Build staging directory (default: build).")
    p_play.add_argument("--bots", type=int, default=0, help="Number of TF2 bots to spawn (default: 0).")
    p_play.add_argument(
        "--difficulty",
        choices=VALID_DIFFICULTIES,
        default="normal",
        help="Bot difficulty (default: normal).",
    )
    p_play.add_argument("--cheats", action="store_true", help="Enable sv_cheats 1.")
    p_play.add_argument("--fullscreen", action="store_true", help="Launch fullscreen instead of windowed mode.")
    p_play.add_argument("--width", type=int, default=1280, help="Window width in windowed mode (default: 1280).")
    p_play.add_argument("--height", type=int, default=720, help="Window height in windowed mode (default: 720).")
    p_play.add_argument("--insecure", action="store_true", help="Pass -insecure (disables VAC for local dev).")
    p_play.add_argument(
        "--public",
        action="store_true",
        help="Send +sv_lan 0 instead of the default +sv_lan 1 before +map.",
    )
    p_play.add_argument(
        "--rcon-password",
        default=None,
        help="Enable local listen-server RCON (-usercon) with this password.",
    )
    p_play.add_argument(
        "--rcon-port",
        type=int,
        default=DEFAULT_RCON_PORT,
        help=f"Listen-server hostport when --rcon-password is set (default: {DEFAULT_RCON_PORT}).",
    )
    p_play.add_argument("--json", action="store_true", help="Output as JSON.")
    p_play.set_defaults(func=cmd_play)

    # `tf2-forge capture ...`
    p_cap = subparsers.add_parser("capture", help="Capture screenshots and scripted flythrough videos from TF2.")
    cap_sub = p_cap.add_subparsers(dest="capture_command", required=True)

    p_ccurr = cap_sub.add_parser(
        "current",
        help="Capture a screenshot of the user's current TF2 view and observed getpos coordinates.",
    )
    p_ccurr.add_argument("-o", "--out", default=None, help="Output JPEG path (default: build/captures/current_*.jpg).")
    p_ccurr.add_argument("--no-hud", action="store_true", help="Temporarily hide HUD (restores original cl_drawhud).")
    p_ccurr.add_argument("--quality", type=int, default=95, help="JPEG quality 1-100 (default: 95).")
    p_ccurr.add_argument("--timeout", type=float, default=8.0, help="Capture timeout in seconds (default: 8).")
    p_ccurr.add_argument("--json", action="store_true", help="Output as JSON.")
    p_ccurr.set_defaults(func=cmd_capture_current)

    p_cshot = cap_sub.add_parser(
        "shot",
        help="Move camera in spectator free-look to exact coordinates and capture a JPEG.",
    )
    p_cshot.add_argument("--pos", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"), help="Camera position (HU).")
    p_cshot.add_argument("--look-at", nargs=3, type=float, default=None, metavar=("TX", "TY", "TZ"), help="Target point to aim at.")
    p_cshot.add_argument("--angles", nargs=3, type=float, default=None, metavar=("P", "Y", "R"), help="Explicit pitch yaw roll.")
    p_cshot.add_argument("-o", "--out", default=None, help="Output JPEG path (default: build/captures/shot_*.jpg).")
    p_cshot.add_argument("--keep-hud", action="store_true", help="Keep HUD visible instead of temporarily hiding it.")
    p_cshot.add_argument("--quality", type=int, default=95, help="JPEG quality 1-100 (default: 95).")
    p_cshot.add_argument("--settle", type=float, default=0.45, help="Settle delay in seconds (default: 0.45).")
    p_cshot.add_argument("--timeout", type=float, default=8.0, help="Capture timeout in seconds (default: 8).")
    p_cshot.add_argument("--json", action="store_true", help="Output as JSON.")
    p_cshot.set_defaults(func=cmd_capture_shot)

    p_cvid = cap_sub.add_parser(
        "video",
        help="Capture video from TF2: stepped flythrough, 60 FPS real-time (gdigrab), or 60 FPS in-engine startmovie.",
    )
    p_cvid.add_argument(
        "--mode",
        choices=("stepped", "realtime", "startmovie"),
        default="stepped",
        help="Capture mode: stepped (waypoint flythrough, default), realtime (60fps gdigrab), or startmovie (60fps in-engine).",
    )
    p_cvid.add_argument("--duration", type=float, default=None, help="Recording duration in seconds (realtime: 8s, startmovie: 5s).")
    p_cvid.add_argument("--pos", nargs=3, type=float, default=None, metavar=("X", "Y", "Z"), help="Optional spectator camera position (realtime/startmovie).")
    p_cvid.add_argument("--angles", nargs=3, type=float, default=None, metavar=("P", "Y", "R"), help="Optional camera angles (realtime/startmovie with --pos).")
    p_cvid.add_argument(
        "--drive-cart",
        type=int,
        choices=(0, 1, 2, 3),
        default=0,
        help="Drive Payload cart at cap speed 1..3 during realtime/startmovie recording (default: 0).",
    )
    p_cvid.add_argument("--from", dest="from_pos", nargs=3, type=float, default=None, metavar=("X", "Y", "Z"), help="Start position (stepped linear mode).")
    p_cvid.add_argument("--to", dest="to_pos", nargs=3, type=float, default=None, metavar=("X", "Y", "Z"), help="End position (stepped linear mode).")
    p_cvid.add_argument("--look-at", nargs=3, type=float, default=None, metavar=("TX", "TY", "TZ"), help="Look-at target (linear mode or realtime/startmovie with --pos).")
    p_cvid.add_argument("--follow-map", default=None, help="Follow the path_track chain of a Payload Python map script (stepped mode).")
    p_cvid.add_argument("--orbit", nargs=3, type=float, default=None, metavar=("CX", "CY", "CZ"), help="Orbit center point (stepped orbit mode).")
    p_cvid.add_argument("--radius", type=float, default=None, help="Orbit radius in HU.")
    p_cvid.add_argument("--height", type=float, default=None, help="Orbit/follow camera Z height in HU.")
    p_cvid.add_argument("--start-deg", type=float, default=0.0, help="Orbit starting angle in degrees (default: 0).")
    p_cvid.add_argument("--sweep-deg", type=float, default=360.0, help="Orbit sweep angle in degrees (default: 360).")
    p_cvid.add_argument("--frames", type=int, default=36, help="Total frames to capture in stepped mode (2-240, default: 36).")
    p_cvid.add_argument("--fps", type=int, default=None, help="Output video FPS (default: 15 stepped, 60 realtime/startmovie).")
    p_cvid.add_argument("-o", "--out", default=None, help="Output .mp4 path (default: build/captures/<mode>_*.mp4).")
    p_cvid.add_argument("--keep-hud", action="store_true", help="Keep HUD visible during capture.")
    p_cvid.add_argument("--no-hud", action="store_true", help="Temporarily hide HUD during realtime/startmovie capture (restores original value).")
    p_cvid.add_argument("--quality", type=int, default=90, help="Frame JPEG quality 1-100 in stepped mode (default: 90).")
    p_cvid.add_argument("--settle", type=float, default=0.16, help="Per-frame settle delay in seconds in stepped mode (default: 0.16).")
    p_cvid.add_argument("--json", action="store_true", help="Output as JSON.")
    p_cvid.set_defaults(func=cmd_capture_video)

    p_cpl = cap_sub.add_parser(
        "payload-run",
        help="Record a full-map 60 FPS Payload capping run (chase, director, or 4-way surround views).",
    )
    p_cpl.add_argument(
        "target",
        help="Installed Payload map name (e.g. pl_frontier_final, pl_odyssey, pl_frontier_odyssey) or .py map script.",
    )
    p_cpl.add_argument(
        "--camera",
        choices=("chase", "director", "forward", "right", "back", "left", "surround"),
        default="chase",
        help="Camera mode: chase (3rd-person BLU bot), director (multi-angle cuts), forward/right/back/left, or surround (all 4 views).",
    )
    p_cpl.add_argument(
        "--views",
        default="forward,right,back,left",
        help="Comma-separated directional views when using --camera surround (default: forward,right,back,left).",
    )
    p_cpl.add_argument("--cappers", type=int, choices=(1, 2, 3), default=3, help="Number of BLU puppet capper bots (default: 3).")
    p_cpl.add_argument("--timescale", type=float, default=2.0, help="Simulation speed multiplier 0.5-6.0 (default: 2.0).")
    p_cpl.add_argument("--fps", type=int, default=60, help="Output video FPS (default: 60).")
    p_cpl.add_argument("--max-duration", type=float, default=120.0, help="Max wall-clock recording seconds per run (default: 120).")
    p_cpl.add_argument(
        "--cam-height",
        type=float,
        default=None,
        help="Camera Z offset above cart for directional/surround views (default: 176 for flatbed/Lil' Chew Chew, 140 otherwise).",
    )
    p_cpl.add_argument("-o", "--out", default=None, help="Output .mp4 path (or directory for --camera surround).")
    p_cpl.add_argument("--no-hud", action="store_true", help="Hide HUD during recording.")
    p_cpl.add_argument("--keep-hud", action="store_true", help="Keep HUD visible during recording.")
    p_cpl.add_argument("--no-reload", action="store_true", help="Do not reload map before starting run.")
    p_cpl.add_argument("--allow-reteleport", action="store_true", help="Re-teleport bots back onto cart if they slip off.")
    p_cpl.add_argument("--strict-ride", action="store_true", help="Never re-teleport bots (strict riding proof).")
    p_cpl.add_argument("--json", action="store_true", help="Output as JSON.")
    p_cpl.set_defaults(func=cmd_capture_payload_run)

    # `tf2-forge player ...`
    p_plr = subparsers.add_parser("player", help="Live TF2 player movement controller (join, move, walk, test-spawn).")
    plr_sub = p_plr.add_subparsers(dest="player_command", required=True)

    p_pjoin = plr_sub.add_parser("join", help="Join a team (blu, red, spectator) and class.")
    p_pjoin.add_argument("team", choices=("blu", "blue", "red", "spectator", "spec"), help="Target team.")
    p_pjoin.add_argument("--class", dest="player_class", choices=VALID_CLASSES, default="scout", help="TF2 class (default: scout).")
    p_pjoin.add_argument("--json", action="store_true", help="Output as JSON.")
    p_pjoin.set_defaults(func=cmd_player_join)

    p_pmove = plr_sub.add_parser("move", help="Hold a real Source movement input (forward/back/left/right) for N seconds.")
    p_pmove.add_argument("direction", choices=("forward", "back", "left", "right", "stay"), help="Movement direction.")
    p_pmove.add_argument("--duration", type=float, default=1.5, help="Hold duration in seconds (default: 1.5).")
    p_pmove.add_argument("--yaw", type=float, default=None, help="Optional facing yaw in degrees.")
    p_pmove.add_argument("--pitch", type=float, default=None, help="Optional facing pitch in degrees.")
    p_pmove.add_argument("--jump", action="store_true", help="Hold +jump during movement.")
    p_pmove.add_argument("--duck", action="store_true", help="Hold +duck during movement.")
    p_pmove.add_argument("--json", action="store_true", help="Output as JSON.")
    p_pmove.set_defaults(func=cmd_player_move)

    p_pwalk = plr_sub.add_parser("walk", help="Walk the live player through one or more (X Y Z) waypoints using +forward.")
    p_pwalk.add_argument("--to", nargs=3, type=float, action="append", required=True, metavar=("X", "Y", "Z"), help="Waypoint coordinate (repeatable).")
    p_pwalk.add_argument("--step", type=float, default=0.45, help="Control step duration in seconds (default: 0.45).")
    p_pwalk.add_argument("--radius", type=float, default=80.0, help="Waypoint arrival radius in HU (default: 80).")
    p_pwalk.add_argument("--timeout", type=float, default=25.0, help="Total timeout in seconds (default: 25).")
    p_pwalk.add_argument("--no-jump", action="store_true", help="Disable auto-jump on small ledges when stuck.")
    p_pwalk.add_argument("--json", action="store_true", help="Output as JSON.")
    p_pwalk.set_defaults(func=cmd_player_walk)

    p_pspawn = plr_sub.add_parser("test-spawn", help="Join team and walk straight out of spawn to verify player is not stuck.")
    p_pspawn.add_argument("team", choices=("blu", "blue", "red"), help="Team spawn to test.")
    p_pspawn.add_argument("--class", dest="player_class", choices=VALID_CLASSES, default="scout", help="TF2 class (default: scout).")
    p_pspawn.add_argument("--duration", type=float, default=2.0, help="Forward walk duration in seconds (default: 2.0).")
    p_pspawn.add_argument("--min-distance", type=float, default=180.0, help="Minimum horizontal travel in HU to pass (default: 180).")
    p_pspawn.add_argument("--json", action="store_true", help="Output as JSON.")
    p_pspawn.set_defaults(func=cmd_player_test_spawn)

    # `tf2-forge preview [target]`
    p_prev = subparsers.add_parser(
        "preview",
        help="Launch the 2D/3D WebGL Map, Nav-Mesh, Sightline & Asset Previewer (#12).",
    )
    p_prev.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Python map script (.py), .vmf file, .nav file, or installed map name.",
    )
    p_prev.add_argument("--nav", default=None, help="Explicit .nav mesh path (auto-detected from tf/maps/ if omitted).")
    p_prev.add_argument("--export", default=None, help="Export a self-contained offline HTML snapshot instead of starting a server.")
    p_prev.add_argument("--host", default="127.0.0.1", help="Local bind host (default: 127.0.0.1).")
    p_prev.add_argument("--port", type=int, default=8765, help="Local HTTP port (default: 8765; 0 = ephemeral).")
    p_prev.add_argument("--no-open", action="store_true", help="Start server without auto-opening a browser tab.")
    p_prev.add_argument("--no-assets", action="store_true", help="Skip loading the full TF2 VPK asset catalog for faster startup.")
    p_prev.add_argument("--no-meshes", action="store_true", help="Use bounding boxes only without extracting .vvd/.vtx 3D prop meshes.")
    p_prev.add_argument("--sightline-warn", type=float, default=1400.0, help="Sightline warning threshold in HU (default: 1400).")
    p_prev.add_argument("--json", action="store_true", help="Output structured scene/nav/sightline telemetry as JSON.")
    p_prev.set_defaults(func=cmd_preview)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    want_json = bool(getattr(args, "json", False))
    try:
        return args.func(args)
    except Exception as exc:  # pragma: no cover - top-level CLI guard
        if want_json:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": {
                            "code": type(exc).__name__,
                            "message": str(exc),
                        },
                    },
                    indent=2,
                )
            )
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1
