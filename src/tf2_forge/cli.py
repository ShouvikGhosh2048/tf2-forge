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
from tf2_forge.config import TF2Install, find_tf2_install
from tf2_forge.maps.builder import load_map_script
from tf2_forge.maps.compiler import CompileProfile, compile_map
from tf2_forge.maps.validate import (
    Diagnostic,
    validate_vmf_assets,
    validate_vmf_structure,
)
from tf2_forge.server.launcher import BOT_DIFFICULTY_VALUE, launch_or_reload_map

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

    payload = {
        "ok": True,
        "tf2_root": str(install.root),
        "tf_dir": str(install.tf_dir),
        "bin_dir": str(install.bin_dir),
        "vpk_archives": [
            {"mount": mount, "path": str(path), "size_bytes": path.stat().st_size}
            for mount, path in vpks
        ],
        "tools": tools,
    }

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print(f"TF2 Root : {install.root}")
    print(f"Bin Dir  : {install.bin_dir}")
    print(f"\nVPK Archives ({len(vpks)}):")
    for mount, path in vpks:
        print(f"  - {mount:<34} {format_bytes(path.stat().st_size):>10}")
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
    _, catalog, elapsed = _load_catalog(args)
    limit = None if args.limit == 0 else args.limit
    results, total = catalog.search(
        args.query,
        kind=args.kind,
        ext=args.ext,
        prefix=args.prefix,
        source=args.source,
        use_regex=args.regex,
        limit=limit,
    )

    if args.json:
        payload = {
            "total": total,
            "shown": len(results),
            "load_seconds": round(elapsed, 3),
            "results": [
                {
                    "path": r.path,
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
        print(f"{item.kind:<10} {format_bytes(item.size):>10}  {item.path}")

    shown = len(results)
    if total > shown:
        print(f"\nShowing {shown:,} of {total:,} matches (use --limit 0 for all). [{elapsed:.2f}s]")
    else:
        print(f"\n{total:,} match(es). [{elapsed:.2f}s]")
    return 0


def cmd_assets_tree(args: argparse.Namespace) -> int:
    _, catalog, elapsed = _load_catalog(args)
    nodes = catalog.tree(args.prefix, kind=args.kind, ext=args.ext)
    total = len(nodes)
    shown_nodes = nodes if args.limit == 0 else nodes[: args.limit]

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
    _, catalog, _ = _load_catalog(args)
    out_dir = Path(args.output)

    exact = catalog.get(args.target)
    if exact is not None and not any(ch in args.target for ch in "*?["):
        targets = [exact]
        total = 1
    else:
        limit = None if args.limit == 0 else args.limit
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
    if res.bsp_path:
        print(f"  bsp        : {res.bsp_path} ({format_bytes(res.bsp_path.stat().st_size)})")
    if res.installed_bsp_path:
        print(f"  installed  : {res.installed_bsp_path}")
    if res.diagnostics:
        print("Diagnostics:")
        _print_diagnostics(res.diagnostics)

    return 0 if res.ok else 1


def cmd_play(args: argparse.Namespace) -> int:
    install = find_tf2_install(args.tf2_dir)
    target = args.target
    target_path = Path(target)
    is_source_file = target_path.suffix.lower() in {".py", ".vmf"} or target_path.is_file()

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

    launch_res = launch_or_reload_map(
        install,
        map_name,
        compiled_bsp=compiled_bsp,
        bots=args.bots,
        difficulty=args.difficulty,
        cheats=args.cheats,
        windowed=not args.fullscreen,
        insecure=args.insecure,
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
    p_search.add_argument("--kind", choices=VALID_KINDS, help="Filter by asset kind.")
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

    # `tf2-forge maps ...`
    p_maps = subparsers.add_parser("maps", help="Validate and compile programmatic TF2 maps.")
    maps_sub = p_maps.add_subparsers(dest="maps_command", required=True)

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
    p_play.add_argument("--fullscreen", action="store_true", help="Launch fullscreen instead of borderless window.")
    p_play.add_argument("--insecure", action="store_true", help="Pass -insecure (disables VAC for local dev).")
    p_play.add_argument("--json", action="store_true", help="Output as JSON.")
    p_play.set_defaults(func=cmd_play)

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
