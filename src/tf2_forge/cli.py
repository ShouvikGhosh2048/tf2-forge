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

VALID_KINDS = tuple(sorted(set(ASSET_KIND_BY_EXT.values()) | {"other"}))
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


def cmd_env(args: argparse.Namespace) -> int:
    install = find_tf2_install(args.tf2_dir)
    vpks = install.discover_vpk_archives(
        include_hl2=not args.no_hl2,
        include_custom=not args.no_custom,
    )
    tools = {name: str(p) if (p := install.tool_path(name)) else None for name in KNOWN_TOOLS}

    payload = {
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
        print(f"No matching assets to extract for: {args.target}", file=sys.stderr)
        return 1

    if total > len(targets):
        print(
            f"Matched {total:,} assets, exceeding --limit {len(targets)}. "
            "Narrow your pattern or pass --limit 0 to extract all.",
            file=sys.stderr,
        )
        return 1

    written = catalog.extract(targets, out_dir)
    if args.json:
        print(json.dumps({"extracted": [str(p) for p in written]}, indent=2))
        return 0

    print(f"Extracted {len(written)} file(s) to {out_dir.resolve()}:")
    for p in written[:20]:
        print(f"  {p}")
    if len(written) > 20:
        print(f"  ... and {len(written) - 20} more")
    return 0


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

    # `assets stats`
    p_stats = assets_sub.add_parser("stats", help="Show asset counts by kind, source, and ext.")
    p_stats.add_argument("--json", action="store_true", help="Output as JSON.")
    p_stats.set_defaults(func=cmd_assets_stats)

    # `assets search`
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

    # `assets tree`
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

    # `assets info`
    p_info = assets_sub.add_parser(
        "info",
        help="Inspect asset metadata (.mdl dimensions, .vtf resolution, .vmt shader/params).",
    )
    p_info.add_argument("path", help="Virtual path (or Hammer material name like concrete/concretewall011d).")
    p_info.add_argument("--json", action="store_true", help="Output as JSON.")
    p_info.set_defaults(func=cmd_assets_info)

    # `assets check`
    p_check = assets_sub.add_parser("check", help="Verify whether one or more asset paths exist.")
    p_check.add_argument("paths", nargs="+", help="Virtual asset paths to verify.")
    p_check.add_argument("--json", action="store_true", help="Output as JSON.")
    p_check.set_defaults(func=cmd_assets_check)

    # `assets extract`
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

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # pragma: no cover - top-level CLI guard
        print(f"Error: {exc}", file=sys.stderr)
        return 1
