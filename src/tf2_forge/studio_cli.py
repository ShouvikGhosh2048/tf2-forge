"""Agent-facing map iteration commands. Heavy dependencies are loaded only on use."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from .assets import AssetCatalog
from .audit.evidence import resolve_bsp
from .config import find_tf2_install


def brief(data):
    """Keep large JSON reports on disk. Surface examples of different problems first."""
    keys = (
        "ok",
        "map",
        "report",
        "profile",
        "cached_build",
        "cached_check",
        "cached",
        "timings",
        "counts",
        "bsp",
        "bsp_sha256",
        "limitations",
        "files",
        "asset_errors",
        "mode",
        "samples",
        "captures",
        "reset",
        "play",
        "elapsed_seconds",
        "test_map",
        "removed",
        "navigation",
        "spawn_report",
    )
    out = {k: data[k] for k in keys if k in data}
    stages = data.get("stats", {}).get("compiled", {}).get("stages")
    if stages:
        out["stages"] = [
            {
                k: v
                for k, v in stage.items()
                if k
                in (
                    "target_cp",
                    "blu_rooms",
                    "red_rooms",
                    "blu_walk_only_time_s",
                    "red_walk_only_time_s",
                    "blu_stranded_slots",
                    "red_stranded_slots",
                    "softlock_clusters",
                )
            }
            for stage in stages
        ]
    findings = data.get("findings", [])
    unique = {}
    for item in sorted(findings, key=lambda item: {"error": 0, "warning": 1}.get(item["severity"], 2)):
        unique.setdefault((item["severity"], item["code"]), item)
    if findings:
        out["findings"] = list(unique.values())[:16]
        out["additional_findings"] = len(findings) - len(out["findings"])
    return out


def _sheet(args, install, mounts):
    from .studio.files import GameFS
    from .studio.sheets import material_sheet, model_sheet

    catalog = AssetCatalog.from_install(install, **mounts)
    fs = GameFS(catalog)
    if not 1 <= args.limit <= 64:
        raise ValueError("Choose 1 to 64 items per sheet.")
    assets = {}
    for query in args.query:
        hits, _ = catalog.search(query, kind=args.kind, limit=args.limit)
        for asset in hits:
            assets[asset.path] = asset
    paths = list(assets)[: args.limit]
    if not paths:
        raise ValueError("No matching assets.")
    out = args.out.resolve()
    if out.suffix.lower() not in (".jpg", ".jpeg", ".png"):
        raise ValueError("Use --out with a JPG or PNG filename.")
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.kind == "model":
        errors = model_sheet(fs, [(p, args.skin) for p in paths], out, cols=min(5, len(paths)), yaw=args.yaw)
    else:
        errors = material_sheet(fs, paths, out, cols=min(6, len(paths)))
    return {
        "ok": len(errors) < len(paths),
        "files": [str(out)],
        "items": paths,
        "skin": args.skin,
        "asset_errors": errors,
    }


def _run(args):
    full = args.workflow in ("review", "sheet")
    source_only = args.workflow == "check" and args.profile == "source" and args.source.suffix.lower() == ".py"
    modules = [] if source_only or args.workflow == "clean-probe" else ["numpy"]
    if full:
        modules.extend(["moderngl", "PIL"])
    if args.workflow in ("check", "finish") and not source_only:
        modules.append("scipy")
    missing = [mod for mod in modules if importlib.util.find_spec(mod) is None]
    if missing:
        raise RuntimeError(
            f'Missing {", ".join(missing)}. Install the workflow extras with python -m pip install -e ".[studio]"'
        )
    install = find_tf2_install(args.tf2_dir)
    mounts = {"include_hl2": not args.no_hl2, "include_custom": not args.no_custom}
    if args.workflow == "sheet":
        data = _sheet(args, install, mounts)
    elif args.workflow == "clean-probe":
        from .server.smoke import clean_probe

        data = clean_probe(args.report, install)
    elif args.workflow in ("check", "finish"):
        from .audit.check import check

        if args.workflow == "finish" and args.source.suffix.lower() != ".py":
            raise ValueError("finish requires a Python map source")
        data = check(
            args.source,
            install,
            profile=args.profile,
            deep=args.deep,
            fresh=args.fresh,
            timeout=args.timeout,
            **mounts,
        )
    elif args.workflow == "review":
        from .studio.review import render_review

        path = resolve_bsp(args.target, install)
        data = render_review(
            path,
            install,
            pins=args.pins,
            preset=args.preset,
            after=args.after,
            extra=args.view,
            percentages=args.at,
            near=args.near,
            replay=args.replay,
            fresh=args.fresh,
            **mounts,
        )
    elif args.workflow == "smoke":
        from .server.smoke import smoke

        path = resolve_bsp(args.target, install)
        data = smoke(path, install, mode=args.mode, timeout=args.timeout)
    else:
        raise ValueError(args.workflow)
    if args.json:
        if getattr(args, "brief", False):
            data = brief(data)
        print(json.dumps(data, indent=2, allow_nan=False))
    else:
        print("[OK]" if data["ok"] else "[FAIL]", args.workflow, data.get("map", ""))
        for path in data.get("files", []):
            print(path)
        for asset, problem in data.get("asset_errors", [])[:10]:
            print("Asset preview unavailable", asset, problem)
        if data.get("timings"):
            print("Seconds", data["timings"])
        if data.get("counts"):
            print("Findings", data["counts"])
        for d in sorted(data.get("findings", []), key=lambda d: d["severity"])[:12]:
            print(f"  {d['severity']} {d['code']} {d.get('pos', '')} {d['message']}")
        for line in data.get("limitations", []):
            print("  -", line)
        if data.get("report"):
            print("Report", data["report"])
        if data.get("bsp"):
            print("BSP", data["bsp"])
    return 0 if data["ok"] else 1


def register(maps, assets):
    def command(group, name, help_text):
        cmd = group.add_parser(name, help=help_text, description=help_text)
        cmd.set_defaults(func=_run, workflow=name)
        cmd.add_argument("--json", action="store_true")
        if name != "sheet":
            cmd.add_argument(
                "--brief", action="store_true", help="Condense JSON for quick review. Full results stay on disk."
            )
        return cmd

    cmd = command(assets, "sheet", "Render a local material or model contact sheet with asset names.")
    cmd.add_argument("kind", choices=("model", "material"))
    cmd.add_argument("query", nargs="+")
    cmd.add_argument("--out", type=Path, default=Path("build/reviews/assets.jpg"))
    cmd.add_argument("--limit", type=int, default=20)
    cmd.add_argument("--skin", type=int, default=0)
    cmd.add_argument("--yaw", type=float, default=35)
    for name, desc in (
        ("check", "Inspect source or an existing BSP. Default to a draft compile."),
        ("finish", "Create a new full-quality build and run deep offline checks."),
    ):
        cmd = command(maps, name, desc)
        cmd.add_argument("source", type=Path)
        cmd.add_argument("--timeout", type=float, help="Seconds per compiler stage")
        if name == "finish":
            cmd.set_defaults(profile="final", deep=True, fresh=True)
        else:
            cmd.add_argument("--profile", choices=("source", "draft", "fast", "final"), default="draft")
            cmd.add_argument("--fresh", action="store_true", help="Bypass the unchanged build cache.")
            cmd.add_argument("--deep", action="store_true", help="Run additional mesh and navigation checks.")
    cmd = command(maps, "review", "Render repeatable offline player-eye views of a BSP or reference map.")
    cmd.add_argument("target", help="Installed map name, .bsp or check.json")
    cmd.add_argument("--pins", type=Path, help="Viewer .notes.json file with saved cameras")
    cmd.add_argument(
        "--near",
        type=float,
        nargs=3,
        action="append",
        default=[],
        metavar=("X", "Y", "Z"),
        help="Inspect a reported coordinate from nearby open space. Repeat for multiple defects.",
    )
    cmd.add_argument("--replay", type=Path, help="Reuse the cameras in a prior review.json. Overrides --preset.")
    cmd.add_argument(
        "--at",
        type=float,
        nargs="+",
        default=[],
        metavar="PERCENT",
        help="Forward views by distance along the track.",
    )
    cmd.add_argument(
        "--view", type=float, nargs=5, metavar=("X", "Y", "Z", "PITCH", "YAW"), action="append", default=[]
    )
    cmd.add_argument("--preset", choices=("route", "all", "custom"), default="route")
    cmd.add_argument("--after", type=int, default=0, help="Simulate through this checkpoint number.")
    cmd.add_argument("--fresh", action="store_true")
    cmd = command(maps, "clean-probe", "Remove one matching temporary test copy without a NAV after disconnecting.")
    cmd.add_argument("report", type=Path, help="The JSON report written by maps smoke")
    cmd = command(maps, "smoke", "Exercise team spawns on a local TF2 test map. Requires a trusted BSP.")
    cmd.add_argument("target", help="A .bsp or check.json from a local build")
    cmd.add_argument(
        "--mode",
        choices=("spawns", "round", "bots"),
        default="spawns",
        help="Witness natural slots, assist a round, or observe 40 seconds of unassisted bot movement with NAV.",
    )
    cmd.add_argument("--timeout", type=float, default=180)
