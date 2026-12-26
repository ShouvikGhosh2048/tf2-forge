"""One command for source preflight, fast builds and reproducible final inspection."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from tf2_forge.assets import AssetCatalog
from tf2_forge.config import TF2Install
from tf2_forge.maps.builder import load_map_script
from tf2_forge.maps.compiler import compile_map
from tf2_forge.maps.validate import validate_vmf_assets, validate_vmf_structure

from .evidence import audit_fingerprint, digest, fingerprint, save_json
from .production import production


def _cached(index: Path, key: str) -> dict | None:
    if not index.is_file():
        return None
    try:
        record = json.loads(index.read_text(encoding="utf-8"))
        if record["input"] != key or not record["ok"] or not Path(record["report"]).is_file():
            return None
        if record.get("bsp"):
            if digest(Path(record["bsp"])) != record["bsp_sha256"]:
                return None
            if [digest(Path(p)) for p in record["logs"]] != record["log_sha256"]:
                return None
            return record
        if record["profile"] == "source":
            return record
    except (KeyError, OSError, ValueError, TypeError):
        pass
    return None


def check(
    source: Path,
    install: TF2Install,
    *,
    profile="draft",
    deep=False,
    root=Path("build/checks"),
    fresh=False,
    timeout=None,
    include_hl2=True,
    include_custom=True,
) -> dict:
    """Roll isolated runs forward by validated VMF content, never by map name alone."""
    started = perf_counter()
    source = Path(source).resolve()
    if not source.is_file() or source.suffix.lower() not in {".py", ".bsp"}:
        raise ValueError("Expected a map script or an existing BSP file")
    external = source.suffix.lower() == ".bsp"
    if external:
        profile = "existing"
    base = root.resolve() / source.stem / profile
    index = base / "latest.json"
    run = base / uuid4().hex[:12]
    try:
        return _inspect(
            source,
            install,
            profile,
            deep,
            fresh,
            timeout,
            include_hl2,
            include_custom,
            started,
            external,
            index,
            run,
        )
    except Exception as exc:
        # A broken Python edit must not leave "latest" pointing at yesterday's passing build.
        error = {"ok": False, "source": str(source), "profile": profile, "bsp": None, "error": str(exc)}
        save_json(index, error)
        raise


def _inspect(
    source, install, profile, deep, fresh, timeout, include_hl2, include_custom, started, external, index, run
):
    vmf = None if external else load_map_script(source)
    generated = vmf.to_vmf_text().encode() if vmf else None
    has_custom = bool(vmf and vmf.custom_assets)
    tools_fp = ("vbsp", "vvis", "vrad", "vtex", "studiomdl", "bspzip") if has_custom else ("vbsp", "vvis", "vrad")
    recipe = fingerprint(install, tools=tools_fp)
    content = digest(source) if external else hashlib.sha256(generated).hexdigest()
    if has_custom:
        from tf2_forge.maps.content import fingerprint_custom_assets

        custom_fp = fingerprint_custom_assets(vmf.custom_assets)
    else:
        custom_fp = "none"
    key = hashlib.sha256(
        f"{source}|{profile}|{include_custom}|{include_hl2}|{content}|{custom_fp}|{recipe}".encode()
    ).hexdigest()
    prior = None if fresh or profile == "final" else _cached(index, key)
    # Brush labels inform findings but do not appear in VMF bytes.
    labels = ([b.label for b in vmf.world_brushes] + [b.label for e in vmf.entities for b in e.brushes]) if vmf else []
    audit_key = hashlib.sha256(
        json.dumps([key, deep, labels, digest(source), audit_fingerprint()]).encode()
    ).hexdigest()
    if prior and prior.get("audit_input") == audit_key:
        return dict(
            prior,
            cached_build=bool(prior.get("bsp")) and not external,
            cached_check=True,
            timings={"total": round(perf_counter() - started, 3)},
        )
    report = {
        "map": source.stem,
        "profile": profile,
        "deep": deep,
        "input": key,
        "audit_input": audit_key,
        "cached_check": False,
        "source": str(source),
        "source_sha256": digest(source),
        "cached_build": False,
        "report": str(run / "check.json"),
        "bsp": None,
        "stats": {},
        "findings": [],
        "limitations": ["Offline only. No live TF2 playtest."],
        "timings": {},
    }

    def elapsed(begin):
        return round(perf_counter() - begin, 3)

    def append(name, data, begin):
        report["stats"][name] = data["stats"]
        report["findings"].extend(data["findings"])
        report["limitations"].extend(data.get("limitations", []))
        report["timings"][name] = elapsed(begin)

    def failed():
        return any(d["severity"] == "error" for d in report["findings"])

    catalog = AssetCatalog.from_install(install, include_hl2=include_hl2, include_custom=include_custom)
    path = source if external else None
    logs = []
    staged_game_dir: Path | None = None
    if vmf:
        from .geometry import audit_geometry

        report["vmf_sha256"] = content
        if vmf.custom_assets:
            from tf2_forge.maps.content import build_custom_content

            c_begin = perf_counter()
            cres = build_custom_content(vmf.custom_assets, run / "content", install, timeout=timeout or 120.0)
            report["findings"].extend(d.to_dict() for d in cres.diagnostics)
            report["timings"]["content"] = elapsed(c_begin)
            if cres.ok:
                staged_game_dir = cres.game_dir
                catalog = catalog.overlay_directory(staged_game_dir)
        if not failed():
            diags = validate_vmf_structure(vmf) + validate_vmf_assets(vmf, catalog)
            report["findings"].extend(x.to_dict() for x in diags)
        report["timings"]["source"] = elapsed(started)
        if not failed():
            begin = perf_counter()
            append("geometry", audit_geometry(vmf, catalog, deep=deep), begin)
        if not failed() and profile != "source":
            if prior:
                report["cached_build"] = True
                path = Path(prior["bsp"])
                logs = [Path(p) for p in prior["logs"]]
                report["compile"] = prior["compile"]
            else:
                vmf_path = run / "input" / source.with_suffix(".vmf").name
                vmf_path.parent.mkdir(parents=True)
                vmf_path.write_bytes(generated)
                result = compile_map(
                    vmf_path,
                    install,
                    build_root=run / "compiled",
                    profile=profile,
                    timeout_seconds=timeout or (1800 if profile == "final" else None),
                    custom_assets=vmf.custom_assets or None,
                    staged_game_dir=staged_game_dir,
                )
                report["compile"] = result.to_dict()
                report["findings"].extend(d.to_dict() for d in result.diagnostics)
                report["timings"]["build"] = round(result.elapsed_seconds, 3)
                if result.ok:
                    path = result.bsp_path
                    logs = [s.log_path for s in result.stages]
    else:
        report["limitations"].append("Existing BSP only. Source geometry and compiler log checks skipped.")
    if path:
        from .compiled import audit_compiled

        report.update(
            bsp=str(path),
            bsp_sha256=digest(path),
            logs=[str(p) for p in logs],
            log_sha256=[digest(p) for p in logs],
        )
        begin = perf_counter()
        append("production", production(path, vmf, logs), begin)
        begin = perf_counter()
        append("compiled", audit_compiled(path, catalog, deep=deep), begin)
    else:
        report["limitations"].append("Compiled checks did not run.")
    report["ok"] = not failed() and (profile == "source" or path is not None)
    report["counts"] = dict(Counter(i["code"] for i in report["findings"]))
    report["timings"]["total"] = elapsed(started)
    save_json(run / "check.json", report)
    save_json(index, report)
    return report
