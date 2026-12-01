"""Command-line interface for GSProf."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from . import __version__
from .extended import analyze
from .sh_replay import export_events
from .aggregate import aggregate_file
from .catalog import inspect_catalog, write_catalog_report
from .normalize import NORMALIZERS, normalize_file
from .schema import MATCHED_FIELDS, PROFILE_FIELDS, validate_file, write_csv


PACKAGE_ROOT = Path(__file__).resolve().parent
DEFAULT_CATALOG = PACKAGE_ROOT / "data" / "profiling_catalog.csv"


def _report_validation(path: Path, schema: str) -> int:
    report = validate_file(path, schema)
    print(json.dumps({
        "path": str(path), "schema": report.schema, "rows": report.rows,
        "ok": report.ok, "errors": list(report.errors), "warnings": list(report.warnings),
    }, indent=2, ensure_ascii=False))
    return 0 if report.ok else 2


def command_demo(args: argparse.Namespace) -> int:
    repo = args.repo_root.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    profile_rows = []
    for kind, relative in (
        ("workload-3090", "experiments/3dgs_workload_validation/results/pilot_e0_20260805/analysis/VIEW_LEVEL_COMBINED.csv"),
        ("same-input-backends", "experiments/fig8_same_input_backends/derived/unified_per_view.csv"),
    ):
        _, function = NORMALIZERS[kind]
        profile_rows.extend(function(repo / relative))
    profiles_path = output / "profiles.csv"
    write_csv(profiles_path, PROFILE_FIELDS, profile_rows)

    _, matched_function = NORMALIZERS["runtime-synthesis"]
    matched_rows = matched_function(repo / "experiments/gpu_runtime_profiling/runtime_synthesis/data/runtime_synthesis_condition_level.csv")
    matched_path = output / "matched_conditions.csv"
    write_csv(matched_path, MATCHED_FIELDS, matched_rows)
    aggregate_path = output / "matched_aggregate.csv"
    aggregate_file(matched_path, aggregate_path)
    catalog = args.catalog if args.catalog else DEFAULT_CATALOG
    catalog_report = inspect_catalog(catalog.resolve(), repo)
    write_catalog_report(catalog_report, output / "catalog_report.json")
    profile_report = validate_file(profiles_path, "profile")
    matched_report = validate_file(matched_path, "matched")
    result = {
        "profiles": profile_report.rows,
        "matched_conditions": matched_report.rows,
        "matched_aggregates": sum(1 for _ in aggregate_path.open("r", encoding="utf-8")) - 1,
        "profile_valid": profile_report.ok,
        "matched_valid": matched_report.ok,
        "catalog_paths_exist": catalog_report["all_paths_exist"],
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if profile_report.ok and matched_report.ok and catalog_report["all_paths_exist"] else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gsprof", description="3DGS workload profiling interchange and matched-runtime analysis")
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
    sub = parser.add_subparsers(dest="command", required=True)

    paper = sub.add_parser("paper", help="rebuild the current manuscript tables on a CPU")
    paper.add_argument("--input", type=Path, default=Path("paper"), help="paper bundle root")
    paper.add_argument("--output", type=Path, default=Path("build/matched"), help="results directory")

    report = sub.add_parser("analyze", help="recompute trajectory budgets, SH3 replays and CompGS lifecycle tables")
    report.add_argument("--input", type=Path, default=Path("paper/extended/records"), help="measurement bundle root")
    report.add_argument("--output", type=Path, default=Path("build/extended"), help="output CSV directory")
    report.add_argument("--backends", type=Path, help="optional matched six-backend per-view CSV (S3)")
    report.add_argument("--hz", type=float, default=120, help="frame budget in Hz (paper: 120)")

    nsys = sub.add_parser("nsys-events", help="export tagged SH3 kernels from one Nsight Systems SQLite capture")
    nsys.add_argument("--input", type=Path, required=True)
    nsys.add_argument("--output", type=Path, required=True)

    validate = sub.add_parser("validate", help="validate a canonical GSProf CSV")
    validate.add_argument("input", type=Path)
    validate.add_argument("--schema", choices=("auto", "profile", "matched"), default="auto")

    normalize = sub.add_parser("normalize", help="normalize a frozen native artifact")
    normalize.add_argument("--kind", choices=tuple(NORMALIZERS), required=True)
    normalize.add_argument("--input", type=Path, required=True)
    normalize.add_argument("--output", type=Path, required=True)
    normalize.add_argument("--timings-root", type=Path, help="reference profiles root containing RUN_ID/timing_raw.csv")
    normalize.add_argument("--kernels", type=Path, help="normalized per-launch NCU CSV")

    aggregate = sub.add_parser("aggregate", help="aggregate canonical matched-condition records")
    aggregate.add_argument("--input", type=Path, required=True)
    aggregate.add_argument("--output", type=Path, required=True)

    catalog = sub.add_parser("catalog", help="check the profiling pipeline inventory")
    catalog.add_argument("--repo-root", type=Path, default=Path.cwd())
    catalog.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    catalog.add_argument("--output", type=Path)

    demo = sub.add_parser("demo", help="normalize and synthesize this survey's frozen artifacts")
    demo.add_argument("--repo-root", type=Path, default=Path.cwd())
    demo.add_argument("--output-dir", type=Path, required=True)
    demo.add_argument("--catalog", type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "paper":
            from .paper import rebuild
            counts = rebuild(args.input, args.output)
            print(json.dumps({"output": str(args.output), "rows": counts}, indent=2))
            code = 0
        elif args.command == "analyze":
            counts = analyze(args.input, args.output, args.hz, args.backends)
            print(json.dumps({"output":str(args.output), "rows":counts}, indent=2))
            code = 0
        elif args.command == "nsys-events":
            kernels = export_events(args.input)
            write_csv(args.output, list(kernels[0]), kernels)
            print(f"{len(kernels)} launches -> {args.output}")
            code = 0
        elif args.command == "validate":
            code = _report_validation(args.input, args.schema)
        elif args.command == "normalize":
            schema, rows = normalize_file(args.kind, args.input, args.output, args.timings_root, args.kernels)
            print(json.dumps({"schema": schema, "rows": rows, "output": str(args.output)}, indent=2))
            code = _report_validation(args.output, schema)
        elif args.command == "aggregate":
            report = validate_file(args.input, "matched")
            if not report.ok:
                print("input validation failed: " + "; ".join(report.errors), file=sys.stderr)
                code = 2
            else:
                rows = aggregate_file(args.input, args.output)
                print(json.dumps({"rows": rows, "output": str(args.output)}, indent=2))
                code = 0
        elif args.command == "catalog":
            report = inspect_catalog(args.catalog.resolve(), args.repo_root.resolve())
            if args.output:
                write_catalog_report(report, args.output)
            print(json.dumps(report, indent=2, ensure_ascii=False))
            code = 0 if report["all_paths_exist"] else 2
        else:
            code = command_demo(args)
    except (OSError, KeyError, ValueError, RuntimeError, sqlite3.Error) as exc:
        print(f"gsprof: {exc}", file=sys.stderr)
        code = 2
    raise SystemExit(code)
