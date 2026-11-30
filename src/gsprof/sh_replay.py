"""Attribute Nsight Systems kernels by CPU launch and NVTX range."""

from __future__ import annotations

import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from statistics import median

from .schema import read_csv
from .trajectory import grid, number

MODES = ("packed", "materialized", "indexed")
GROUPS = ("gather", "view", "sh_eval", "projection", "sort_tiles", "raster", "other")
CORE = ("projection", "sort_tiles", "raster")


def export_events(database):
    """Read a single-process, cudaProfilerApi-bounded capture from collect/trace.py."""
    uri = database.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        ranges = defaultdict(list)
        for start, end, tid, text in db.execute(
            "SELECT start, end, globalTid, text FROM NVTX_EVENTS WHERE text IS NOT NULL AND end IS NOT NULL"
        ):
            ranges[tid].append((start, end, text))
        kernels = db.execute(
            """
            SELECT k.rowid, k.start, k.end, k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ,
                   s.value, r.start, r.globalTid FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON s.id=k.shortName
            LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON k.correlationId=r.correlationId ORDER BY k.rowid
        """
        )
        result = []
        seen = set()
        for ident, start, end, gx, gy, gz, bx, by, bz, name, launch, tid in kernels:
            if ident in seen or launch is None:
                raise ValueError("ambiguous or missing CPU launch correlation")
            seen.add(ident)
            tags = [tag for lo, hi, tag in ranges[tid] if lo <= launch < hi]
            parent = [tag for tag in tags if tag.startswith("mode/")]
            stages = [tag.split("/")[1] for tag in tags if tag.startswith("stage/")]
            if len(parent) != 1 or len(stages) > 1:
                raise ValueError(f"unexpected NVTX nesting for {name}: {tags}")
            _, mode, rep = parent[0].split("/")
            phase = stages[0] if stages else "other"
            group = "gather" if name == "index_elementwise_kernel" else phase
            result.append(
                dict(
                    mode=mode,
                    rep=int(rep),
                    phase=phase,
                    group=group,
                    kernel=name,
                    ms=(end - start) * 1e-6,
                    launch_grid=f"{gx}/{gy}/{gz}:{bx}/{by}/{bz}",
                )
            )
        if (
            not result
            or len(result)
            != db.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[
                0
            ]
        ):
            raise ValueError("incomplete kernel export")
    return result


def summarize_trace(path):
    times = grid(path / "anchor_e2e.csv", ("mode", "rep"), (MODES, range(30)))
    parity = grid(path / "anchor_parity.csv", ("mode",), (MODES,))
    if (
        max(number(r, "rgb_max") for r in parity.values()) > 1e-4
        or len({(r["projected"], r["pairs"]) for r in parity.values()}) != 1
    ):
        raise ValueError(f"{path}: anchor outputs do not match")
    events = defaultdict(list)
    for row in read_csv(path / "kernels.csv")[1]:
        if row["group"] not in GROUPS or number(row, "ms") < 0:
            raise ValueError(f"{path}: invalid kernel measurement")
        events[row["mode"], int(row["rep"])].append(row)
    if set(events) != {(m, n) for m in MODES for n in range(5)}:
        raise ValueError(f"{path}: expected five replays per variant")
    calls, signatures = [], []
    for (mode, rep), batch in sorted(events.items()):
        record = dict(mode=mode, rep=rep)
        for group in GROUPS:
            members = [r for r in batch if r["group"] == group]
            record[group + "_count"] = len(members)
            record[group + "_ms"] = sum(float(r["ms"]) for r in members)
        record["sh_gather_ms"] = sum(
            float(r["ms"])
            for r in batch
            if r["group"] == "gather" and r["phase"] == "sh_gather"
        )
        record["total_kernel_ms"] = sum(float(r["ms"]) for r in batch)
        calls.append(record)
        signatures.append(
            Counter(
                (r["group"], r["kernel"], r["launch_grid"])
                for r in batch
                if r["group"] in CORE
            )
        )
    if not signatures[0] or any(s != signatures[0] for s in signatures):
        raise ValueError(f"{path}: core kernel launch shapes differ")
    forward = {
        m: median(number(times[m, str(i)], "gpu_ms") for i in range(30)) for m in MODES
    }
    saved = forward["packed"] - forward["indexed"]
    share = (
        100 * (forward["materialized"] - forward["indexed"]) / saved if saved else None
    )
    summary = []
    for mode in MODES:
        subset = [r for r in calls if r["mode"] == mode]
        medians = {
            k: median(r[k] for r in subset)
            for k in subset[0]
            if k not in ("mode", "rep")
        }
        summary.append(
            dict(
                mode=mode, forward_ms=forward[mode], **medians, sh_array_share_pct=share
            )
        )
    return summary, calls
