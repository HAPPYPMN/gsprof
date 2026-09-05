# Capture adapter contract

A backend adapter runs inside its native environment and emits:

```text
run-id/
├── manifest.json
└── profile_records.csv
```

Use `gsprof.adapter.write_profile_bundle` after measurement. The writer adds the
schema version, hashes the CSV, records the row count, and validates every row.

## Manifest fields

A complete manifest records:

- repository URL and commit;
- extension or submodule commit where applicable;
- device name, GPU UUID, driver, CUDA, PyTorch, and Python versions;
- dataset, model, and camera hashes;
- exact command, warm-up count, repeat count, and timing scope;
- native definitions for workload counters;
- unavailable counters and their availability reason.

## Measurement conventions

1. Set `timing_scope` to the measured boundary, such as a complete Forward pass
   or end-to-end application request.
2. Synchronize CUDA events before reading elapsed time.
3. Store NCU replay records separately from normal-run latency records.
4. Represent unavailable work, traffic, timing, memory, or quality as empty.
5. Assign a distinct run identifier to each attempt.
6. Pair baseline and optimized records after matching input, quality, device,
   and timing scope.
7. Map native timers to Projection, Sorting, Blending, and Backward in
   `stage_timing_scope`.
8. Assign visibility, projection, attributes and footprints to Projection;
   association prefix scan, records/keys, sorting and tile ranges to Sorting;
   candidate traversal, response/alpha, contribution checks, color accumulation
   and early termination to Blending. Gradient computation/reduction are
   Backward; optimizer, densification and pruning are Update.
9. Time Forward independently around the complete rendering call. For stage
   statistics, sum disjoint native operations within each repetition first,
   then compute the median/p95. Do not sum component medians into a stage median.
10. A sorting-kernel measurement excludes the other Sorting operations. Preserve
    it as `sort_kernel_ms` (or `ncu_sort_kernel_ms` for replay).
11. Keep fused operations in a documented joint measurement scope. Never divide
    their time by estimates or duplicate it across stages. Keep unresolved
    helpers explicit and verify conservation across disjoint buckets.

See `examples/adapter_template.py` for a minimal writer. CUDA measurement stays
inside the backend repository and environment.
