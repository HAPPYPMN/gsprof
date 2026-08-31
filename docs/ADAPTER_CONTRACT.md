# Capture adapter contract

A backend adapter runs inside the backend's native environment and emits a
directory containing:

```text
run-id/
├── manifest.json
└── profile_records.csv
```

Use `gsprof.adapter.write_profile_bundle` after measurements have completed.
The writer adds a schema version, hashes the CSV, records the row count, and
rejects invalid records.

## Required manifest content

The helper permits arbitrary fields, but a publishable adapter should record:

- repository URL and commit;
- extension/submodule commit where applicable;
- device name, GPU UUID, driver, CUDA, PyTorch, and Python versions;
- dataset/model/camera hashes;
- exact command, warm-up count, repeat count, and timing boundary;
- native definitions for every workload counter;
- unavailable counters and the reason they are unavailable.

## Measurement rules

1. Exclude model and image I/O from a forward timing unless the experiment is
   explicitly end-to-end and the same boundary is used for the baseline.
2. Synchronize CUDA events before reading elapsed time.
3. Keep NCU replay records separate from unprofiled latency records.
4. Do not store `0` for unavailable work, traffic, timing, memory, or quality.
5. Preserve failures and corrected attempts under different run identifiers.
6. Pair baseline and optimized records only after input, quality, device, and
   timing-boundary checks pass.

See `examples/adapter_template.py` for a minimal writer. The template does not
perform CUDA measurement because that logic must remain in the backend's own
environment and source tree.

