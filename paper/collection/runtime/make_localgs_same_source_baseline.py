#!/usr/bin/env python3
"""Switch exactly two Local-GS call sites to the same-source baseline kernels."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


REPLACEMENTS = (
    (
        b"renderCUDA_LOCAl_GS<NUM_CHANNELS> << <grid, block>> > (",
        b"renderCUDA<NUM_CHANNELS> << <grid, block>> > (",
    ),
    (
        b"preprocessCUDA_Optimized<NUM_CHANNELS> << <(P + 255) / 256, 256 >> > (",
        b"preprocessCUDA<NUM_CHANNELS> << <(P + 255) / 256, 256 >> > (",
    ),
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    args = parser.parse_args()

    before = args.source.read_bytes()
    after = before
    for old, new in REPLACEMENTS:
        count = after.count(old)
        if count != 1:
            raise RuntimeError(f"Expected one occurrence of {old!r}, found {count}")
        after = after.replace(old, new, 1)
    if before == after:
        raise RuntimeError("Transformation did not change the source")
    args.source.write_bytes(after)
    print(f"before_sha256={sha256(before)}")
    print(f"after_sha256={sha256(after)}")
    for old, new in REPLACEMENTS:
        print(f"replaced={old.decode()} -> {new.decode()}")


if __name__ == "__main__":
    main()

