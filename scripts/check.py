#!/usr/bin/env python3
"""Verification matrix for the 17-crate `thaum` ecosystem.

Checks:
  0. Workspace-scoped `cargo fmt --check` (never touches sibling path deps).
  1. `thaum-core` and `thaum` feature powerset (`no_std`, `alloc`, `std`, individual
     companion features, and `--all-features`).
  2. Unit, integration, example, and doc tests across all `thaum*` crates.
  3. `cargo clippy --all-targets -- -D warnings` across all `thaum*` crates.
  4. `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps` across all `thaum*` crates.
  5. Facade-only check confirming every example in `examples/*.rs` imports
     through the `thaum` umbrella crate rather than internal companion crate names.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "Cargo.toml"

ALL_THAUM_CRATES = [
    "thaum-core",
    "thaum-model",
    "thaum-macros",
    "thaum-arrays",
    "thaum-autodiff",
    "thaum-expr",
    "thaum-geometry",
    "thaum-interval",
    "thaum-linalg",
    "thaum-materials",
    "thaum-mesh",
    "thaum-tables",
    "thaum-series",
    "thaum-signals",
    "thaum-simd",
    "thaum-uncertainty",
    "thaum",
]

NO_STD_CHECKS = [
    ("thaum-core", ["--no-default-features"]),
    ("thaum-core", ["--no-default-features", "--features", "alloc"]),
    ("thaum-core", ["--no-default-features", "--features", "alloc,serde"]),
    ("thaum-core", ["--no-default-features", "--features", "d-si"]),
    ("thaum-core", ["--no-default-features", "--features", "exact"]),
    ("thaum-core", ["--no-default-features", "--features", "views"]),
    ("thaum-core", ["--no-default-features", "--features", "num-traits"]),
    ("thaum-core", ["--no-default-features", "--features", "linear"]),
    ("thaum-core", ["--no-default-features", "--features", "model"]),
    ("thaum-core", ["--no-default-features", "--features", "autodiff"]),
    ("thaum-model", ["--no-default-features"]),
    ("thaum-signals", ["--no-default-features"]),
    ("thaum-signals", ["--no-default-features", "--features", "alloc"]),
    ("thaum-signals", ["--no-default-features", "--features", "alloc,serde"]),
    ("thaum-simd", ["--no-default-features"]),
    ("thaum-simd", ["--no-default-features", "--features", "alloc,dot,views"]),
    ("thaum-arrays", ["--no-default-features", "--features", "alloc"]),
    ("thaum-autodiff", ["--no-default-features", "--features", "alloc"]),
    ("thaum-expr", ["--no-default-features"]),
    ("thaum-expr", ["--no-default-features", "--features", "alloc,serde"]),
    ("thaum-geometry", ["--no-default-features"]),
    ("thaum-geometry", ["--no-default-features", "--features", "alloc,autodiff,serde"]),
    ("thaum-materials", ["--no-default-features"]),
    ("thaum-materials", ["--no-default-features", "--features", "alloc,serde"]),
    ("thaum-mesh", ["--no-default-features", "--features", "alloc"]),
    ("thaum-mesh", ["--no-default-features", "--features", "alloc,serde"]),
    ("thaum-series", ["--no-default-features", "--features", "alloc"]),
    ("thaum-tables", ["--no-default-features", "--features", "alloc"]),
    ("thaum-interval", ["--no-default-features", "--features", "alloc"]),
    ("thaum", ["--no-default-features"]),
    ("thaum", ["--no-default-features", "--features", "alloc"]),
    ("thaum", ["--no-default-features", "--features", "signals,simd,geometry,materials"]),
    (
        "thaum",
        [
            "--no-default-features",
            "--features",
            "alloc,d-si,exact,signals,simd,geometry,materials,mesh,expr,arrays,tables,series,autodiff,interval",
        ],
    ),
    ("thaum", ["--no-default-features", "--features", "std"]),
]

UMBRELLA_FEATURES = [
    "linear",
    "model",
    "serde",
    "d-si",
    "exact",
    "num-traits",
    "arrays",
    "autodiff",
    "expr",
    "geometry",
    "euclid",
    "nalgebra",
    "interval",
    "linalg-dense",
    "linalg-sparse",
    "linalg",
    "materials",
    "mesh",
    "tables",
    "series",
    "arrow",
    "parquet",
    "signals",
    "simd",
    "spectral",
    "uncertainty",
    "full",
]

INTERNAL_CRATE_RE = re.compile(
    r"\b(?:use|extern\s+crate)\s+thaum_(?:core|model|macros|arrays|autodiff|expr|"
    r"geometry|interval|linalg|materials|mesh|tables|series|signals|simd|uncertainty)\b"
)


def run(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    merged = os.environ.copy()
    if env:
        merged.update(env)
    subprocess.run(cmd, check=True, env=merged)


def check_facade_examples() -> None:
    examples_dir = ROOT / "examples"
    offenders: list[str] = []
    for rs in sorted(examples_dir.glob("*.rs")):
        text = rs.read_text(encoding="utf-8")
        if INTERNAL_CRATE_RE.search(text):
            offenders.append(str(rs.relative_to(ROOT)))
    if offenders:
        raise SystemExit(
            "Facade-only check failed: examples should import through `thaum::*`, "
            f"not companion crates directly: {', '.join(offenders)}"
        )
    print(f"OK: verified facade-only imports across {len(list(examples_dir.glob('*.rs')))} examples")


def pkg_flags(crates: list[str]) -> list[str]:
    out: list[str] = []
    for c in crates:
        out.extend(["-p", c])
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Skip full umbrella feature-by-feature sweep and rustdoc checks",
    )
    parser.add_argument(
        "--skip-docs",
        action="store_true",
        help="Skip RUSTDOCFLAGS=-D warnings cargo doc check",
    )
    parser.add_argument(
        "--skip-fmt",
        action="store_true",
        help="Skip cargo fmt --check",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Exclude specific crate(s) (repeatable)",
    )
    args = parser.parse_args()

    excluded = set(args.exclude)
    crates = [c for c in ALL_THAUM_CRATES if c not in excluded]
    base = ["--manifest-path", str(MANIFEST)]

    check_facade_examples()

    # 0. Workspace-scoped rustfmt check
    if not args.skip_fmt:
        fmt_pkgs = [*crates, "thaum-renamed-dependency-tests"]
        run(["cargo", "fmt", *base, "--check", *pkg_flags(fmt_pkgs)])

    # 1. Core no_std & alloc feature matrix
    for pkg, feat_args in NO_STD_CHECKS:
        if pkg in excluded:
            continue
        run(["cargo", "check", *base, "-p", pkg, *feat_args])

    # 2. Individual umbrella companion features
    if not args.quick and "thaum" not in excluded:
        for feat in UMBRELLA_FEATURES:
            if f"thaum-{feat}" in excluded:
                continue
            if feat == "full" and excluded:
                continue
            run(["cargo", "check", *base, "-p", "thaum", "--features", feat])

    # 3. Tests (default + all-features)
    run(["cargo", "test", *base, *pkg_flags(crates)])
    run(["cargo", "test", *base, *pkg_flags(crates), "--all-features"])

    # 4. Clippy with -D warnings
    run(
        [
            "cargo",
            "clippy",
            *base,
            *pkg_flags(crates),
            "--all-features",
            "--all-targets",
            "--no-deps",
            "--",
            "-D",
            "warnings",
        ]
    )

    # 5. Rustdoc with -D warnings
    if not args.quick and not args.skip_docs:
        run(
            ["cargo", "doc", *base, *pkg_flags(crates), "--all-features", "--no-deps"],
            env={"RUSTDOCFLAGS": "-D warnings"},
        )

    print("ALL THAUM CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
