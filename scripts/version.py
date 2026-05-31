#!/usr/bin/env python3
"""Compute the semantic version: <major>.<minor>.<build>.

The full `x.y.z` baseline lives in version.json (e.g. "0.1.0"). `major` and
`minor` are taken from it; the last component (the build number) bumps on every
build and is supplied by the environment:

  - CI: GitHub Actions passes --build ${{ github.run_number }} (monotonic per
    repo), so every build bumps z automatically.
  - Local: pass --build N, or set UNIVOICES_BUILD, else the z from version.json
    is used (a "dev" build).

Usage:
  python scripts/version.py                 # 0.1.0  (z from version.json/env)
  python scripts/version.py --build 42      # 0.1.42
  UNIVOICES_BUILD=42 python scripts/version.py
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

VERSION_FILE = Path(__file__).resolve().parent.parent / "version.json"


def _parse_baseline() -> tuple[int, int, int]:
    raw = str(json.loads(VERSION_FILE.read_text(encoding="utf-8"))["version"])
    parts = (raw.split(".") + ["0", "0", "0"])[:3]
    return int(parts[0]), int(parts[1]), int(parts[2])


def compute_version(build: int | None = None) -> str:
    major, minor, baseline_build = _parse_baseline()
    if build is None:
        env = os.environ.get("UNIVOICES_BUILD")
        build = int(env) if env not in (None, "") else baseline_build
    return f"{major}.{minor}.{int(build)}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Print the computed semantic version.")
    parser.add_argument("--build", type=int, default=None, help="build number (the z in x.y.z)")
    args = parser.parse_args()
    print(compute_version(args.build))


if __name__ == "__main__":
    main()
