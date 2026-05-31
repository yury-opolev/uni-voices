#!/usr/bin/env python3
"""Compute the semantic version: <major>.<minor>.<build>.

`major` and `minor` are pinned in version.json. The build number is monotonic
and supplied by the environment so every build bumps it automatically:

  - CI: GitHub Actions sets UNIVOICES_BUILD to github.run_number.
  - Local: pass --build N, or it defaults to 0 (a "dev" build).

Usage:
  python scripts/version.py                 # 0.1.0  (or env UNIVOICES_BUILD)
  python scripts/version.py --build 42      # 0.1.42
  UNIVOICES_BUILD=42 python scripts/version.py
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

VERSION_FILE = Path(__file__).resolve().parent.parent / "version.json"


def compute_version(build: int | None = None) -> str:
    data = json.loads(VERSION_FILE.read_text(encoding="utf-8"))
    if build is None:
        build = int(os.environ.get("UNIVOICES_BUILD", "0"))
    return f"{int(data['major'])}.{int(data['minor'])}.{int(build)}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Print the computed semantic version.")
    parser.add_argument("--build", type=int, default=None, help="build number")
    args = parser.parse_args()
    print(compute_version(args.build))


if __name__ == "__main__":
    main()
