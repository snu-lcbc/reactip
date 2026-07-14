#!/usr/bin/env python3
"""Extract a product XYZ endpoint from a run_se_gsm.py summary.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True, help="Path to summary.json")
    parser.add_argument("--output", required=True, help="Product XYZ path to write")
    parser.add_argument("--comment", default="Extracted product endpoint")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root))
    from run_se_gsm import _write_product_xyz_from_summary

    summary_path = Path(args.summary).resolve()
    output_path = Path(args.output).resolve()
    summary = json.loads(summary_path.read_text())
    product_path, warning = _write_product_xyz_from_summary(
        summary,
        output_path,
        comment=args.comment,
    )
    if warning:
        raise SystemExit(warning)
    print(product_path)


if __name__ == "__main__":
    main()
