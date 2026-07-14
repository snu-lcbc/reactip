#!/usr/bin/env python3
"""Standalone reporting CLI for a ReactIP sampled-product search.

This is the *plotting* half of the pipeline, fully decoupled from the SE-GSM
*computation*. It consumes only raw outputs already written to disk
(``candidate_search_summary.json`` plus each candidate's trajectory files) and
regenerates every figure, so it can be re-run any number of times without
recomputing SE-GSM. The same logic is invoked automatically by
``run_se_gsm.py --sample-products`` unless ``--no-report`` is passed.

Usage::

    python scripts/report_sampled_search.py --run-dir runs/<case>
    python scripts/report_sampled_search.py --summary runs/<case>/candidate_search_summary.json
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "reactip_mpl"))

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from reactip.reporting import generate_sampled_search_report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-dir", help="Run directory containing candidate_search_summary.json")
    group.add_argument("--summary", help="Path to candidate_search_summary.json")
    parser.add_argument("--no-gif", action="store_true", help="Skip GIF rendering (faster).")
    parser.add_argument("--no-candidate-figures", action="store_true",
                        help="Only render search-level figures, not per-candidate ones.")
    parser.add_argument("--gif-duration", type=float, default=1.0,
                        help="Seconds per trajectory-GIF frame (larger = slower animation).")
    args = parser.parse_args()

    summary_path = Path(args.summary) if args.summary else Path(args.run_dir) / "candidate_search_summary.json"
    result = generate_sampled_search_report(
        summary_path,
        make_gif=not args.no_gif,
        candidate_figures=not args.no_candidate_figures,
        gif_seconds=args.gif_duration,
        progress=True,
    )
    print(f"Report written: {result['report']}")
    print(f"Search figures: {result['figures_dir']}")
    for note in result["pathway_notes"]:
        print(f"  {note}")


if __name__ == "__main__":
    main()
