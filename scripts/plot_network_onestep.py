#!/usr/bin/env python3
"""One-step reaction network (radial): the root reactant in the center, its
one-step products (iteration_01 candidates) arranged around it, each drawn as a
2D molecular structure with the formed bonds highlighted. Edges are labeled with
the reaction (driving coordinates) and the barrier; nodes are colored by the
product's ΔE relative to the reactant.

The figure logic lives in ``reactip.reaction_network.build_onestep_network`` so
the default reporting pipeline and this CLI share one implementation.

Usage:
    python scripts/plot_network_onestep.py RUN_DIR [--top N] [--all] [--output PNG]

    RUN_DIR   a sampled-search run dir (holds candidate_search_summary.json),
              e.g. runs/accident_allfirst_20260612/fluoroethylene_carbonate
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reactip.reaction_network import build_onestep_network, load_search  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="sampled-search run dir or candidate_search_summary.json")
    ap.add_argument("--top", type=int, default=12, help="show the N most favorable products (default 12)")
    ap.add_argument("--all", action="store_true", help="show every converged one-step product (sane ΔE)")
    ap.add_argument("--cap", type=float, default=1000.0, help="drop products with |ΔE| above this (garbage guard)")
    ap.add_argument("--output", default=None, help="output PNG (default <run>/figures/network_onestep.png)")
    args = ap.parse_args()

    summary, case_dir = load_search(args.run_dir)
    out = args.output or (case_dir / "figures" / "network_onestep.png")
    written = build_onestep_network(
        summary, case_dir, out, top=args.top, show_all=args.all, cap=args.cap,
    )
    if not written:
        sys.exit("no valid one-step products to plot (try --all)")
    print("wrote:", ", ".join(str(p) for p in written))


if __name__ == "__main__":
    main()
