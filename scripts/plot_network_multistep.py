#!/usr/bin/env python3
"""Multi-step reaction pathway tree: the root reactant on the left, expanding
left-to-right through successive reaction steps to the products reached after
2-3 steps. Each node is a 2D molecular structure (formed bonds highlighted);
each edge is one elementary step, labeled with its reaction and barrier. Nodes
are colored by their *cumulative* ΔE relative to the root reactant.

Only physically meaningful (``ranking_included``) candidates are shown, and at
most ``--top`` children per parent, so deep pathways stay legible. The figure
logic lives in ``reactip.reaction_network.build_multistep_network`` so the
default reporting pipeline and this CLI share one implementation.

Usage:
    python scripts/plot_network_multistep.py RUN_DIR [--top N] [--output PNG]

    RUN_DIR   a sampled-search run dir (holds candidate_search_summary.json),
              e.g. runs/accident_allfirst_20260612/fluoroethylene_carbonate
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reactip.reaction_network import build_multistep_network, load_search  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="sampled-search run dir or candidate_search_summary.json")
    ap.add_argument("--top", type=int, default=6, help="max children shown per parent (default 6)")
    ap.add_argument("--output", default=None, help="output PNG (default <run>/figures/network_multistep.png)")
    args = ap.parse_args()

    summary, case_dir = load_search(args.run_dir)
    out = args.output or (case_dir / "figures" / "network_multistep.png")
    written = build_multistep_network(summary, case_dir, out, top=args.top)
    if not written:
        sys.exit("no multi-step pathways with ranking_included candidates to plot")
    print("wrote:", ", ".join(str(p) for p in written))


if __name__ == "__main__":
    main()
