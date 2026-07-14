#!/usr/bin/env python3
"""Stitch a sequential multi-step reaction pathway across one or more searches.

Each sampled search relabels its input as ``root``; when the top product of one
search is fed back as the reactant of the next, the recursive linkage is split
across several ``candidate_search_summary.json`` files. This tool stitches an
explicit chain of (summary, candidate_id) steps into a single linear pathway
figure: reactant -> product_1 -> product_2 -> ... with the driving coordinates,
SE-GSM status, TS barrier and reaction energy annotated on each arrow, and the
molecular structures (with formed/broken bonds highlighted) drawn underneath.

Steps are given as ``summary.json:candidate_id`` (use ``:top`` to auto-pick the
deepest/overall top-1 candidate of that summary).

Example::

    python scripts/plot_stitched_pathway.py \
        --title "Cl7138 two-step pathway (top-1 carried forward)" \
        --output runs/.../stitched_pathway.png \
        --step runs/.../heavy_only/<case>/candidate_search_summary.json:cand_0009 \
        --step runs/.../continue_from_c0009/candidate_search_summary.json:cand_0004
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from analyze_sampled_search import draw_molecule, first_frame, infer_bonds  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ARROW_COLOR = "#e08214"


def pick_candidate(summary: dict, candidate_id: str) -> dict | None:
    by_id = {str(c.get("candidate_id")): c for c in summary.get("candidates", [])}
    if candidate_id != "top":
        return by_id.get(candidate_id)
    ranked = [
        c
        for c in summary.get("candidates", [])
        if c.get("ranking_included") and isinstance(c.get("ranking_score_delta_e"), (int, float))
    ]
    if ranked:
        return max(
            ranked,
            key=lambda c: (int(c.get("path_depth") or 0), -float(c.get("ranking_score_delta_e"))),
        )
    top = (summary.get("overall_top_candidates") or [None])[0]
    return by_id.get(str(top.get("candidate_id"))) if top else None


def fmt(value, suffix="") -> str:
    return f"{value:.2f}{suffix}" if isinstance(value, (int, float)) else "n/a"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", action="append", required=True, help="summary.json:candidate_id (or :top)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--title", default="Multi-step reaction pathway (top-1 carried forward)")
    args = parser.parse_args()

    # Resolve the chain.
    nodes: list[dict] = []  # each: {label, xyz, dE_cum, step_meta}
    cumulative_de = 0.0
    first_summary = json.loads(Path(args.step[0].rsplit(":", 1)[0]).read_text())
    nodes.append(
        {
            "label": "reactant",
            "xyz": first_summary.get("initial_xyz_file"),
            "de_cum": 0.0,
            "edge": None,
        }
    )
    for raw in args.step:
        summary_path, candidate_id = raw.rsplit(":", 1)
        summary = json.loads(Path(summary_path).read_text())
        candidate = pick_candidate(summary, candidate_id)
        if candidate is None:
            raise SystemExit(f"Candidate {candidate_id!r} not found in {summary_path}")
        local_de = candidate.get("product_delta_e")
        if isinstance(local_de, (int, float)):
            cumulative_de += float(local_de)
        nodes.append(
            {
                "label": candidate.get("candidate_id"),
                "xyz": candidate.get("product_xyz"),
                "de_cum": cumulative_de if isinstance(local_de, (int, float)) else None,
                "edge": {
                    "coords": "; ".join(candidate.get("driving_coords") or []),
                    "status": candidate.get("status"),
                    "ts": candidate.get("ts_energy"),
                    "local_de": local_de,
                },
            }
        )

    n = len(nodes)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 4.2))
    if n == 1:
        axes = [axes]

    prev_bonds = None
    for index, node in enumerate(nodes):
        ax = axes[index]
        frame = first_frame(node["xyz"])
        added: set[tuple[int, int]] = set()
        if frame is not None:
            bonds = infer_bonds(frame)
            if prev_bonds is not None:
                added = bonds - prev_bonds
            prev_bonds = bonds
        if index == 0:
            title = "reactant"
        else:
            de = node["de_cum"]
            title = f"product after\n{node['label']}\n(cum. dE={fmt(de)} kcal/mol)"
        draw_molecule(ax, frame, title, added=added)

    # Arrows + edge labels between molecule panels.
    for index in range(1, n):
        edge = nodes[index]["edge"]
        x_mid = (index - 0.5) / n
        fig.text(x_mid, 0.52, "→", ha="center", va="center", fontsize=26, color=ARROW_COLOR, fontweight="bold")
        ts = edge.get("ts")
        barrier = f"  TS‡={fmt(ts)}" if isinstance(ts, (int, float)) else "  (no TS)"
        fig.text(
            x_mid,
            0.69,
            f"step {index}\n{edge['coords']}",
            ha="center",
            va="center",
            fontsize=8.5,
            color=ARROW_COLOR,
            fontweight="bold",
        )
        fig.text(
            x_mid,
            0.32,
            f"{edge['status']}\nΔE={fmt(edge['local_de'])}{barrier}",
            ha="center",
            va="center",
            fontsize=7.5,
            color="#444444",
        )

    fig.suptitle(args.title, fontsize=12, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=190)
    plt.close(fig)
    print(f"Wrote stitched pathway: {output_path}")


if __name__ == "__main__":
    main()
