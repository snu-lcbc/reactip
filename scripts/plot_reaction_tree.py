#!/usr/bin/env python3
"""Plot a full reaction tree from a sampled-search candidate_search_summary.json.

Unlike the compact ``make_path_tree`` figure in ``analyze_sampled_search.py``
(which only shows ranked candidates), this figure shows the complete sampled
search: the root reactant and every candidate as one node per SE-GSM run,
colored by status, with the overall top-1 multi-step path highlighted and the
molecular structures drawn along that path.

Usage::

    python scripts/plot_reaction_tree.py \
        --summary runs/<search>/candidate_search_summary.json \
        --output runs/<search>/reaction_tree.png
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from analyze_sampled_search import (  # noqa: E402
    draw_molecule,
    first_frame,
    infer_bonds,
    short_case_label,
)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

STATUS_COLORS = {
    "converged_ts": "#1b7837",
    "converged_no_ts": "#7fbf7b",
    "completed_with_ts_candidate": "#b8d8b0",
    "completed_no_ts": "#b8d8b0",
    "ran_out_with_ts_candidate": "#bdbdbd",
    "ran_out_no_ts": "#bdbdbd",
    "ended_early_with_ts_candidate": "#d9d9d9",
    "ended_early_no_ts": "#d9d9d9",
}
ERROR_COLOR = "#d6604d"
ROOT_COLOR = "#2166ac"
TOP_PATH_COLOR = "#e08214"


def status_color(candidate: dict) -> str:
    if candidate.get("runtime_error"):
        return ERROR_COLOR
    return STATUS_COLORS.get(str(candidate.get("status")), "#d9d9d9")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True, help="candidate_search_summary.json path")
    parser.add_argument("--output", required=True, help="Output PNG path")
    parser.add_argument(
        "--max-structures",
        type=int,
        default=5,
        help="Maximum molecule insets along the top path (root included).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = json.loads(Path(args.summary).read_text())
    candidates = summary.get("candidates", [])
    if not candidates:
        raise SystemExit("Summary contains no candidates.")

    # Highlight the deepest top-1 chain the search actually followed; fall back
    # to the overall top candidate when nothing deeper was ranked.
    ranked = [
        c
        for c in candidates
        if c.get("ranking_included") and isinstance(c.get("ranking_score_delta_e"), (int, float))
    ]
    if ranked:
        deepest = max(
            ranked,
            key=lambda c: (
                int(c.get("path_depth") or 0),
                -float(c.get("ranking_score_delta_e")),
            ),
        )
        top_path = list(deepest.get("path_candidate_ids") or [])
    else:
        top = (summary.get("overall_top_candidates") or [None])[0] or {}
        top_path = list(top.get("path_candidate_ids") or [])
    top_set = set(top_path)

    by_iter: dict[int, list[dict]] = defaultdict(list)
    for candidate in candidates:
        by_iter[int(candidate.get("iteration") or 0)].append(candidate)
    iterations = sorted(by_iter)

    # Node layout: x = iteration (root at 0); top-path nodes pinned to y = 0.
    positions: dict[str, tuple[float, float]] = {"root": (0.0, 0.0)}
    max_rows = 1
    for iteration in iterations:
        rows = sorted(
            by_iter[iteration],
            key=lambda c: (
                str(c.get("candidate_id")) not in top_set,
                str(c.get("candidate_id")),
            ),
        )
        max_rows = max(max_rows, len(rows))
        offset = 1
        for candidate in rows:
            cid = str(candidate.get("candidate_id"))
            if cid in top_set:
                positions[cid] = (float(iteration), 0.0)
            else:
                # Alternate above/below the top-path axis.
                sign = 1 if offset % 2 else -1
                positions[cid] = (float(iteration), sign * ((offset + 1) // 2) * 1.0)
                offset += 1

    n_iter = max(iterations)
    fig_height = max(6.0, 0.62 * max_rows + 3.4)
    fig, (ax, ax_mol) = plt.subplots(
        2,
        1,
        figsize=(max(9.0, 3.4 * n_iter + 3.0), fig_height),
        height_ratios=(2.1, 1.0),
    )

    # Edges.
    for candidate in candidates:
        cid = str(candidate.get("candidate_id"))
        parent = str(candidate.get("parent_id"))
        if cid not in positions or parent not in positions:
            continue
        x0, y0 = positions[parent]
        x1, y1 = positions[cid]
        on_top = cid in top_set and (parent == "root" or parent in top_set)
        ax.plot(
            [x0, x1],
            [y0, y1],
            color=TOP_PATH_COLOR if on_top else "#c8c8c8",
            lw=2.6 if on_top else 0.9,
            zorder=2 if on_top else 1,
            alpha=1.0 if on_top else 0.9,
        )

    # Root node.
    ax.scatter([0.0], [0.0], s=240, color=ROOT_COLOR, edgecolors="#10243d", zorder=3)
    ax.annotate(
        f"root\n{summary.get('formula') or ''}",
        (0.0, 0.0),
        textcoords="offset points",
        xytext=(0, 14),
        ha="center",
        fontsize=8,
        fontweight="bold",
    )

    # Candidate nodes.
    for candidate in candidates:
        cid = str(candidate.get("candidate_id"))
        x, y = positions[cid]
        on_top = cid in top_set
        ax.scatter(
            [x],
            [y],
            s=170 if on_top else 90,
            color=status_color(candidate),
            edgecolors="#222222",
            linewidths=1.4 if on_top else 0.6,
            zorder=4,
        )
        score = candidate.get("ranking_score_delta_e")
        label = cid.replace("cand_", "c")
        if isinstance(score, (int, float)):
            label += f"\n{score:.1f}"
        ax.annotate(
            label,
            (x, y),
            textcoords="offset points",
            xytext=(0, 9 if on_top else 6),
            ha="center",
            fontsize=7.5 if on_top else 6,
            fontweight="bold" if on_top else "normal",
        )
        if on_top:
            coords = "; ".join(candidate.get("driving_coords") or [])
            ax.annotate(
                coords,
                (x, y),
                textcoords="offset points",
                xytext=(0, -16),
                ha="center",
                fontsize=7,
                color=TOP_PATH_COLOR,
                fontweight="bold",
            )

    ax.set_xticks([0] + iterations)
    ax.set_xticklabels(["reactant"] + [f"step {i}" for i in iterations])
    ax.set_yticks([])
    ax.set_xlim(-0.45, n_iter + 0.45)
    score_mode = (summary.get("search_parameters") or {}).get("sample_score_mode")
    ax.set_title(
        f"Sampled reaction tree: {short_case_label(str(summary.get('case') or ''), 60)}\n"
        f"node label = cumulative dE (kcal/mol, {score_mode}); top-1 path highlighted",
        fontsize=11,
    )
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    legend_items = [
        Line2D([], [], marker="o", ls="", color=ROOT_COLOR, label="root reactant"),
        Line2D([], [], marker="o", ls="", color=STATUS_COLORS["converged_ts"], label="converged + TS"),
        Line2D([], [], marker="o", ls="", color=STATUS_COLORS["converged_no_ts"], label="converged, no TS"),
        Line2D([], [], marker="o", ls="", color="#bdbdbd", label="not converged"),
        Line2D([], [], marker="o", ls="", color=ERROR_COLOR, label="runtime error"),
        Line2D([], [], color=TOP_PATH_COLOR, lw=2.6, label="top-1 path"),
    ]
    ax.legend(handles=legend_items, loc="upper left", fontsize=7, frameon=False, ncols=2)

    # Molecule insets along the top path.
    by_id = {str(c.get("candidate_id")): c for c in candidates}
    chain: list[tuple[str, str | None]] = [("reactant", summary.get("initial_xyz_file"))]
    for cid in top_path:
        candidate = by_id.get(cid)
        if candidate:
            chain.append((cid, candidate.get("product_xyz")))
    chain = chain[: args.max_structures]

    ax_mol.axis("off")
    n_struct = len(chain)
    inset_w = 1.0 / max(n_struct, 1)
    prev_bonds = None
    for index, (label, xyz_path) in enumerate(chain):
        sub = ax_mol.inset_axes((index * inset_w, 0.0, inset_w * 0.96, 1.0))
        frame = first_frame(xyz_path)
        added: set[tuple[int, int]] = set()
        removed: set[tuple[int, int]] = set()
        if frame is not None and prev_bonds is not None:
            bonds = infer_bonds(frame)
            added = bonds - prev_bonds
        if frame is not None:
            prev_bonds = infer_bonds(frame)
        candidate = by_id.get(label)
        if candidate is not None:
            score = candidate.get("ranking_score_delta_e")
            score_text = f"  dE={score:.1f}" if isinstance(score, (int, float)) else ""
            title = f"after {label}{score_text}"
        else:
            title = "root reactant"
        draw_molecule(sub, frame, title, added=added, removed=removed)
        if index:
            ax_mol.annotate(
                "",
                xy=(index * inset_w + 0.004, 0.5),
                xytext=(index * inset_w - 0.004, 0.5),
                xycoords="axes fraction",
                arrowprops={"arrowstyle": "-|>", "color": TOP_PATH_COLOR, "lw": 2.0},
            )

    fig.tight_layout()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=190)
    plt.close(fig)
    print(f"Wrote reaction tree: {output_path}")


if __name__ == "__main__":
    main()
