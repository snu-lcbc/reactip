#!/usr/bin/env python3
"""Build presentation-quality figures for sampled-search reports."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

_CACHE_ROOT = Path(tempfile.gettempdir()) / "reactip_sampled_presentation_cache"
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT / "xdg"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

try:
    import imageio.v2 as imageio
except Exception:  # pragma: no cover
    imageio = None


RADIUS = {
    "H": 0.31,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "S": 1.05,
    "Cl": 1.02,
    "Br": 1.20,
}

COLORS = {
    "H": "#d8d8d8",
    "C": "#2b2b2b",
    "N": "#2f6fbd",
    "O": "#d63b2e",
    "F": "#2aa85a",
    "S": "#d8a50d",
    "Cl": "#3fa34d",
    "Br": "#8d4a2f",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", required=True, help="Visual-report directory to update.")
    parser.add_argument("--raw-summary-dir", required=True, help="Directory containing compact summary JSON files.")
    parser.add_argument(
        "--top-path-raw",
        default=None,
        help="Optional regenerated top-path raw directory with cand_0001/cand_0011/cand_0022 outputs.",
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def short_case(case: str) -> str:
    case = case.replace("tutorial_demo_", "")
    case = case.replace("_sampled_", " ")
    case = case.replace("__ClGeom-", " ")
    case = case.replace("-opt", "")
    case = case.replace("Cl7138__ClGeom-m7138-i1-c1-opt", "Cl7138 m7138-i1-c1")
    if "Cl7138" in case and "twostep" in case:
        return "Cl7138 two-step"
    if case == "Cl7138__ClGeom-m7138-i1-c1-opt":
        return "Cl7138 three-step"
    if "Cl7138" in case and "step1_retry" in case:
        return "Cl7138 one-step"
    if "Cl7188" in case and "step1_retry" in case:
        return "Cl7188 one-step"
    for key in ["Cl7164", "Cl7166", "Cl7168", "Cl7188"]:
        if key in case:
            return f"{key} one-step"
    return case[:36]


def savefig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_iteration_counts(report_dir: Path, raw_summary_dir: Path) -> Path:
    summary_paths = [path for path in iter_summary_jsons(raw_summary_dir) if "pilot" not in path.name]
    expanded: list[dict[str, Any]] = []
    for path in summary_paths:
        summary = read_json(path)
        case = label_from_summary_name(path)
        iterations = summary.get("iterations") or []
        if len(iterations) <= 1:
            iteration = iterations[0] if iterations else {}
            expanded.append(
                {
                    "label": case,
                    "candidates": int(iteration.get("candidate_count", summary.get("candidate_count", 0))),
                    "ranked": int(iteration.get("ranked_candidate_count", summary.get("ranked_candidate_count", 0))),
                }
            )
        else:
            for iteration in iterations:
                expanded.append(
                    {
                        "label": f"{case} iter {iteration.get('iteration')}",
                        "candidates": int(iteration.get("candidate_count", 0)),
                        "ranked": int(iteration.get("ranked_candidate_count", 0)),
                    }
                )
    labels = [row["label"] for row in expanded]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.8, max(4.2, 0.42 * len(labels))))
    ax.barh(y - 0.16, [row["candidates"] for row in expanded], height=0.30, color="#7f8f5a", label="sampled")
    ax.barh(y + 0.16, [row["ranked"] for row in expanded], height=0.30, color="#2f4f3a", label="ranked")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Candidate count")
    ax.set_title("Candidate yield by case and iteration", pad=12)
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    for i, row in enumerate(expanded):
        ax.text(row["candidates"] + 0.3, i - 0.16, str(row["candidates"]), va="center", fontsize=8)
        ax.text(row["ranked"] + 0.3, i + 0.16, str(row["ranked"]), va="center", fontsize=8)
    ax.set_xlim(0, max(row["candidates"] for row in expanded) + 4)
    path = report_dir / "figures" / "iteration_counts.png"
    savefig(fig, path)
    return path


def iter_summary_jsons(raw_summary_dir: Path) -> list[Path]:
    return sorted(raw_summary_dir.glob("*candidate_search_summary.json"))


def label_from_summary_name(path: Path) -> str:
    name = path.name
    if "threestep" in name:
        return "Cl7138 three-step"
    if "twostep" in name:
        return "Cl7138 two-step"
    for key in ["cl7138", "cl7164", "cl7166", "cl7168", "cl7188"]:
        if key in name:
            return key.replace("cl", "Cl") + " one-step"
    if "pilot" in name:
        return name.replace("_candidate_search_summary.json", "").replace("_", " ")
    return name.replace("_candidate_search_summary.json", "")


def plot_top_candidates(report_dir: Path, raw_summary_dir: Path) -> Path:
    rows: list[dict[str, Any]] = []
    for path in iter_summary_jsons(raw_summary_dir):
        if "pilot" in path.name:
            continue
        label = label_from_summary_name(path)
        summary = read_json(path)
        for top in (summary.get("overall_top_candidates") or [])[:3]:
            rows.append(
                {
                    "label": f"{label} #{top.get('rank')}",
                    "score": float(top.get("ranking_score_delta_e") or 0.0),
                    "population": 100.0 * float(top.get("relative_population") or 0.0),
                    "status": str(top.get("status")),
                    "coords": "; ".join(top.get("driving_coords") or []),
                }
            )
    rows = rows[:18]
    labels = [row["label"] for row in rows]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(9.0, max(5.0, 0.40 * len(rows))))
    ax.barh(y, [row["population"] for row in rows], color="#c9584a", height=0.55)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("Relative population among ranked candidates (%)")
    ax.set_title("Top ranked candidates: Boltzmann population", pad=12)
    ax.grid(axis="x", color="#e6e6e6")
    for i, row in enumerate(rows):
        score = row["score"]
        text_x = 64.0 if row["population"] > 50.0 else 2.0
        ax.text(
            text_x,
            i,
            f"dE={score:.1f}, {row['status']}",
            va="center",
            fontsize=7.5,
            color="#333333",
        )
    path = report_dir / "figures" / "top_candidate_populations.png"
    savefig(fig, path)
    return path


def plot_path_flow(report_dir: Path, raw_summary_dir: Path) -> Path:
    summary = read_json(raw_summary_dir / "tutorial_demo_cl7138_threestep_candidate_search_summary.json")
    top_rows = summary.get("overall_top_candidates") or []
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Cl7138 retained three-step sampled path", fontsize=16, pad=6)
    box_w = 0.27
    box_h = 0.42
    xs = [0.04, 0.365, 0.69]
    for i, top in enumerate(top_rows[:3]):
        x = xs[i]
        y = 0.38
        box = FancyBboxPatch(
            (x, y),
            box_w,
            box_h,
            boxstyle="round,pad=0.025,rounding_size=0.015",
            linewidth=1.4,
            edgecolor="#203020",
            facecolor="#e7f0e2",
        )
        ax.add_patch(box)
        pop = 100.0 * float(top.get("relative_population") or 0.0)
        ax.text(x + 0.015, y + 0.320, f"Step {i + 1}: {top['candidate_id']}", fontsize=12, weight="bold")
        ax.text(x + 0.015, y + 0.245, f"{'; '.join(top.get('driving_coords') or [])}", fontsize=10)
        ax.text(x + 0.015, y + 0.170, f"cumulative dE = {float(top['ranking_score_delta_e']):.1f}", fontsize=10)
        ax.text(x + 0.015, y + 0.100, f"overall pop. = {pop:.2f}%", fontsize=9)
        ax.text(x + 0.015, y + 0.045, str(top["status"]), fontsize=9)
        if i < 2:
            ax.annotate(
                "",
                xy=(xs[i + 1] - 0.025, y + 0.21),
                xytext=(x + box_w + 0.025, y + 0.21),
                arrowprops=dict(arrowstyle="->", lw=1.6, color="#555555"),
            )
    ax.text(
        0.05,
        0.18,
        "Run summary: 30 sampled candidates total; one ranked candidate survived each iteration.\n"
        "The first step dominates the overall Boltzmann ranking because later cumulative dE values are much higher.",
        fontsize=10,
        color="#333333",
    )
    path = report_dir / "figures" / "Cl7138__ClGeom-m7138-i1-c1-opt_path_tree.png"
    savefig(fig, path)
    return path


def read_xyz_frames(path: Path) -> list[tuple[list[str], np.ndarray, str]]:
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    frames: list[tuple[list[str], np.ndarray, str]] = []
    i = 0
    while i < len(lines):
        while i < len(lines) and not lines[i].strip():
            i += 1
        if i >= len(lines):
            break
        try:
            n = int(lines[i])
        except ValueError:
            i += 1
            continue
        if i + n + 1 >= len(lines):
            break
        comment = lines[i + 1]
        symbols: list[str] = []
        coords: list[list[float]] = []
        ok = True
        for line in lines[i + 2 : i + 2 + n]:
            parts = line.split()
            if len(parts) < 4:
                ok = False
                break
            symbols.append(parts[0])
            coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
        if ok:
            frames.append((symbols, np.asarray(coords, dtype=float), comment))
        i += n + 2
    return frames


def infer_bonds(symbols: list[str], coords: np.ndarray, scale: float = 1.25) -> set[tuple[int, int]]:
    bonds: set[tuple[int, int]] = set()
    for i, si in enumerate(symbols):
        for j in range(i + 1, len(symbols)):
            sj = symbols[j]
            cutoff = scale * (RADIUS.get(si, 0.77) + RADIUS.get(sj, 0.77))
            d = float(np.linalg.norm(coords[i] - coords[j]))
            if 0.35 < d <= cutoff:
                bonds.add((i, j))
    return bonds


def stable_projection(frames: list[tuple[list[str], np.ndarray, str]]) -> tuple[np.ndarray, np.ndarray]:
    all_coords = np.vstack([coords for _, coords, _ in frames])
    center = np.mean(all_coords, axis=0)
    centered = all_coords - center
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return center, vt[:2].T


def project(coords: np.ndarray, center: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return (coords - center) @ basis


def projection_limits(
    frames: list[tuple[list[str], np.ndarray, str]],
    center: np.ndarray,
    basis: np.ndarray,
) -> tuple[tuple[float, float], tuple[float, float]]:
    all_xy = np.vstack([project(coords, center, basis) for _, coords, _ in frames])
    xmin, ymin = np.min(all_xy, axis=0)
    xmax, ymax = np.max(all_xy, axis=0)
    span = max(float(xmax - xmin), float(ymax - ymin), 1.0)
    margin = max(0.45, 0.12 * span)
    return (float(xmin - margin), float(xmax + margin)), (float(ymin - margin), float(ymax + margin))


def draw_molecule(
    ax: plt.Axes,
    symbols: list[str],
    coords: np.ndarray,
    center: np.ndarray,
    basis: np.ndarray,
    title: str,
    highlight_add: set[tuple[int, int]] | None = None,
    highlight_break: set[tuple[int, int]] | None = None,
    limits: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> None:
    xy = project(coords, center, basis)
    bonds = infer_bonds(symbols, coords)
    highlight_add = highlight_add or set()
    highlight_break = highlight_break or set()
    for i, j in bonds:
        ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]], color="#8a8a8a", lw=1.5, zorder=1)
    for i, j in highlight_break:
        ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]], color="#c93d32", lw=3.0, zorder=2)
    for i, j in highlight_add:
        ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]], color="#2c9b55", lw=3.0, zorder=2)
    for i, symbol in enumerate(symbols):
        ax.scatter(
            xy[i, 0],
            xy[i, 1],
            s=115 if symbol != "H" else 60,
            c=COLORS.get(symbol, "#777777"),
            edgecolors="#222222",
            linewidths=0.7,
            zorder=3,
        )
        ax.text(xy[i, 0], xy[i, 1] + 0.12, str(i + 1), ha="center", fontsize=8)
    ax.set_title(title, fontsize=11)
    ax.axis("off")
    ax.set_aspect("equal", adjustable="box")
    if limits:
        ax.set_xlim(*limits[0])
        ax.set_ylim(*limits[1])


def kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    aa = a - np.mean(a, axis=0)
    bb = b - np.mean(b, axis=0)
    cov = aa.T @ bb
    v, _, wt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(v @ wt))
    rot = v @ np.diag([1.0, 1.0, d]) @ wt
    aligned = aa @ rot
    diff = aligned - bb
    rmsd = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
    max_disp = float(np.max(np.linalg.norm(diff, axis=1)))
    return rmsd, max_disp


def parse_coord_ops(lines: list[str]) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    adds: set[tuple[int, int]] = set()
    breaks: set[tuple[int, int]] = set()
    for line in lines:
        parts = line.split()
        if len(parts) != 3:
            continue
        pair = tuple(sorted((int(parts[1]) - 1, int(parts[2]) - 1)))
        if parts[0].upper() == "ADD":
            adds.add(pair)
        if parts[0].upper() == "BREAK":
            breaks.add(pair)
    return adds, breaks


def first_frame(path: Path) -> tuple[list[str], np.ndarray, str] | None:
    frames = read_xyz_frames(path)
    return frames[0] if frames else None


def last_frame(path: Path) -> tuple[list[str], np.ndarray, str] | None:
    frames = read_xyz_frames(path)
    return frames[-1] if frames else None


def frame_from_summary(
    top_path_raw: Path,
    cand: str,
    key: str,
    *,
    last: bool = False,
) -> tuple[list[str], np.ndarray, str] | None:
    summary_path = top_path_raw / cand / "summary.json"
    if not summary_path.exists():
        return None
    value = read_json(summary_path).get(key)
    if not value:
        return None
    path = Path(value)
    if not path.exists():
        return None
    return last_frame(path) if last else first_frame(path)


def first_existing_frame(paths: list[Path]) -> tuple[list[str], np.ndarray, str] | None:
    for path in paths:
        if not path.exists():
            continue
        frame = first_frame(path)
        if frame is not None:
            return frame
    return None


def make_structure_panel(report_dir: Path, top_path_raw: Path) -> Path | None:
    initial = first_existing_frame([top_path_raw / "cand_0001" / "reactant.xyz"])
    if initial is None:
        initial = frame_from_summary(top_path_raw, "cand_0001", "xyz_file")
    if initial is None:
        initial = frame_from_summary(top_path_raw, "cand_0001", "trajectory_source")

    step1_ts = first_existing_frame([top_path_raw / "cand_0001" / "TSnode_0.xyz"])
    step1_product = first_existing_frame([top_path_raw / "cand_0001" / "product.xyz"])
    step2_product = first_existing_frame([top_path_raw / "cand_0011" / "product.xyz"])
    step3_product = first_existing_frame([top_path_raw / "cand_0022" / "product.xyz"])
    step3_title = "Step 3 product"
    if step3_product is None:
        step3_product = frame_from_summary(top_path_raw, "cand_0022", "trajectory_source", last=True)
        step3_title = "Step 3 partial endpoint\nforce guard stopped run"

    frames: list[tuple[str, tuple[list[str], np.ndarray, str], list[str]]] = []
    for title, frame, ops in [
        ("Initial reactant", initial, []),
        ("Step 1 TS", step1_ts, ["BREAK 4 5", "ADD 5 7"]),
        ("Step 1 product", step1_product, ["BREAK 4 5", "ADD 5 7"]),
        ("Step 2 product", step2_product, ["BREAK 2 6"]),
        (step3_title, step3_product, ["BREAK 3 4", "ADD 2 4"]),
    ]:
        if frame is not None:
            frames.append((title, frame, ops))
    if len(frames) < 3:
        return None

    center, basis = stable_projection([frame for _, frame, _ in frames])
    limits = projection_limits([frame for _, frame, _ in frames], center, basis)
    fig, axes = plt.subplots(1, len(frames), figsize=(3.9 * len(frames), 4.5))
    if len(frames) == 1:
        axes = [axes]
    initial_symbols, initial_coords, _ = frames[0][1]
    for ax, (title, frame, ops) in zip(axes, frames):
        symbols, coords, _ = frame
        adds, breaks = parse_coord_ops(ops)
        subtitle = title
        if title != "Initial reactant":
            rmsd, max_disp = kabsch_rmsd(initial_coords, coords)
            subtitle = f"{title}\nRMSD={rmsd:.2f} A, max={max_disp:.2f} A"
        draw_molecule(
            ax,
            symbols,
            coords,
            center,
            basis,
            subtitle,
            highlight_add=adds,
            highlight_break=breaks,
            limits=limits,
        )
    fig.suptitle("Cl7138 retained sampled path: fixed projection, shared scale, requested bond changes", fontsize=14)
    path = report_dir / "figures" / "presentation_top_path_structures.png"
    savefig(fig, path)
    # Replace the most complained-about old panels with a real regenerated top-path panel.
    copy_targets = [
        report_dir / "figures" / "Cl7138__ClGeom-m7138-i1-c1-opt_rank01_cand_0001_panel.png",
        report_dir
        / "figures"
        / "tutorial_demo_Cl7138__ClGeom-m7138-i1-c1-opt_sampled_step1_retry_a5000_rank01_cand_0001_panel.png",
    ]
    for target in copy_targets:
        target.write_bytes(path.read_bytes())
    return path


def render_frame_png(
    frame: tuple[list[str], np.ndarray, str],
    center: np.ndarray,
    basis: np.ndarray,
    path: Path,
    title: str,
    limits: tuple[tuple[float, float], tuple[float, float]],
) -> None:
    symbols, coords, _ = frame
    fig, ax = plt.subplots(figsize=(7.0, 5.2))
    draw_molecule(ax, symbols, coords, center, basis, title, limits=limits)
    savefig(fig, path)


def make_top_path_gif(report_dir: Path, top_path_raw: Path) -> Path | None:
    if imageio is None:
        return None
    trajectory_paths = []
    for cand in ["cand_0001", "cand_0011", "cand_0022"]:
        summary_path = top_path_raw / cand / "summary.json"
        if not summary_path.exists():
            continue
        summary = read_json(summary_path)
        trajectory = summary.get("trajectory_source")
        if trajectory and Path(trajectory).exists():
            trajectory_paths.append((cand, Path(trajectory)))
        elif (top_path_raw / cand / "product.xyz").exists():
            trajectory_paths.append((cand, top_path_raw / cand / "product.xyz"))
    frames: list[tuple[str, tuple[list[str], np.ndarray, str]]] = []
    for cand, path in trajectory_paths:
        cand_frames = read_xyz_frames(path)
        if not cand_frames:
            continue
        indexes = np.linspace(0, len(cand_frames) - 1, min(16, len(cand_frames)), dtype=int)
        for i, index in enumerate(indexes, start=1):
            frames.append((f"{cand} frame {i}/{len(indexes)}", cand_frames[int(index)]))
    if not frames:
        return None
    center, basis = stable_projection([frame for _, frame in frames])
    limits = projection_limits([frame for _, frame in frames], center, basis)
    gif_path = report_dir / "figures" / "top_path_trajectory.gif"
    old_frame_dir = report_dir / "figures" / "_presentation_gif_frames"
    if old_frame_dir.exists():
        shutil.rmtree(old_frame_dir)
    with tempfile.TemporaryDirectory(prefix="reactip_top_path_gif_") as tmp:
        frame_dir = Path(tmp)
        pngs: list[Path] = []
        for i, (title, frame) in enumerate(frames, start=1):
            png = frame_dir / f"frame_{i:03d}.png"
            render_frame_png(frame, center, basis, png, title, limits)
            pngs.append(png)
        images = [imageio.imread(png) for png in pngs]
    imageio.mimsave(gif_path, images, duration=0.35)
    return gif_path


def main() -> None:
    args = parse_args()
    report_dir = Path(args.report_dir).resolve()
    raw_summary_dir = Path(args.raw_summary_dir).resolve()
    outputs = [
        plot_iteration_counts(report_dir, raw_summary_dir),
        plot_top_candidates(report_dir, raw_summary_dir),
        plot_path_flow(report_dir, raw_summary_dir),
    ]
    if args.top_path_raw:
        top_path_raw = Path(args.top_path_raw).resolve()
        panel = make_structure_panel(report_dir, top_path_raw)
        if panel:
            outputs.append(panel)
        gif = make_top_path_gif(report_dir, top_path_raw)
        if gif:
            outputs.append(gif)
    print("Wrote presentation figures:")
    for path in outputs:
        print(f" - {path}")


if __name__ == "__main__":
    main()
