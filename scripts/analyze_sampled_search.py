#!/usr/bin/env python3
"""Analyze sampled-product SE-GSM search summaries.

The script reads one or more ``candidate_search_summary.json`` files and writes
CSV tables, plots, top-candidate structure panels, a top-path GIF, and a compact
Markdown report.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

_CACHE_ROOT = Path(tempfile.gettempdir()) / "reactip_sampled_search_cache"
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT / "xdg"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import imageio.v2 as imageio
except Exception:  # pragma: no cover - optional runtime dependency
    imageio = None


RADIUS = {
    "H": 0.31,
    "B": 0.85,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "P": 1.07,
    "S": 1.05,
    "Cl": 1.02,
    "Br": 1.20,
    "I": 1.39,
}

COLORS = {
    "H": "#d9d9d9",
    "C": "#303030",
    "N": "#2f6fbd",
    "O": "#d63b2e",
    "F": "#2aa85a",
    "S": "#d2a51d",
    "Cl": "#43a047",
    "Br": "#8d4a2f",
    "I": "#7b4aa8",
}


@dataclass(frozen=True)
class XYZFrame:
    symbols: list[str]
    coords: np.ndarray
    comment: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze ReactIP sampled-product candidate_search_summary.json files."
    )
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        help=(
            "candidate_search_summary.json file or directory to search recursively. "
            "May be repeated."
        ),
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for CSV tables, plots, visual panels, GIF, and report.",
    )
    parser.add_argument(
        "--title",
        default="Sampled Product Search Analysis",
        help="Report title.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=5,
        help="Number of top candidates shown in tables and visual panels per summary.",
    )
    parser.add_argument(
        "--max-gif-frames",
        type=int,
        default=72,
        help="Maximum frames in the top-path trajectory GIF.",
    )
    return parser.parse_args()


def slugify(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return value.strip("_") or "sampled_search"


def discover_summaries(inputs: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    seen: set[Path] = set()
    for raw in inputs:
        path = Path(raw).expanduser()
        if path.is_file():
            candidates = [path]
        elif path.is_dir():
            candidates = sorted(path.rglob("candidate_search_summary.json"))
        else:
            raise FileNotFoundError(f"Input does not exist: {path}")
        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved not in seen:
                paths.append(resolved)
                seen.add(resolved)
    return paths


def load_json(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    json_path = Path(path)
    if not json_path.exists():
        return {}
    try:
        return json.loads(json_path.read_text())
    except Exception:
        return {}


def read_xyz_frames(path: str | Path | None) -> list[XYZFrame]:
    if not path:
        return []
    xyz_path = Path(path)
    if not xyz_path.exists():
        return []
    lines = xyz_path.read_text().splitlines()
    frames: list[XYZFrame] = []
    index = 0
    while index < len(lines):
        while index < len(lines) and not lines[index].strip():
            index += 1
        if index >= len(lines):
            break
        try:
            natoms = int(lines[index].strip())
        except ValueError:
            break
        if index + natoms + 1 >= len(lines):
            break
        comment = lines[index + 1].strip()
        symbols: list[str] = []
        coords: list[list[float]] = []
        ok = True
        for line in lines[index + 2 : index + 2 + natoms]:
            parts = line.split()
            if len(parts) < 4:
                ok = False
                break
            try:
                xyz = [float(parts[1]), float(parts[2]), float(parts[3])]
            except ValueError:
                ok = False
                break
            symbols.append(parts[0])
            coords.append(xyz)
        if ok and len(symbols) == natoms:
            frames.append(XYZFrame(symbols=symbols, coords=np.asarray(coords), comment=comment))
        index += natoms + 2
    return frames


def infer_bonds(frame: XYZFrame, scale: float = 1.25) -> set[tuple[int, int]]:
    bonds: set[tuple[int, int]] = set()
    coords = frame.coords
    for i, symbol_i in enumerate(frame.symbols):
        for j in range(i + 1, len(frame.symbols)):
            symbol_j = frame.symbols[j]
            radius = RADIUS.get(symbol_i, 0.77) + RADIUS.get(symbol_j, 0.77)
            distance = float(np.linalg.norm(coords[i] - coords[j]))
            if 0.35 < distance <= scale * radius:
                bonds.add((i, j))
    return bonds


def min_distance(frame: XYZFrame | None) -> tuple[float | None, str | None]:
    if frame is None or len(frame.symbols) < 2:
        return None, None
    best = math.inf
    best_pair: tuple[int, int] | None = None
    for i in range(len(frame.symbols)):
        for j in range(i + 1, len(frame.symbols)):
            distance = float(np.linalg.norm(frame.coords[i] - frame.coords[j]))
            if distance < best:
                best = distance
                best_pair = (i, j)
    if best_pair is None:
        return None, None
    i, j = best_pair
    pair = f"{frame.symbols[i]}{i + 1}-{frame.symbols[j]}{j + 1}"
    return best, pair


def project_coords(coords: np.ndarray) -> np.ndarray:
    centered = coords - np.mean(coords, axis=0, keepdims=True)
    if centered.shape[0] >= 2:
        try:
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            projected = centered @ vt[:2].T
            if projected.shape[1] == 1:
                projected = np.column_stack([projected[:, 0], np.zeros(len(projected))])
            return projected
        except np.linalg.LinAlgError:
            pass
    if centered.shape[1] >= 2:
        return centered[:, :2]
    return np.column_stack([centered[:, 0], np.zeros(len(centered))])


def draw_molecule(
    ax: plt.Axes,
    frame: XYZFrame | None,
    title: str,
    added: set[tuple[int, int]] | None = None,
    removed: set[tuple[int, int]] | None = None,
) -> None:
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    if frame is None:
        ax.text(0.5, 0.5, "missing XYZ", ha="center", va="center", fontsize=10)
        return
    added = added or set()
    removed = removed or set()
    xy = project_coords(frame.coords)
    bonds = infer_bonds(frame)
    for i, j in bonds:
        color = "#8a8a8a"
        linewidth = 1.4
        if (i, j) in added:
            color = "#2e9d55"
            linewidth = 2.2
        if (i, j) in removed:
            color = "#c43c39"
            linewidth = 2.2
        ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]], color=color, lw=linewidth, zorder=1)
    for i, symbol in enumerate(frame.symbols):
        color = COLORS.get(symbol, "#666666")
        edge = "#111111" if symbol != "H" else "#777777"
        size = 95 if symbol != "H" else 55
        ax.scatter(xy[i, 0], xy[i, 1], s=size, c=color, edgecolors=edge, linewidths=0.6, zorder=2)
        ax.text(
            xy[i, 0],
            xy[i, 1] + 0.10,
            str(i + 1),
            ha="center",
            va="bottom",
            fontsize=7,
            color="#202020",
            zorder=3,
        )
    pad = 0.7
    xmin, xmax = float(np.min(xy[:, 0])), float(np.max(xy[:, 0]))
    ymin, ymax = float(np.min(xy[:, 1])), float(np.max(xy[:, 1]))
    if math.isclose(xmin, xmax):
        xmin -= 1.0
        xmax += 1.0
    if math.isclose(ymin, ymax):
        ymin -= 1.0
        ymax += 1.0
    ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_aspect("equal", adjustable="box")


def get_candidate_summary(candidate: dict[str, Any]) -> dict[str, Any]:
    return load_json(candidate.get("summary_path"))


def get_ts_xyz(candidate: dict[str, Any]) -> str | None:
    summary = get_candidate_summary(candidate)
    raw_paths = summary.get("raw_output_paths") or {}
    return raw_paths.get("ts_node_xyz")


def get_trajectory_source(candidate: dict[str, Any]) -> str | None:
    summary = get_candidate_summary(candidate)
    trajectory = summary.get("trajectory_source")
    if trajectory:
        return trajectory
    raw_paths = summary.get("raw_output_paths") or {}
    return raw_paths.get("opt_converged_xyz") or raw_paths.get("grown_string_xyz")


def compute_visual_check(candidate: dict[str, Any]) -> dict[str, Any]:
    reactant_frame = first_frame(candidate.get("reactant_xyz"))
    product_frame = first_frame(candidate.get("product_xyz"))
    product_min, product_min_pair = min_distance(product_frame)
    reactant_min, _ = min_distance(reactant_frame)
    added_count = None
    removed_count = None
    if reactant_frame is not None and product_frame is not None:
        if len(reactant_frame.symbols) == len(product_frame.symbols):
            reactant_bonds = infer_bonds(reactant_frame)
            product_bonds = infer_bonds(product_frame)
            added_count = len(product_bonds - reactant_bonds)
            removed_count = len(reactant_bonds - product_bonds)
    flags: list[str] = []
    if candidate.get("ranking_included") and product_frame is None:
        flags.append("ranked_missing_product_xyz")
    if product_min is not None and product_min < 0.55:
        flags.append(f"short_distance_{product_min:.2f}A")
    score = candidate.get("ranking_score_delta_e")
    if isinstance(score, (int, float)) and abs(score) > 500.0:
        flags.append(f"extreme_score_{score:.1f}")
    if candidate.get("ranking_included") and not str(candidate.get("status", "")).startswith("converged"):
        flags.append(f"ranked_status_{candidate.get('status')}")
    if added_count is not None and removed_count is not None and added_count + removed_count > 6:
        flags.append(f"many_bond_changes_{added_count + removed_count}")
    return {
        "reactant_min_distance": reactant_min,
        "product_min_distance": product_min,
        "product_min_pair": product_min_pair,
        "bond_added_count": added_count,
        "bond_removed_count": removed_count,
        "visual_flags": ";".join(flags),
    }


def first_frame(path: str | Path | None) -> XYZFrame | None:
    frames = read_xyz_frames(path)
    return frames[0] if frames else None


def last_frame(path: str | Path | None) -> XYZFrame | None:
    frames = read_xyz_frames(path)
    return frames[-1] if frames else None


def coords_to_text(coords: Any) -> str:
    if isinstance(coords, list):
        return "; ".join(str(item) for item in coords)
    return "" if coords is None else str(coords)


def population_percent(row: dict[str, Any]) -> float | None:
    population = row.get("relative_population")
    if isinstance(population, (int, float)):
        return 100.0 * float(population)
    return None


def short_case_label(case: str, max_len: int = 42) -> str:
    label = case
    label = label.replace("tutorial_demo_", "")
    label = label.replace("pilot_", "")
    label = label.replace("_sampled_", " ")
    label = label.replace("__ClGeom-", " ")
    label = label.replace("-opt", "")
    if len(label) > max_len:
        return label[: max_len - 1] + "..."
    return label


def flatten_rows(summary: dict[str, Any], summary_path: Path) -> list[dict[str, Any]]:
    case = summary.get("case") or summary_path.parent.name
    params = summary.get("search_parameters") or {}
    rows: list[dict[str, Any]] = []
    for candidate in summary.get("candidates", []):
        checks = compute_visual_check(candidate)
        rows.append(
            {
                "case": case,
                "summary_path": str(summary_path),
                "candidate_id": candidate.get("candidate_id"),
                "parent_id": candidate.get("parent_id"),
                "iteration": candidate.get("iteration"),
                "sample_index": candidate.get("sample_index"),
                "path_depth": candidate.get("path_depth"),
                "path_candidate_ids": "->".join(candidate.get("path_candidate_ids") or []),
                "status": candidate.get("status"),
                "ranking_included": candidate.get("ranking_included"),
                "ranking_exclusion_reason": candidate.get("ranking_exclusion_reason"),
                "ranking_score_delta_e": candidate.get("ranking_score_delta_e"),
                "ranking_score_source": candidate.get("ranking_score_source"),
                "product_delta_e": candidate.get("product_delta_e"),
                "path_product_delta_e": candidate.get("path_product_delta_e"),
                "local_ts_barrier_e": candidate.get("local_ts_barrier_e"),
                "path_rate_limiting_barrier_e": candidate.get("path_rate_limiting_barrier_e"),
                "has_ts": candidate.get("has_ts"),
                "exit_code": candidate.get("exit_code"),
                "runtime_error": candidate.get("runtime_error"),
                "driving_coords": coords_to_text(candidate.get("driving_coords")),
                "reactant_xyz": candidate.get("reactant_xyz"),
                "product_xyz": candidate.get("product_xyz"),
                "summary_json": candidate.get("summary_path"),
                "sample_count_per_reactant": params.get("sample_count_per_reactant"),
                "sample_iterations": params.get("sample_iterations"),
                "resample_top_k": params.get("resample_top_k"),
                "score_mode": params.get("sample_score_mode"),
                "min_quality": params.get("sample_min_quality"),
                **checks,
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_summary_rows(summaries: list[tuple[Path, dict[str, Any]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path, summary in summaries:
        candidates = summary.get("candidates", [])
        status_counts = Counter(str(row.get("status")) for row in candidates)
        error_counts = Counter()
        for row in candidates:
            reason = row.get("ranking_exclusion_reason")
            if reason:
                error_counts[str(reason)] += 1
        params = summary.get("search_parameters") or {}
        rows.append(
            {
                "case": summary.get("case") or path.parent.name,
                "summary_path": str(path),
                "candidate_count": summary.get("candidate_count", len(candidates)),
                "ranked_candidate_count": summary.get("ranked_candidate_count"),
                "iterations": params.get("sample_iterations"),
                "sample_count_per_reactant": params.get("sample_count_per_reactant"),
                "resample_top_k": params.get("resample_top_k"),
                "score_mode": params.get("sample_score_mode"),
                "min_quality": params.get("sample_min_quality"),
                "elapsed_seconds": summary.get("elapsed_seconds"),
                "status_counts": json.dumps(status_counts, sort_keys=True),
                "exclusion_counts": json.dumps(error_counts, sort_keys=True),
            }
        )
    return rows


def plot_status_counts(rows: list[dict[str, Any]], output_dir: Path) -> Path:
    counts = Counter(str(row.get("status")) for row in rows)
    path = output_dir / "figures" / "status_counts.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.35 * len(counts))))
    labels = [label for label, _ in counts.most_common()]
    values = [counts[label] for label in labels]
    ax.barh(labels, values, color="#4f7cac")
    ax.invert_yaxis()
    ax.set_xlabel("Candidate count")
    ax.set_title("Candidate status counts")
    for i, value in enumerate(values):
        ax.text(value + 0.2, i, str(value), va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_top_populations(summaries: list[tuple[Path, dict[str, Any]]], output_dir: Path, top_n: int) -> Path:
    rows: list[tuple[str, int, float, float | None]] = []
    for path, summary in summaries:
        case = str(summary.get("case") or path.parent.name)
        for top in (summary.get("overall_top_candidates") or [])[:top_n]:
            score = top.get("ranking_score_delta_e")
            if isinstance(score, (int, float)):
                rows.append((case, int(top.get("rank", len(rows) + 1)), float(score), population_percent(top)))
    path = output_dir / "figures" / "top_candidate_populations.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax1 = plt.subplots(figsize=(10, max(4.5, 0.36 * max(1, len(rows)) + 1.2)))
    labels = [f"{short_case_label(case)}  #{rank}" for case, rank, _, _ in rows]
    scores = [score for _, _, score, _ in rows]
    pops = [0.0 if pop is None else pop for _, _, _, pop in rows]
    y = np.arange(len(rows))
    if rows:
        ax1.barh(y, scores, color="#587b7f", alpha=0.8, label="score dE")
        ax1.set_yticks(y)
        ax1.set_yticklabels(labels, fontsize=7)
        ax1.invert_yaxis()
    ax1.set_xlabel("Ranking score dE")
    ax1.set_title("Top sampled candidates and relative populations")
    ax2 = ax1.twiny()
    if rows:
        ax2.scatter(pops, y, color="#c75146", s=28, label="population", zorder=3)
    ax2.set_xlabel("Relative population (%)")
    ax2.set_xlim(0, 105)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_iteration_counts(summaries: list[tuple[Path, dict[str, Any]]], output_dir: Path) -> Path:
    rows: list[tuple[str, int, int, int]] = []
    for path, summary in summaries:
        case = str(summary.get("case") or path.parent.name)
        for iteration in summary.get("iterations", []):
            rows.append(
                (
                    case,
                    int(iteration.get("iteration", 0)),
                    int(iteration.get("candidate_count", 0)),
                    int(iteration.get("ranked_candidate_count", 0)),
                )
            )
    path = output_dir / "figures" / "iteration_counts.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(8, 0.45 * max(1, len(rows))), 4.5))
    x = np.arange(len(rows))
    labels = [f"{case}\nit{iteration}" for case, iteration, _, _ in rows]
    candidate_counts = [candidate_count for _, _, candidate_count, _ in rows]
    ranked_counts = [ranked_count for _, _, _, ranked_count in rows]
    if rows:
        ax.bar(x - 0.18, candidate_counts, width=0.36, color="#a6a867", label="candidates")
        ax.bar(x + 0.18, ranked_counts, width=0.36, color="#515b3a", label="ranked")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Count")
    ax.set_title("Per-iteration candidate yield")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def make_candidate_panel(
    candidate: dict[str, Any],
    output_dir: Path,
    prefix: str,
    rank: int,
) -> Path | None:
    reactant = first_frame(candidate.get("reactant_xyz"))
    product = first_frame(candidate.get("product_xyz"))
    ts_frame = first_frame(get_ts_xyz(candidate))
    if reactant is None and product is None and ts_frame is None:
        return None
    added: set[tuple[int, int]] = set()
    removed: set[tuple[int, int]] = set()
    if reactant is not None and product is not None and len(reactant.symbols) == len(product.symbols):
        reactant_bonds = infer_bonds(reactant)
        product_bonds = infer_bonds(product)
        added = product_bonds - reactant_bonds
        removed = reactant_bonds - product_bonds
    path = output_dir / "figures" / f"{prefix}_rank{rank:02d}_{candidate.get('candidate_id')}_panel.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    draw_molecule(axes[0], reactant, "Reactant", removed=removed)
    draw_molecule(axes[1], ts_frame, "TS node" if ts_frame is not None else "TS node missing")
    draw_molecule(axes[2], product, "Product", added=added)
    coords = coords_to_text(candidate.get("driving_coords"))
    score = candidate.get("ranking_score_delta_e")
    pop = population_percent(candidate)
    score_text = f"score={score:.3f}" if isinstance(score, (int, float)) else "score=n/a"
    pop_text = f"pop={pop:.2f}%" if pop is not None else "pop=n/a"
    fig.suptitle(
        f"{candidate.get('candidate_id')} {score_text} {pop_text} {candidate.get('status')} | {coords}",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def candidate_by_id(summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row.get("candidate_id")): row for row in summary.get("candidates", [])}


def render_frame_png(frame: XYZFrame, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(4.2, 3.5))
    draw_molecule(ax, frame, title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def sampled_frames(frames: list[XYZFrame], max_count: int) -> list[XYZFrame]:
    if len(frames) <= max_count:
        return frames
    indexes = np.linspace(0, len(frames) - 1, max_count, dtype=int)
    return [frames[int(index)] for index in indexes]


def make_top_path_gif(summary: dict[str, Any], output_dir: Path, max_frames: int) -> Path | None:
    if imageio is None:
        return None
    top = (summary.get("overall_top_candidates") or [None])[0]
    if not top:
        return None
    by_id = candidate_by_id(summary)
    path_ids = top.get("path_candidate_ids") or [top.get("candidate_id")]
    path_ids = [candidate_id for candidate_id in path_ids if candidate_id in by_id]
    if not path_ids:
        return None
    per_step = max(3, max_frames // max(1, len(path_ids)))
    frames_for_gif: list[tuple[XYZFrame, str]] = []
    for step, candidate_id in enumerate(path_ids, start=1):
        candidate = by_id[candidate_id]
        trajectory = get_trajectory_source(candidate)
        frames = read_xyz_frames(trajectory)
        if not frames:
            product = first_frame(candidate.get("product_xyz"))
            if product is not None:
                frames = [product]
        for frame_index, frame in enumerate(sampled_frames(frames, per_step), start=1):
            frames_for_gif.append((frame, f"step {step}: {candidate_id} frame {frame_index}/{len(frames)}"))
    if not frames_for_gif:
        return None
    gif_dir = output_dir / "figures" / "_gif_frames"
    gif_dir.mkdir(parents=True, exist_ok=True)
    png_paths: list[Path] = []
    for i, (frame, title) in enumerate(frames_for_gif[:max_frames], start=1):
        png_path = gif_dir / f"top_path_{i:03d}.png"
        render_frame_png(frame, png_path, title)
        png_paths.append(png_path)
    images = [imageio.imread(png_path) for png_path in png_paths]
    gif_path = output_dir / "figures" / "top_path_trajectory.gif"
    imageio.mimsave(gif_path, images, duration=0.35)
    return gif_path


def make_path_tree(summary: dict[str, Any], output_dir: Path, prefix: str) -> Path | None:
    candidates = summary.get("candidates", [])
    if not candidates:
        return None
    ranked_or_top = [
        row
        for row in candidates
        if row.get("ranking_included")
        or row.get("candidate_id")
        in {
            cid
            for top in summary.get("overall_top_candidates", [])
            for cid in (top.get("path_candidate_ids") or [])
        }
    ]
    if not ranked_or_top:
        ranked_or_top = candidates[:20]
    ranked_or_top = ranked_or_top[:40]
    by_iter: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in ranked_or_top:
        by_iter[int(row.get("iteration") or 0)].append(row)
    positions: dict[str, tuple[float, float]] = {}
    for iteration, rows in sorted(by_iter.items()):
        for offset, row in enumerate(sorted(rows, key=lambda item: str(item.get("candidate_id")))):
            y = -offset
            positions[str(row.get("candidate_id"))] = (float(iteration), float(y))
    path = output_dir / "figures" / f"{prefix}_path_tree.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, max(3.5, 0.4 * max(len(rows) for rows in by_iter.values()))))
    for row in ranked_or_top:
        cid = str(row.get("candidate_id"))
        parent = str(row.get("parent_id"))
        if parent in positions and cid in positions:
            x0, y0 = positions[parent]
            x1, y1 = positions[cid]
            ax.plot([x0, x1], [y0, y1], color="#a0a0a0", lw=1.0, zorder=1)
    for row in ranked_or_top:
        cid = str(row.get("candidate_id"))
        x, y = positions[cid]
        included = bool(row.get("ranking_included"))
        color = "#2e9d55" if included else "#c0c0c0"
        ax.scatter([x], [y], s=80, color=color, edgecolors="#222222", zorder=2)
        score = row.get("ranking_score_delta_e")
        score_text = f"{score:.1f}" if isinstance(score, (int, float)) else "n/a"
        ax.text(x + 0.03, y, f"{cid}\n{score_text}", va="center", fontsize=7, clip_on=False)
    xs = [value[0] for value in positions.values()]
    ys = [value[1] for value in positions.values()]
    if xs and ys:
        ax.set_xlim(min(xs) - 0.05, max(xs) + 0.20)
        ax.set_ylim(min(ys) - 0.25, max(ys) + 0.25)
    ax.set_title(f"Sampled path tree: {short_case_label(str(summary.get('case') or prefix), 60)}")
    ax.set_xlabel("Iteration")
    ax.set_yticks([])
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def format_float(value: Any, digits: int = 3) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}"
    return "n/a"


def write_report(
    output_dir: Path,
    title: str,
    summaries: list[tuple[Path, dict[str, Any]]],
    candidate_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    figures: list[Path],
) -> Path:
    report = output_dir / "sampled_search_analysis_report.md"
    status_counts = Counter(str(row.get("status")) for row in candidate_rows)
    ranked = [row for row in candidate_rows if str(row.get("ranking_included")) == "True"]
    flagged = [row for row in candidate_rows if row.get("visual_flags")]
    lines: list[str] = [
        f"# {title}",
        "",
        "## Inputs",
    ]
    for path, _ in summaries:
        lines.append(f"- `{path}`")
    lines.extend(
        [
            "",
            "## Aggregate Summary",
            "",
            f"- Search summaries: {len(summaries)}",
            f"- Total candidates: {len(candidate_rows)}",
            f"- Ranked candidates: {len(ranked)}",
            f"- Visual-check flags: {len(flagged)}",
            "",
            "Status counts:",
        ]
    )
    for status, count in status_counts.most_common():
        lines.append(f"- `{status}`: {count}")
    lines.extend(["", "## Per-Run Summary", ""])
    lines.append("| case | candidates | ranked | iterations | score mode | elapsed (s) |")
    lines.append("|---|---:|---:|---:|---|---:|")
    for row in summary_rows:
        lines.append(
            "| {case} | {candidate_count} | {ranked_candidate_count} | {iterations} | "
            "{score_mode} | {elapsed} |".format(
                case=row.get("case"),
                candidate_count=row.get("candidate_count"),
                ranked_candidate_count=row.get("ranked_candidate_count"),
                iterations=row.get("iterations"),
                score_mode=row.get("score_mode"),
                elapsed=format_float(row.get("elapsed_seconds"), 1),
            )
        )
    lines.extend(["", "## Top Candidates", ""])
    lines.append("| case | rank | path | score dE | population | status | coordinates | flags |")
    lines.append("|---|---:|---|---:|---:|---|---|---|")
    for path, summary in summaries:
        case = summary.get("case") or path.parent.name
        for top in (summary.get("overall_top_candidates") or [])[:5]:
            pop = population_percent(top)
            lines.append(
                "| {case} | {rank} | {path_ids} | {score} | {pop} | {status} | {coords} | {flags} |".format(
                    case=case,
                    rank=top.get("rank"),
                    path_ids="->".join(top.get("path_candidate_ids") or [str(top.get("candidate_id"))]),
                    score=format_float(top.get("ranking_score_delta_e"), 3),
                    pop=f"{pop:.2f}%" if pop is not None else "n/a",
                    status=top.get("status"),
                    coords=coords_to_text(top.get("driving_coords")),
                    flags=compute_visual_check(top).get("visual_flags") or "",
                )
            )
    lines.extend(["", "## Visual Checks", ""])
    if flagged:
        lines.append("| case | candidate | status | score dE | flag | product min distance |")
        lines.append("|---|---|---|---:|---|---:|")
        for row in flagged[:25]:
            lines.append(
                "| {case} | {candidate} | {status} | {score} | {flags} | {distance} |".format(
                    case=row.get("case"),
                    candidate=row.get("candidate_id"),
                    status=row.get("status"),
                    score=format_float(row.get("ranking_score_delta_e"), 3),
                    flags=row.get("visual_flags"),
                    distance=format_float(row.get("product_min_distance"), 3),
                )
            )
    else:
        lines.append("No visual-check flags were triggered by the automated checks.")
    lines.extend(
        [
            "",
            "Notes:",
            "- Populations are relative to ranked candidates in each sampled search summary.",
            "- Extreme scores and very short interatomic distances are inspection flags, not automatic failures.",
            "- MLIP/SE-GSM candidates that look promising should still be refined with the target quantum-chemistry method.",
            "",
            "## Generated Files",
            "",
            f"- `candidate_table.csv`",
            f"- `summary_table.csv`",
        ]
    )
    for figure in figures:
        lines.append(f"- `{figure.relative_to(output_dir)}`")
    report.write_text("\n".join(lines) + "\n")
    return report


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_paths = discover_summaries(args.input)
    if not summary_paths:
        raise SystemExit("No candidate_search_summary.json files found.")
    summaries = [(path, json.loads(path.read_text())) for path in summary_paths]

    candidate_rows: list[dict[str, Any]] = []
    for path, summary in summaries:
        candidate_rows.extend(flatten_rows(summary, path))
    summary_rows = make_summary_rows(summaries)

    write_csv(output_dir / "candidate_table.csv", candidate_rows)
    write_csv(output_dir / "summary_table.csv", summary_rows)

    figures: list[Path] = [
        plot_status_counts(candidate_rows, output_dir),
        plot_top_populations(summaries, output_dir, args.top_n),
        plot_iteration_counts(summaries, output_dir),
    ]
    for path, summary in summaries[:8]:
        prefix = slugify(str(summary.get("case") or path.parent.name))
        tree = make_path_tree(summary, output_dir, prefix)
        if tree:
            figures.append(tree)
        for rank, candidate in enumerate((summary.get("overall_top_candidates") or [])[: args.top_n], start=1):
            panel = make_candidate_panel(candidate, output_dir, prefix, rank)
            if panel:
                figures.append(panel)
    gif = make_top_path_gif(summaries[0][1], output_dir, args.max_gif_frames)
    if gif:
        figures.append(gif)

    report = write_report(
        output_dir=output_dir,
        title=args.title,
        summaries=summaries,
        candidate_rows=candidate_rows,
        summary_rows=summary_rows,
        figures=figures,
    )
    print(f"Wrote analysis report: {report}")
    print(f"Wrote candidate table: {output_dir / 'candidate_table.csv'}")
    print(f"Wrote summary table: {output_dir / 'summary_table.csv'}")
    print(f"Wrote {len(figures)} figure/artifact files under: {output_dir / 'figures'}")


if __name__ == "__main__":
    main()
