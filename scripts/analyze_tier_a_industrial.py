#!/usr/bin/env python3
"""Tier-A industrial-reactant analysis for the Zimmerman ReactIP benchmark.

This is a reporting-only script. It reads the industrial classification CSV,
the saved Zimmerman benchmark JSONL records, and saved XYZ product structures.
It does not rerun SE-GSM, MLIP inference, or DFT.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

_CACHE_ROOT = Path(os.environ.get("TMPDIR", "/tmp")) / "reactip_tier_a_analysis"
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT / "xdg"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.analyze_zimmerman_benchmark import (  # noqa: E402
    OUT_BUDGET,
    OUT_COORD,
    OUT_CORRECT,
    OUT_CORRECT_TS,
    OUT_DIFF,
    OUT_NOREACT,
    OUT_OOD,
    classify_outcome,
    compute_metrics,
    load_records,
    _completed,
    _correct_product,
    _finite,
)
from scripts.reaction_network import _ROOT_FRAME, draw_network, node_png  # noqa: E402
from reactip.visualize import bond_change, read_xyz_frames  # noqa: E402


OUTCOME_ORDER = [
    OUT_CORRECT_TS,
    OUT_CORRECT,
    OUT_DIFF,
    OUT_NOREACT,
    OUT_OOD,
    OUT_COORD,
    OUT_BUDGET,
    "not run",
]
OUTCOME_COLOR = {
    OUT_CORRECT_TS: "#1b5e34",
    OUT_CORRECT: "#5aa86f",
    OUT_DIFF: "#e1a740",
    OUT_NOREACT: "#dd8452",
    OUT_OOD: "#4c72b0",
    OUT_COORD: "#9aa0a6",   # coordinate/numerical failure and time-out share
    OUT_BUDGET: "#9aa0a6",  # one "search failed" colour + label
    "not run": "#e6e9ee",
}
# Plain-English labels used in the figures (self-explanatory, no glossary needed).
# The two failure modes (numerical breakdown, time-out) are merged into a single
# "Search failed" category so the reader is not asked to distinguish them.
OUTCOME_LABEL = {
    OUT_CORRECT_TS: "Correct product + verified TS",
    OUT_CORRECT: "Correct product",
    OUT_DIFF: "Different product",
    OUT_NOREACT: "No reaction (back to reactant)",
    OUT_OOD: "Geometry outside MLIP range",
    OUT_COORD: "Search failed",
    OUT_BUDGET: "Search failed",
    "not run": "Not run",
}
# Short form for compact network-node captions.
OUTCOME_SHORT = {
    OUT_CORRECT_TS: "correct product + TS",
    OUT_CORRECT: "correct product",
    OUT_DIFF: "different product",
    OUT_NOREACT: "no reaction",
    OUT_OOD: "out of MLIP range",
    OUT_COORD: "search failed",
    OUT_BUDGET: "search failed",
    "not run": "not run",
}

# Three reader-facing groups the individual outcomes roll up into (Figure 2).
GRP_RECOVERED = "Target reaction reached"
GRP_OTHER = "Other / no product"
GRP_INCOMPLETE = "Search did not finish"
OUTCOME_GROUP = {
    OUT_CORRECT_TS: GRP_RECOVERED,
    OUT_CORRECT: GRP_RECOVERED,
    OUT_DIFF: GRP_OTHER,
    OUT_NOREACT: GRP_OTHER,
    OUT_OOD: GRP_INCOMPLETE,
    OUT_COORD: GRP_INCOMPLETE,
    OUT_BUDGET: GRP_INCOMPLETE,
}
GROUP_ORDER = [GRP_RECOVERED, GRP_OTHER, GRP_INCOMPLETE]
GROUP_COLOR = {GRP_RECOVERED: "#1b5e34", GRP_OTHER: "#dd8452", GRP_INCOMPLETE: "#5a6470"}


def outcome_legend(outcomes) -> list[tuple[str, str, str]]:
    """Unique (color, linestyle, label) key entries for the outcomes present,
    in canonical order, deduped so the merged 'Search failed' shows once."""
    seen, out = set(), []
    for o in OUTCOME_ORDER:
        if o not in outcomes:
            continue
        key = (OUTCOME_COLOR[o], OUTCOME_LABEL[o])
        if key in seen:
            continue
        seen.add(key)
        out.append((OUTCOME_COLOR[o], "-", OUTCOME_LABEL[o]))
    return out


def pct(n: int, d: int, digits: int = 0) -> str:
    if not d:
        return "0/0"
    return f"{n}/{d} ({100 * n / d:.{digits}f}%)"


def fmt(value: Any, digits: int = 1, blank: str = "") -> str:
    v = _finite(value)
    return blank if v is None else f"{v:.{digits}f}"


def slug(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()
    return s or "item"


def short_reactant(name: str) -> str:
    """Compact display name for a reactant system: when a name carries both a
    descriptive and a precise chemical name (e.g. 'fluorinated ethylene oxide
    (hexafluoropropylene oxide)'), keep only the precise one in parentheses so
    long dual names do not crowd the axis."""
    m = re.search(r"\(([^)]+)\)", name)
    return m.group(1) if m else name


def md_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    header = rows[0]
    sep = ["---"] * len(header)
    return "\n".join("| " + " | ".join(row) + " |" for row in [header, sep, *rows[1:]])


def csv_write(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def parse_run_specs(specs: list[str]) -> list[tuple[str, Path]]:
    out = []
    for spec in specs:
        path_s, _, label = spec.partition(":")
        path = Path(path_s)
        if not path.is_absolute():
            path = ROOT / path
        out.append((label or path.name, path))
    return out


def load_industrial_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def rank_record(record: dict[str, Any] | None) -> tuple:
    """Sort key for the single best saved output to display for one reaction."""
    if record is None:
        return (-1, 0, 0, 0, 0.0)
    correct = _correct_product(record)
    completed = _completed(record)
    saddle = record.get("ts_is_first_order_saddle") is True
    has_ts = bool(record.get("has_ts"))
    if correct and saddle:
        tier = 7
    elif correct and has_ts:
        tier = 6
    elif correct:
        tier = 5
    elif completed and saddle:
        tier = 4
    elif completed and has_ts:
        tier = 3
    elif completed:
        tier = 2
    elif record.get("product_bond_match") is True:
        tier = 1
    else:
        tier = 0
    rmsd = _finite(record.get("ts_rmsd_heavy_angstrom"))
    rmsd_score = -rmsd if rmsd is not None else -1e6
    runtime = _finite(record.get("elapsed_seconds"))
    runtime_score = -runtime if runtime is not None else -1e6
    return (tier, int(saddle), int(has_ts), rmsd_score, runtime_score)


def best_record_for(
    rid: str,
    records_by_run: dict[str, dict[str, dict[str, Any]]],
    run_dirs: dict[str, Path],
) -> dict[str, Any] | None:
    best = None
    for label, by_id in records_by_run.items():
        rec = by_id.get(rid)
        if rec is None:
            continue
        candidate = dict(rec)
        candidate["_run_label"] = label
        candidate["_run_dir"] = str(run_dirs[label])
        candidate["_case_dir_resolved"] = str(run_dirs[label] / rid)
        if best is None or rank_record(candidate) > rank_record(best):
            best = candidate
    return best


def union_flags(rid: str, records_by_run: dict[str, dict[str, dict[str, Any]]]) -> dict[str, bool]:
    recs = [by_id[rid] for by_id in records_by_run.values() if rid in by_id]
    return {
        "has_output": bool(recs),
        "path_found": any(_completed(r) for r in recs),
        "correct_product": any(_correct_product(r) for r in recs),
        "ts_located": any(bool(r.get("has_ts")) for r in recs),
        "verified_ts": any(r.get("ts_is_first_order_saddle") is True for r in recs),
        "correct_product_and_verified_ts": any(
            _correct_product(r) and r.get("ts_is_first_order_saddle") is True for r in recs
        ),
    }


def first_structure(path: Path | None):
    if path is None or not path.exists():
        return None
    frames = read_xyz_frames(path)
    return frames[0] if frames else None


def product_path(record: dict[str, Any] | None) -> Path | None:
    if record is None:
        return None
    case_dir = Path(record.get("_case_dir_resolved") or "")
    p = case_dir / "reactip_product.xyz"
    if p.exists():
        return p
    raw = record.get("reactip_product_xyz")
    if raw and Path(raw).exists():
        return Path(raw)
    return None


def reference_reactant_path(data_dir: Path, rid: str) -> Path:
    return data_dir / "zimmerman2013" / rid / "reactant.xyz"


def intended_reaction_label(rid: str, data_dir: Path, symbols=None) -> str:
    """Self-explanatory driving-coordinate label for one Zimmerman path, read
    from the dataset ``meta.json`` — e.g. 'form C1–C5, C4–C6' / 'break O6–O7'.
    This is the transformation the path *asks* the search to perform; the node
    then shows what ReactIP actually produced."""
    meta_p = data_dir / "zimmerman2013" / rid / "meta.json"
    if not meta_p.exists():
        return ""
    try:
        meta = json.loads(meta_p.read_text())
    except Exception:
        return ""

    def tag(i: int) -> str:
        if symbols and 1 <= i <= len(symbols):
            return f"{symbols[i - 1]}{i}"
        return str(i)

    def pairs(key: str) -> list[str]:
        return [f"{tag(int(a))}–{tag(int(b))}" for a, b in (meta.get(key) or [])]

    parts = []
    formed, broken = pairs("ADD"), pairs("BREAK")
    if formed:
        parts.append("form " + ", ".join(formed))
    if broken:
        parts.append("break " + ", ".join(broken))
    if meta.get("torsion"):
        parts.append("torsion")
    return "\n".join(parts)


def run_label_cells(rid: str, labels: list[str], records_by_run: dict[str, dict[str, dict[str, Any]]]) -> dict[str, str]:
    cells = {}
    for label in labels:
        rec = records_by_run[label].get(rid)
        cells[f"{label}_outcome"] = classify_outcome(rec) if rec else "not run"
        cells[f"{label}_barrier_kcal_mol"] = fmt(rec.get("ts_energy") if rec else None, 3)
        cells[f"{label}_delta_e_kcal_mol"] = fmt(rec.get("delta_e") if rec else None, 3)
    return cells


def make_per_reaction_rows(
    tier_rows: list[dict[str, str]],
    labels: list[str],
    records_by_run: dict[str, dict[str, dict[str, Any]]],
    run_dirs: dict[str, Path],
) -> list[dict[str, Any]]:
    rows = []
    for src in tier_rows:
        rid = src["id"]
        flags = union_flags(rid, records_by_run)
        best = best_record_for(rid, records_by_run, run_dirs)
        best_outcome = classify_outcome(best) if best else "not run"
        row = {
            "reaction_id": rid,
            "si_index": src.get("si_index", ""),
            "reactant_name": src.get("reactant_name", ""),
            "formula": src.get("formula", ""),
            "dataset_status": src.get("status", ""),
            "reactip_domain": src.get("reactip_domain", ""),
            "tier": src.get("tier", ""),
            "industrial_reaction_class": src.get("industrial_reaction_class", ""),
            "industrial_process_or_product": src.get("industrial_process_or_product", ""),
            "highlight": src.get("highlight", ""),
            "has_saved_output": flags["has_output"],
            "union_path_found": flags["path_found"],
            "union_correct_product": flags["correct_product"],
            "union_ts_located": flags["ts_located"],
            "union_verified_ts": flags["verified_ts"],
            "union_correct_product_and_verified_ts": flags["correct_product_and_verified_ts"],
            "best_run": best.get("_run_label", "") if best else "",
            "best_outcome": best_outcome,
            "best_barrier_mlip_kcal_mol": fmt(best.get("ts_energy") if best else None, 3),
            "best_reaction_energy_mlip_kcal_mol": fmt(best.get("delta_e") if best else None, 3),
            "best_ts_rmsd_heavy_A": fmt(best.get("ts_rmsd_heavy_angstrom") if best else None, 3),
            "best_wall_time_s": fmt(best.get("elapsed_seconds") if best else None, 2),
            "best_case_dir": best.get("_case_dir_resolved", "") if best else "",
        }
        row.update(run_label_cells(rid, labels, records_by_run))
        rows.append(row)
    return rows


def make_reactant_rows(
    per_rows: list[dict[str, Any]],
    baseline_label: str,
    records_by_run: dict[str, dict[str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_rows:
        grouped[row["reactant_name"]].append(row)
    out = []
    for reactant, rows in grouped.items():
        output_rows = [r for r in rows if r["has_saved_output"]]
        baseline_records = [
            records_by_run[baseline_label][r["reaction_id"]]
            for r in output_rows
            if r["reaction_id"] in records_by_run[baseline_label]
        ]
        out.append({
            "reactant_name": reactant,
            "classified_tier_a_reactions": len(rows),
            "saved_output_reactions": len(output_rows),
            "industrial_reaction_class": rows[0].get("industrial_reaction_class", ""),
            "baseline_path_found": sum(_completed(r) for r in baseline_records),
            "baseline_correct_product": sum(_correct_product(r) for r in baseline_records),
            "baseline_verified_ts": sum(r.get("ts_is_first_order_saddle") is True for r in baseline_records),
            "baseline_correct_product_and_verified_ts": sum(
                _correct_product(r) and r.get("ts_is_first_order_saddle") is True
                for r in baseline_records
            ),
            "union_path_found": sum(bool(r["union_path_found"]) for r in output_rows),
            "union_correct_product": sum(bool(r["union_correct_product"]) for r in output_rows),
            "union_verified_ts": sum(bool(r["union_verified_ts"]) for r in output_rows),
            "union_correct_product_and_verified_ts": sum(
                bool(r["union_correct_product_and_verified_ts"]) for r in output_rows
            ),
            "network_figure": "",
        })
    return sorted(out, key=lambda r: (-r["saved_output_reactions"], r["reactant_name"]))


def plot_ladder(
    path: Path,
    baseline_metrics: dict[str, Any],
    union_counts: dict[str, int],
    n: int,
) -> None:
    cats = ["Path found", "Correct product", "TS located", "Verified TS", "Correct + TS"]
    baseline = [
        baseline_metrics["n_completed"],
        baseline_metrics["n_correct_product"],
        baseline_metrics["n_has_ts"],
        baseline_metrics["n_saddle"],
        baseline_metrics["n_correct_with_ts"],
    ]
    union = [
        union_counts["path_found"],
        union_counts["correct_product"],
        union_counts["ts_located"],
        union_counts["verified_ts"],
        union_counts["correct_product_and_verified_ts"],
    ]
    x = np.arange(len(cats))
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    ax.bar(x - 0.18, baseline, width=0.36, color="#9fb3c8", label="default run")
    ax.bar(x + 0.18, union, width=0.36, color="#2a7f46", label="best of 3 search settings")
    for xi, vals in zip(x, zip(baseline, union)):
        for off, v in zip((-0.18, 0.18), vals):
            ax.text(xi + off, v + 0.45, str(v), ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(max(baseline), max(union), 1) * 1.24)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=15, ha="right")
    ax.set_ylabel(f"number of reactions ({n})")
    ax.set_title("How far ReactIP's SE-GSM search gets",
                 pad=26, fontsize=13, fontweight="bold")
    ax.text(0.5, 1.035,
            "each level is a stricter requirement than the one on its left",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=9.5, color="#5a6470")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", color="#dfe3e8", linewidth=0.8)
    ax.set_axisbelow(True)
    # Spell out the two bar series so the figure needs no external context.
    fig.text(0.5, 0.005,
             "default run = ReactIP's standard search settings   ·   "
             "best of 3 = counted if any of three progressively relaxed "
             "force/energy-guard settings recovered it",
             ha="center", va="bottom", fontsize=8.5, color="#5a6470")
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def plot_outcomes(path: Path, outcomes: list[str]) -> None:
    """Best outcome per Tier A reaction — one mutually-exclusive category each,
    rolled into three reader-facing groups (recovered / other / did not finish).
    The two failure modes are merged into a single 'Search failed' bar."""
    n = len(outcomes)
    counts = Counter(outcomes)

    y = 0.0
    bar_rows: list[tuple[float, str, int, str]] = []  # (y, label, val, color)
    head_rows: list[tuple[float, str, int]] = []       # (y, group, subtotal)
    for g in GROUP_ORDER:
        cats = [c for c in OUTCOME_ORDER if OUTCOME_GROUP.get(c) == g and counts.get(c)]
        if not cats:
            continue
        subtotal = sum(counts[c] for c in cats)
        head_rows.append((y, g, subtotal))
        y -= 0.85
        # Merge outcomes that share a display label (coord + time-out -> failed).
        merged: dict[str, list] = {}
        for c in cats:
            lbl = OUTCOME_LABEL[c]
            merged.setdefault(lbl, [0, OUTCOME_COLOR[c]])
            merged[lbl][0] += counts[c]
        for lbl, (val, col) in merged.items():
            bar_rows.append((y, lbl, val, col))
            y -= 1.0
        y -= 0.55  # gap before next group

    vmax = max(v for _, _, v, _ in bar_rows)
    fig, ax = plt.subplots(figsize=(10.0, 5.4))
    for yy, lab, val, col in bar_rows:
        ax.barh(yy, val, color=col, height=0.72, zorder=3)
        ax.text(val + vmax * 0.015, yy, f"{val}  ({100 * val / n:.0f}%)",
                va="center", ha="left", fontsize=10)
    ax.set_yticks([yy for yy, _, _, _ in bar_rows])
    ax.set_yticklabels([lab for _, lab, _, _ in bar_rows], fontsize=10.5)
    for yy, g, sub in head_rows:
        ax.text(0.0, yy, f"{g.upper()}   —   {sub}/{n} ({100 * sub / n:.0f}%)",
                va="center", ha="left", fontsize=10, fontweight="bold",
                color=GROUP_COLOR[g])
    ax.set_ylim(y + 0.35, 0.9)
    ax.set_xlim(0, vmax * 1.26)
    ax.set_xlabel(f"number of reactions ({n})")
    ax.set_title("What ReactIP produced for each reaction",
                 fontsize=13, fontweight="bold", pad=10)
    ax.grid(axis="x", color="#dfe3e8", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def plot_reactant_coverage(path: Path, reactant_rows: list[dict[str, Any]]) -> None:
    """Nested bars per reactant system: total Zimmerman paths, how many reached
    the correct product (best of the search settings), and how many of those also
    have a verified transition state."""
    rows = sorted(reactant_rows, key=lambda r: (r["saved_output_reactions"], r["reactant_name"]))
    labels = [short_reactant(r["reactant_name"]) for r in rows]
    total = [r["saved_output_reactions"] for r in rows]
    correct = [r["union_correct_product"] for r in rows]
    correct_ts = [r["union_correct_product_and_verified_ts"] for r in rows]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(9.8, 0.62 * len(rows) + 2.4))
    ax.barh(y, total, height=0.60, color="#d8dde5", label="reaction paths (total)")
    ax.barh(y, correct, height=0.60, color="#5aa86f", label="correct product")
    ax.barh(y, correct_ts, height=0.60, color="#1b5e34", label="…with verified transition state")
    for yy, t, c in zip(y, total, correct):
        ax.text(t + max(total) * 0.02, yy, f"{c}/{t}", va="center", fontsize=9, color="#444")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("number of reaction paths")
    ax.set_title("Reaction-pathway outcomes by reactant system",
                 fontsize=13, fontweight="bold", pad=24)
    ax.text(0.5, 1.015, "counts are the best of the three search settings",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=9.5, color="#5a6470")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", color="#dfe3e8", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(total + [1]) + 1.4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def plot_reactant_network(
    *,
    reactant_name: str,
    rows: list[dict[str, Any]],
    best_by_id: dict[str, dict[str, Any] | None],
    data_dir: Path,
    out_path: Path,
) -> Path | None:
    output_rows = [r for r in rows if r["has_saved_output"]]
    if len(output_rows) <= 1:
        return None
    output_rows = sorted(output_rows, key=lambda r: int(r.get("si_index") or 0))

    # Root reactant structure (shared by every path of this reactant system).
    root = None
    for row in output_rows:
        root = first_structure(reference_reactant_path(data_dir, row["reaction_id"]))
        if root is not None:
            break
    root_syms = list(root.symbols) if root is not None else None

    n = len(output_rows)
    radius = 0.35
    arc = 2 * math.pi * radius / max(n, 1)   # shrink nodes if the ring is crowded
    node_w = max(0.085, min(0.145, 0.80 * arc))

    nodes = [{
        "id": "root",
        "pos": (0.5, 0.52),
        "png": node_png(root, (), size=(470, 400)) if root is not None else None,
        "caption": f"reactant\n{output_rows[0].get('formula', '')}",
        "frame_color": _ROOT_FRAME,
        "is_root": True,
        "w": 0.19,
    }]
    edges = []
    present: set[str] = set()
    for i, row in enumerate(output_rows):
        rid = row["reaction_id"]
        rec = best_by_id.get(rid)
        outcome = classify_outcome(rec) if rec else "not run"
        present.add(outcome)
        product = first_structure(product_path(rec)) if rec else None
        formed = []
        if root is not None and product is not None and len(root.symbols) == len(product.symbols):
            try:
                formed, _broken = bond_change(root, product)
            except Exception:
                formed = []
        ang = math.pi / 2 - 2 * math.pi * i / n   # start at top, go clockwise
        x = 0.5 + radius * math.cos(ang)
        y = 0.52 + radius * math.sin(ang)
        de = fmt(rec.get("delta_e") if rec else None, 0)
        barrier = fmt(rec.get("ts_energy") if rec else None, 0)
        cap = [rid.split("_")[0], OUTCOME_SHORT[outcome]]
        energy = []
        if de:
            energy.append(f"ΔE {de}")
        if barrier:
            energy.append(f"‡ {barrier}")
        if energy:
            cap.append(" · ".join(energy))
        nodes.append({
            "id": rid,
            "pos": (x, y),
            "png": node_png(product, formed, size=(430, 360)) if product is not None else None,
            "caption": "\n".join(cap),
            "frame_color": OUTCOME_COLOR[outcome],
            "w": node_w,
        })
        edges.append({
            "src": "root",
            "dst": rid,
            "label": intended_reaction_label(rid, data_dir, root_syms),
            "color": OUTCOME_COLOR[outcome],
            "width": 1.6,
        })

    legend = outcome_legend(present)
    written = draw_network(
        nodes,
        edges,
        out_path,
        title=f"{reactant_name} — ReactIP outcome for each Zimmerman product channel",
        subtitle="each branch = one Zimmerman path from this reactant  ·  box colour = ReactIP's "
                 "best outcome across the search settings  ·  edge = intended bond change  ·  "
                 "ΔE and ‡ (barrier) in kcal/mol",
        figsize=(14, 14),
        node_w=node_w,
        colorbar=None,
        legend=legend,
        legend_loc="lower center",
        legend_anchor=(0.5, 0.012),
        legend_ncol=min(len(legend), 3),
        legend_style="swatch",
    )
    return written[0] if written else None


def write_report(
    path: Path,
    *,
    tier_rows: list[dict[str, str]],
    missing_rows: list[dict[str, str]],
    baseline_label: str,
    labels: list[str],
    baseline_metrics: dict[str, Any],
    run_metrics: dict[str, dict[str, Any]],
    union_counts: dict[str, int],
    baseline_records: list[dict[str, Any]],
    per_rows: list[dict[str, Any]],
    reactant_rows: list[dict[str, Any]],
    tables: dict[str, Path],
    network_figures: dict[str, Path],
) -> None:
    n_classified = len(tier_rows)
    n_outputs = len([r for r in per_rows if r["has_saved_output"]])
    b = baseline_metrics
    outcome_counts = Counter(classify_outcome(r) for r in baseline_records)
    no_path = b["n_errored"]
    force = b["error_kinds"].get("MLIP force-guard (|F| > threshold)", 0)
    energy = b["error_kinds"].get("MLIP energy-guard (|E| > threshold)", 0)
    timeout = b["error_kinds"].get("per-reaction timeout", 0)
    coord = no_path - force - energy - timeout

    top_reactants = sorted(
        reactant_rows,
        key=lambda r: (-r["union_correct_product"], -r["saved_output_reactions"], r["reactant_name"]),
    )
    strong = [r for r in reactant_rows if r["union_correct_product"]]
    none = [r for r in reactant_rows if not r["union_correct_product"] and r["saved_output_reactions"]]

    run_display = {"v1": "default", "v2": "relaxed guards A", "v3": "relaxed guards B"}
    disp = lambda l: run_display.get(l, l)

    run_rows = [["search setting", "path found", "correct product", "TS located", "verified TS", "correct + TS"]]
    for label in labels:
        m = run_metrics[label]
        run_rows.append([
            disp(label),
            pct(m["n_completed"], n_outputs),
            pct(m["n_correct_product"], n_outputs),
            pct(m["n_has_ts"], n_outputs),
            pct(m["n_saddle"], n_outputs),
            pct(m["n_correct_with_ts"], n_outputs),
        ])
    run_rows.append([
        "**best of all three**",
        pct(union_counts["path_found"], n_outputs),
        pct(union_counts["correct_product"], n_outputs),
        pct(union_counts["ts_located"], n_outputs),
        pct(union_counts["verified_ts"], n_outputs),
        pct(union_counts["correct_product_and_verified_ts"], n_outputs),
    ])

    # Table 2 / Figure 2 share the best-of-settings outcome per reaction, grouped
    # into the three reader-facing groups with the two failure modes merged.
    best_outcomes = [r["best_outcome"] for r in per_rows if r["has_saved_output"]]
    best_counts = Counter(best_outcomes)
    n_ood = best_counts.get(OUT_OOD, 0)
    n_failed = best_counts.get(OUT_COORD, 0) + best_counts.get(OUT_BUDGET, 0)
    outcome_rows = [["group", "outcome", "count", "fraction"]]
    for g in GROUP_ORDER:
        cats = [c for c in OUTCOME_ORDER if OUTCOME_GROUP.get(c) == g and best_counts.get(c)]
        merged: dict[str, int] = {}
        for c in cats:
            merged[OUTCOME_LABEL[c]] = merged.get(OUTCOME_LABEL[c], 0) + best_counts[c]
        sub = sum(merged.values())
        first = True
        for lbl, cnt in merged.items():
            outcome_rows.append([
                f"**{g}** ({sub}/{n_outputs})" if first else "",
                lbl, str(cnt), pct(cnt, n_outputs),
            ])
            first = False

    reactant_table = [["reactant system", "paths", "correct product", "correct + verified TS"]]
    for r in sorted(reactant_rows, key=lambda x: (-x["saved_output_reactions"], x["reactant_name"])):
        reactant_table.append([
            r["reactant_name"],
            str(r["saved_output_reactions"]),
            str(r["union_correct_product"]),
            str(r["union_correct_product_and_verified_ts"]),
        ])

    text: list[str] = []
    a = text.append
    a("# ReactIP SE-GSM Tier A industrial-reactant analysis\n")
    a("This report analyzes the Tier A reaction classes from "
      "`../growth_string_method/gsm_reaction_dataset/INDUSTRIAL_REACTIONS.md` "
      "using saved ReactIP Zimmerman benchmark outputs under `runs/zimmerman_benchmark_v*/`. "
      "No new SE-GSM, MLIP, or DFT calculation is run.\n")

    a("## Inputs and chemistry assumptions\n")
    a(f"- Unit of comparison: one Zimmerman reaction path, then grouped by reactant system. "
      f"The industrial classification contains {n_classified} Tier A rows; {n_outputs} have "
      "saved ReactIP-domain outputs in the benchmark runs.\n")
    a("- **Search settings.** Each reaction was run with three SE-GSM settings that differ only "
      "in how far the MLIP is pushed before its safety guards stop the search: a **default** run "
      "(force/energy guards at the standard thresholds) and two **relaxed** runs (progressively "
      "higher force- and energy-guard thresholds and larger string steps). \"Best of the "
      "settings\" counts a reaction if *any* of the three reached the milestone in question; "
      "the relaxed runs trade stricter energetics for reaching more geometries.\n")
    if missing_rows:
        missing = ", ".join(r["id"] for r in missing_rows)
        a(f"- Excluded from output metrics: {missing}. It is classified Tier A but is damaged "
          "or out of the ReactIP-domain benchmark and has no saved run output.\n")
    a("- Structure comparison uses the benchmark bond-graph fields already saved in each "
      "`benchmark_record.json`; network figures depict saved XYZ structures with bonds inferred "
      "from covalent radii. These are neutral, gas-phase, simplified model substrates, not full "
      "plant recipes or catalyst/solvent models.\n")
    a("- The primary success metric is the intended product connectivity. A verified TS is a "
      "stricter secondary criterion; barrier values are MLIP screening numbers in kcal/mol.\n")

    a("## Bottom line\n")
    a(f"With ReactIP's **default search settings**, SE-GSM finds a connected reactant→product "
      f"path for **{pct(b['n_completed'], n_outputs)}** of the Tier A reactions and reaches the "
      f"intended product for **{pct(b['n_correct_product'], n_outputs)}**. A verified first-order "
      f"saddle (true TS) is obtained for **{pct(b['n_saddle'], n_outputs)}**, and the strict "
      f"correct-product-plus-verified-TS endpoint for **{pct(b['n_correct_with_ts'], n_outputs)}**.\n")
    a(f"Taking the **best of the three search settings**, path coverage rises to "
      f"**{pct(union_counts['path_found'], n_outputs)}** and intended-product recovery to "
      f"**{pct(union_counts['correct_product'], n_outputs)}**. The strict correct-product-plus-TS "
      f"count stays at **{pct(union_counts['correct_product_and_verified_ts'], n_outputs)}**, so "
      "the relaxed settings mainly recover extra product paths and saddles on alternate channels "
      "rather than more fully verified intended Tier A reactions.\n")
    if strong:
        a("Reactant systems with at least one intended Tier A product recovered are "
          + ", ".join(r["reactant_name"] for r in top_reactants if r["union_correct_product"])
          + ".\n")
    if none:
        a("Reactant systems with no intended product recovered in any setting are "
          + ", ".join(r["reactant_name"] for r in none)
          + "; those are the clearest Tier A gaps for this benchmark set.\n")

    a("## Table 1. Recovery by search setting\n")
    a(md_table(run_rows) + "\n")

    a("## Table 2. Best-of-settings outcome for each Tier A reaction\n")
    a(md_table(outcome_rows) + "\n")
    a(f"Of the {n_ood + n_failed} reactions with no recovered product, {n_ood} stopped because a "
      "geometry left the MLIP's training range (its out-of-domain guard) and "
      f"{n_failed} failed numerically or ran out of time.\n")

    a("## Table 3. Reactant-system coverage (best of settings)\n")
    a(md_table(reactant_table) + "\n")

    a("## Figures\n")
    a("![Tier A ladder](figures/tier_a_ladder.png)\n")
    a("**Figure 1. How far the search gets.** Five increasingly strict milestones, from returning "
      "any reactant→product path to returning the correct product with a verified transition "
      "state. Grey bars are ReactIP's default settings; green bars count a reaction if any of the "
      "three settings reached that milestone.\n")
    a("![Tier A outcomes](figures/tier_a_outcomes.png)\n")
    a("**Figure 2. What ReactIP produced**, one mutually-exclusive outcome per reaction (best of "
      "the settings), rolled into three groups: the target reaction was recovered (green), a "
      "different or null product formed (orange), or the search did not finish (slate — the "
      "geometry left the MLIP's range, or the search failed).\n")
    a("![Tier A reactant coverage](figures/tier_a_reactant_coverage.png)\n")
    a("**Figure 3. Recovery by reactant system.** For each starting reactant: the total number of "
      "Zimmerman product channels (grey), how many reached the correct product (green), and how "
      "many of those also have a verified transition state (dark green).\n")

    if network_figures:
        a("## Reactant-centered network figures\n")
        a("Each figure places the reactant at the centre; every branch is one Zimmerman product "
          "channel from that reactant. The edge lists the intended bond change, and the box colour "
          "shows ReactIP's best outcome for that channel across the search settings (colour key at "
          "the bottom of each figure).\n")
        for reactant, fig in sorted(network_figures.items()):
            rel = fig.relative_to(path.parent)
            a(f"- {reactant}: [{rel}]({rel})\n")

    a("## CSV tables\n")
    for name, table in tables.items():
        rel = table.relative_to(path.parent)
        a(f"- `{name}`: `{rel}`\n")

    a("## Caveats\n")
    a("- A path that reaches the correct product without a verified TS is useful product "
      "recovery, not a complete transition-state characterization.\n")
    a("- A saddle found on a different product channel is real method output, but it is not "
      "counted as recovery of the intended industrial Tier A path.\n")
    a("- Bond perception in the network figures is distance based. Exploded or high-strain "
      "partial products from failed runs can be drawn, but should be interpreted as diagnostic "
      "outputs rather than chemically stable products.\n")

    path.write_text("\n".join(text).replace("\n\n\n", "\n\n"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--industrial-csv",
        type=Path,
        default=ROOT.parent / "growth_string_method" / "gsm_reaction_dataset" / "industrial_reactions.csv",
    )
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT.parent / "growth_string_method" / "gsm_reaction_dataset",
    )
    ap.add_argument(
        "--run",
        action="append",
        default=None,
        help="run_dir:label, repeatable. The first run is the baseline.",
    )
    ap.add_argument("--report-dir", type=Path, default=ROOT / "runs" / "zimmerman_tier_a_report")
    args = ap.parse_args()

    run_args = args.run or [
        "runs/zimmerman_benchmark_v1:v1",
        "runs/zimmerman_benchmark_v2:v2",
        "runs/zimmerman_benchmark_v3:v3",
    ]
    run_specs = parse_run_specs(run_args)
    labels = [label for label, _ in run_specs]
    run_dirs = {label: path for label, path in run_specs}
    records_by_run = {label: {r["id"]: r for r in load_records(path)} for label, path in run_specs}

    industrial_rows = load_industrial_rows(args.industrial_csv)
    tier_rows = [r for r in industrial_rows if r.get("tier") == "A"]
    tier_ids = [r["id"] for r in tier_rows]
    output_ids = [rid for rid in tier_ids if any(rid in by_id for by_id in records_by_run.values())]
    missing_rows = [r for r in tier_rows if r["id"] not in output_ids]

    baseline_label = labels[0]
    baseline_records = [records_by_run[baseline_label][rid] for rid in output_ids if rid in records_by_run[baseline_label]]
    baseline_metrics = compute_metrics(baseline_records)
    run_metrics = {
        label: compute_metrics([records_by_run[label][rid] for rid in output_ids if rid in records_by_run[label]])
        for label in labels
    }
    union_counts = {
        "path_found": 0,
        "correct_product": 0,
        "ts_located": 0,
        "verified_ts": 0,
        "correct_product_and_verified_ts": 0,
    }
    for rid in output_ids:
        flags = union_flags(rid, records_by_run)
        for key in union_counts:
            union_counts[key] += int(flags[key])

    args.report_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = args.report_dir / "tables"
    figures_dir = args.report_dir / "figures"

    per_rows = make_per_reaction_rows(tier_rows, labels, records_by_run, run_dirs)
    reactant_rows = make_reactant_rows(per_rows, baseline_label, records_by_run)

    best_by_id = {rid: best_record_for(rid, records_by_run, run_dirs) for rid in output_ids}
    grouped_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_rows:
        grouped_source[row["reactant_name"]].append(row)

    network_figures: dict[str, Path] = {}
    for reactant, rows in grouped_source.items():
        fig = plot_reactant_network(
            reactant_name=reactant,
            rows=rows,
            best_by_id=best_by_id,
            data_dir=args.data_dir,
            out_path=figures_dir / f"network_{slug(reactant)}.png",
        )
        if fig is not None:
            network_figures[reactant] = fig

    # Backfill network paths in the reactant summary table.
    for row in reactant_rows:
        fig = network_figures.get(row["reactant_name"])
        if fig is not None:
            row["network_figure"] = str(fig.relative_to(args.report_dir))

    best_outcomes = [classify_outcome(best_by_id[rid]) for rid in output_ids if best_by_id.get(rid)]
    plot_ladder(figures_dir / "tier_a_ladder.png", baseline_metrics, union_counts, len(output_ids))
    plot_outcomes(figures_dir / "tier_a_outcomes.png", best_outcomes)
    plot_reactant_coverage(figures_dir / "tier_a_reactant_coverage.png", reactant_rows)

    summary_rows = []
    summary_rows.append({"metric": "Tier A rows in industrial classification", "value": len(tier_rows), "denominator": ""})
    summary_rows.append({"metric": "Tier A rows with saved ReactIP outputs", "value": len(output_ids), "denominator": len(tier_rows)})
    for label, m in run_metrics.items():
        summary_rows.extend([
            {"metric": f"{label}: path found", "value": m["n_completed"], "denominator": len(output_ids)},
            {"metric": f"{label}: correct product", "value": m["n_correct_product"], "denominator": len(output_ids)},
            {"metric": f"{label}: TS located", "value": m["n_has_ts"], "denominator": len(output_ids)},
            {"metric": f"{label}: verified TS", "value": m["n_saddle"], "denominator": len(output_ids)},
            {"metric": f"{label}: correct product and verified TS", "value": m["n_correct_with_ts"], "denominator": len(output_ids)},
        ])
    for key, val in union_counts.items():
        summary_rows.append({"metric": f"union: {key}", "value": val, "denominator": len(output_ids)})

    tables = {
        "summary_metrics": tables_dir / "summary_metrics.csv",
        "per_reaction": tables_dir / "per_reaction_tier_a.csv",
        "reactant_summary": tables_dir / "reactant_summary_tier_a.csv",
    }
    csv_write(tables["summary_metrics"], summary_rows, ["metric", "value", "denominator"])
    per_fields = [
        "reaction_id",
        "si_index",
        "reactant_name",
        "formula",
        "dataset_status",
        "reactip_domain",
        "tier",
        "industrial_reaction_class",
        "industrial_process_or_product",
        "highlight",
        "has_saved_output",
        "union_path_found",
        "union_correct_product",
        "union_ts_located",
        "union_verified_ts",
        "union_correct_product_and_verified_ts",
        "best_run",
        "best_outcome",
        "best_barrier_mlip_kcal_mol",
        "best_reaction_energy_mlip_kcal_mol",
        "best_ts_rmsd_heavy_A",
        "best_wall_time_s",
        "best_case_dir",
    ]
    for label in labels:
        per_fields.extend([f"{label}_outcome", f"{label}_barrier_kcal_mol", f"{label}_delta_e_kcal_mol"])
    csv_write(tables["per_reaction"], per_rows, per_fields)
    csv_write(
        tables["reactant_summary"],
        reactant_rows,
        [
            "reactant_name",
            "classified_tier_a_reactions",
            "saved_output_reactions",
            "industrial_reaction_class",
            "baseline_path_found",
            "baseline_correct_product",
            "baseline_verified_ts",
            "baseline_correct_product_and_verified_ts",
            "union_path_found",
            "union_correct_product",
            "union_verified_ts",
            "union_correct_product_and_verified_ts",
            "network_figure",
        ],
    )

    write_report(
        args.report_dir / "REPORT.md",
        tier_rows=tier_rows,
        missing_rows=missing_rows,
        baseline_label=baseline_label,
        labels=labels,
        baseline_metrics=baseline_metrics,
        run_metrics=run_metrics,
        union_counts=union_counts,
        baseline_records=baseline_records,
        per_rows=per_rows,
        reactant_rows=reactant_rows,
        tables=tables,
        network_figures=network_figures,
    )

    print(f"Tier A rows: {len(tier_rows)}")
    print(f"Saved outputs: {len(output_ids)}")
    print(f"Report: {args.report_dir / 'REPORT.md'}")
    print(f"Figures: {figures_dir}")
    print(f"Tables: {tables_dir}")


if __name__ == "__main__":
    main()
