"""Build a self-contained, editable Jupyter notebook that reproduces every figure
in ``reports/zimmerman_benchmark/figures/``.

Design: the data/metric layer (record loading, outcome classification, metrics)
is *imported* from ``analyze_zimmerman_benchmark`` so the numbers stay correct and
in one place; the *plotting* code for each figure is inlined into its own cell
(pulled verbatim via ``inspect.getsource``) so each figure is editable and
reproduces exactly. Presentation constants (colours, rcParams, outcome order)
are defined in the setup cell so they are easy to tweak.

Run from the repo root with an env that has the analyzer's deps (matplotlib):
    python scripts/build_figures_notebook.py
Writes reports/zimmerman_benchmark/figures_notebook.ipynb
"""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

import analyze_zimmerman_benchmark as az  # noqa: E402

OUT = REPO / "reports" / "zimmerman_benchmark" / "figures_notebook.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def src(fn) -> str:
    """Verbatim source of a figure function (the editable plotting code)."""
    return inspect.getsource(fn).rstrip("\n")


# --------------------------------------------------------------------------- #
cells: list[dict] = []

cells.append(md(r"""
# Zimmerman benchmark — figure notebook

Reproduces every figure in `reports/zimmerman_benchmark/figures/`, **exactly as published**, and lets you edit each one.

**How it is organised**
- The **data & metric layer** (loading the per-reaction records, classifying outcomes, computing the summary statistics) is *imported* from `scripts/analyze_zimmerman_benchmark.py` — one source of truth, so the numbers cannot drift.
- The **plotting code for each figure lives in its own cell** (a normal `def …`). Edit the body, re-run the cell, and the PNG/PDF is rewritten and shown inline.
- **Presentation constants** (colours, fonts, outcome order) are defined in the *Setup* cell — tweak them once and re-run the figures.

**To run:** start Jupyter in (or above) the repo; the setup cell locates the repo automatically. Requires the `reactip` env (matplotlib, numpy). No GPU/DFT needed — figures are built from saved outputs in `runs/`.
"""))

# ---- setup cell --------------------------------------------------------------
cells.append(md("## Setup — imports, paths, and editable style constants"))
cells.append(code('''
%matplotlib inline
import sys, json, math, statistics
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from IPython.display import Image, display

# --- locate the repo root (works whether the kernel starts at the repo root
#     or inside reports/zimmerman_benchmark/) ---
REPO = Path.cwd().resolve()
while not (REPO / "runs" / "zimmerman_benchmark").exists() and REPO != REPO.parent:
    REPO = REPO.parent
assert (REPO / "runs" / "zimmerman_benchmark").exists(), f"repo root not found from {Path.cwd()}"
sys.path.insert(0, str(REPO / "scripts"))

RUN_DIR  = REPO / "runs" / "zimmerman_benchmark"
FIG      = REPO / "reports" / "zimmerman_benchmark" / "figures"
DFT_JSON = REPO / "runs" / "zimmerman_dft" / "dft_energies.json"
FIG.mkdir(parents=True, exist_ok=True)

# --- data & metric layer (imported: single source of truth for the numbers) ---
from analyze_zimmerman_benchmark import (
    load_records, compute_metrics, family_of, _finite, _load_viz, _load_dft_node_profile,
    classify_outcome, classify_error, _completed, _productive, _correct_product,
    OUT_CORRECT_TS, OUT_CORRECT, OUT_DIFF, OUT_NOREACT, OUT_OOD, OUT_COORD, OUT_BUDGET,
)

# --- presentation constants (EDIT THESE to restyle every figure) ---
plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight",
})
SUCCESS_GREEN, MID_BLUE, ACCENT_RED, NEUTRAL = "#2a7f46", "#4c72b0", "#c44e52", "#b0b7c0"
OUTCOME_ORDER = [OUT_CORRECT_TS, OUT_CORRECT, OUT_DIFF, OUT_NOREACT, OUT_OOD, OUT_COORD, OUT_BUDGET]
OUTCOME_COLOR = {
    OUT_CORRECT_TS: "#1b5e34", OUT_CORRECT: "#5aa86f", OUT_DIFF: "#e1a740",
    OUT_NOREACT: "#dd8452", OUT_OOD: "#4c72b0", OUT_COORD: "#9aa0a6", OUT_BUDGET: "#cfd2d6",
}
GRP_RECOVERED  = "Target reaction recovered"
GRP_OTHER      = "Other reaction path"
GRP_INCOMPLETE = "Search did not complete"
OUTCOME_GROUP = {
    OUT_CORRECT_TS: GRP_RECOVERED, OUT_CORRECT: GRP_RECOVERED,
    OUT_DIFF: GRP_OTHER, OUT_NOREACT: GRP_OTHER,
    OUT_OOD: GRP_INCOMPLETE, OUT_COORD: GRP_INCOMPLETE, OUT_BUDGET: GRP_INCOMPLETE,
}
GROUP_ORDER = [GRP_RECOVERED, GRP_OTHER, GRP_INCOMPLETE]
GROUP_COLOR = {GRP_RECOVERED: "#1b5e34", GRP_OTHER: "#dd8452", GRP_INCOMPLETE: "#5a6470"}
print("repo:", REPO)
'''))

# ---- data cell ---------------------------------------------------------------
cells.append(md("## Load the benchmark data and pick the worked-example showcase\nMirrors `main()` in the analyzer. `records` (per reaction), `m` (summary metrics) and `showcase` feed every figure below."))
cells.append(code('''
records = load_records(RUN_DIR)
m = compute_metrics(records)

# showcase = most faithful correct pathway carrying a verified saddle (lowest TS-RMSD)
_cand = [(r, _finite(r.get("ts_rmsd_heavy_angstrom"))) for r in records
         if _correct_product(r) and r.get("ts_is_first_order_saddle") is True]
_cand = [(r, v) for r, v in _cand if v is not None]
showcase = None
if _cand:
    _rec, _ = min(_cand, key=lambda t: t[1])
    _sj = RUN_DIR / _rec["id"] / "summary.json"
    if _sj.exists():
        showcase = {"id": _rec["id"], "record": _rec,
                    "summary": json.loads(_sj.read_text()), "case_dir": RUN_DIR / _rec["id"]}
print(f"{len(records)} reactions | correct product {m['n_correct_product']} | verified saddle {m['n_saddle']}")
print("showcase:", showcase["id"] if showcase else "none")
'''))

# ---- one cell per figure -----------------------------------------------------
FIGS = [
    ("Figure 1 — success ladder (`funnel.png`)",
     "How far each search got: reaction path found → correct product → TS verified (each a subset).",
     src(az.fig_funnel),
     "fig_funnel(m, FIG / 'funnel.png')\ndisplay(Image(str(FIG / 'funnel.png')))"),
    ("Figure 2 — outcome breakdown (`outcomes.png`)",
     "One mutually-exclusive outcome per search, grouped into recovered / other / incomplete.",
     src(az.fig_outcomes),
     "fig_outcomes(records, FIG / 'outcomes.png')\ndisplay(Image(str(FIG / 'outcomes.png')))"),
    ("Figure 3 — worked example (`worked_example.png`)",
     "Reaction-coordinate energy diagram (ReactIP vs wB97X-3c) for the showcase reaction.",
     src(az.fig_worked_example),
     ("if showcase:\n"
      "    _z = showcase['id'].split('_')[0]\n"
      "    _dft = _load_dft_node_profile(RUN_DIR.parent / f'zimmerman_dft_profile_{_z.lower()}',\n"
      "                                  len(showcase['summary'].get('energies') or []))\n"
      "    fig_worked_example(showcase['case_dir'], showcase['summary'], FIG / 'worked_example.png',\n"
      "                       title='', dft_profile=_dft)\n"
      "    display(Image(str(FIG / 'worked_example.png')))\n"
      "else:\n"
      "    print('no showcase available')")),
    ("Figure 3b — recovered-pathway gallery (`profiles_gallery.png`)",
     "Energy profile of every recovered reaction, sorted by barrier — shows the diversity behind the worked example.",
     src(az.fig_profiles_gallery),
     "fig_profiles_gallery(records, RUN_DIR, FIG / 'profiles_gallery.png')\ndisplay(Image(str(FIG / 'profiles_gallery.png')))"),
    ("Figure 4 — transition-state accuracy (`ts_rmsd.png`)",
     "Per-reaction heavy-atom RMSD of the MLIP TS from the DFT reference, sorted; showcase highlighted.",
     src(az.fig_rmsd_hist),
     "fig_rmsd_hist(records, m, FIG / 'ts_rmsd.png', showcase_id=showcase['id'] if showcase else None)\ndisplay(Image(str(FIG / 'ts_rmsd.png')))"),
    ("Figure 5 — energetic validation vs wB97X-3c (`dft_parity.png`)",
     "MLIP vs wB97X-3c barrier and reaction energy on identical geometries. Needs `runs/zimmerman_dft/dft_energies.json`.",
     src(az.fig_parity),
     ("if DFT_JSON.exists():\n"
      "    dft_stats = fig_parity(DFT_JSON, FIG / 'dft_parity.png')\n"
      "    print(dft_stats)\n"
      "    display(Image(str(FIG / 'dft_parity.png')))\n"
      "else:\n"
      "    print('no dft_energies.json — run scripts/dft_validate_zimmerman.py collect first')")),
    ("Figure 6 — recovery by reactant (`family.png`)",
     "Reactions in the test set / correct product / …with a verified TS, grouped by reactant system.",
     src(az.fig_family),
     "fig_family(records, FIG / 'family.png')\ndisplay(Image(str(FIG / 'family.png')))"),
    ("Figure 7 — barrier landscape (descriptive) (`barrier_deltae.png`)",
     "Spread of MLIP barriers and barrier-vs-ΔE (Bell–Evans–Polanyi). Accuracy is quantified in Fig. 5.",
     src(az.fig_barrier_deltae),
     "fig_barrier_deltae(m, records, FIG / 'barrier_deltae.png')\ndisplay(Image(str(FIG / 'barrier_deltae.png')))"),
]
for title, blurb, fn_src, call in FIGS:
    cells.append(md(f"## {title}\n{blurb}\n\n*Edit the function body below and re-run the cell to restyle.*"))
    cells.append(code(fn_src + "\n\n# ---- render ----\n" + call))

# ---- recall_union (multi-setting ensemble; inlined, self-contained) ----------
cells.append(md(
    "## Figure — ensemble recall (`recall_union.png`)\n"
    "Per-setting vs. combined (union) transition-state recall across the saved benchmark "
    "settings. Self-contained (not from the analyzer); needs the `_v2`/`_v3` run dirs — "
    "skips gracefully if absent."))
cells.append(code('''
RUN_SETTINGS = {
    "baseline":        REPO / "runs" / "zimmerman_benchmark",
    "gentler-growth":  REPO / "runs" / "zimmerman_benchmark_v2",
    "relaxed-filters": REPO / "runs" / "zimmerman_benchmark_v3",
}
runs = {lab: {r["id"]: r for r in load_records(p)} for lab, p in RUN_SETTINGS.items() if p.exists()}
labels = list(runs)
if len(labels) < 2:
    print("need >=2 run settings for the ensemble figure; found:", labels)
else:
    ids = sorted(set().union(*[set(runs[l]) for l in labels]))
    has_ts = lambda r: bool(r and r.get("has_ts"))
    saddle = lambda r: bool(r and r.get("ts_is_first_order_saddle") is True)
    cats = labels + ["UNION"]
    ts_vals  = [sum(has_ts(runs[l].get(i)) for i in ids) for l in labels] + \\
               [sum(any(has_ts(runs[l].get(i)) for l in labels) for i in ids)]
    sad_vals = [sum(saddle(runs[l].get(i)) for i in ids) for l in labels] + \\
               [sum(any(saddle(runs[l].get(i)) for l in labels) for i in ids)]
    x = np.arange(len(cats))
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.bar(x - 0.2, ts_vals, 0.4, label="transition state located", color="#4c72b0")
    ax.bar(x + 0.2, sad_vals, 0.4, label="first-order saddle confirmed", color="#2a7f46")
    for xi, (t, s) in enumerate(zip(ts_vals, sad_vals)):
        ax.text(xi - 0.2, t + 0.4, str(t), ha="center", fontsize=10)
        ax.text(xi + 0.2, s + 0.4, str(s), ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=10)
    ax.set_ylabel("number of reactions"); ax.set_ylim(0, max(ts_vals) * 1.18)
    ax.set_title("Per-configuration vs. combined (union) transition-state recall")
    ax.legend(); fig.tight_layout()
    fig.savefig(FIG / "recall_union.png", dpi=150); plt.close(fig)
    display(Image(str(FIG / "recall_union.png")))
'''))

for i, c in enumerate(cells):
    c["id"] = f"cell-{i:02d}"  # stable ids (avoids nbformat MissingIDField warning)

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3 (reactip)", "language": "python", "name": "reactip"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, indent=1))
print(f"wrote {OUT}  ({len(cells)} cells)")
