#!/usr/bin/env python3
"""Composite reaction network across several *independent* SE-GSM searches,
drawn with molecule *structures* as nodes (RDKit 2D depictions) and labelled
reaction arrows as edges — forward and retro searches, different reactants,
stitched into one hand-laid map.

Unlike ``plot_network_onestep.py`` / ``plot_network_multistep.py`` (one rooted
search each), this reads a small JSON *spec* that names the species (each a
molecule node, sourced from an XYZ or from a run's reactant/product frame) and
the reactions (each an edge, energies pulled from a run's
``candidate_search_summary.json``). Nothing is recomputed. The drawing logic
lives in ``reactip.reaction_network.build_composite_network``.

The styrene-dimer accident network is shipped as a built-in preset so it is
reproducible with one command:

    python scripts/plot_network_composite.py --preset styrene_dimers \
        --output figures/styrene_network.png

Or supply your own spec (paths in it resolve relative to --base-dir, default
the repo root):

    python scripts/plot_network_composite.py --spec my_network.json \
        --base-dir . --output figures/my_network.png

Spec schema (JSON): see ``reactip.reaction_network.build_composite_network`` and
``_species_node`` docstrings. Briefly::

    {
      "title": "...", "subtitle": "...", "title_loc": "left",
      "species": [
        {"id": "A", "caption": "...", "xyz": "path/to.xyz", "pos": [0.13, 0.5],
         "is_root": true, "w": 0.20},
        {"id": "B", "caption": "...", "run_dir": "runs/.../case",
         "candidate_id": "cand_0001", "which": "product",
         "highlight_bonds": [[0, 16], [1, 17]], "pos": [0.62, 0.73]}
      ],
      "reactions": [
        {"src": "A", "dst": "B", "name": "[2+2]", "feasible": true,
         "run_dir": "runs/.../case", "candidate_id": "cand_0001",
         "rad": -0.16, "label_t": 0.6},
        {"src": "A", "dst": "C", "name": "Diels-Alder", "feasible": false,
         "note": "(no clean converged path)", "rad": -0.13}
      ],
      "legend": [["#2C7FB8", "-", "feasible path"],
                 ["#DD8452", [0, [4, 3]], "attempted"]]
    }
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from reactip.reaction_network import (  # noqa: E402
    build_composite_network,
    _ATTEMPTED_COLOR,
    _FEASIBLE_COLOR,
    _FORMED_COLOR,
)


def _styrene_dimers_spec() -> dict:
    """Built-in styrene-dimer accident network (three independent searches under
    ``runs/neat_20260707``): 2 styrene <-> 1,2-diphenylcyclobutane ([2+2] and
    retro-[2+2]), the attempted Diels-Alder to the AH adduct, and the AH retro-DA
    back to styrene fragments. Paths are relative to the repo root."""
    NEAT = "runs/neat_20260707"
    STY = "examples/accident/styrene_dimers"
    S, DCB, AH, FR = "2styrene", "dcb12", "ah_dimer", "fragments"
    return {
        "title": "Styrene-dimer reaction network on the Halo8 MLIP",
        "subtitle": "molecule structures as nodes; energies in kcal mol\u207b\u00b9, "
                    "each edge an independent single-ended GSM search (reactant-referenced)",
        "title_loc": "left",
        "species": [
            {"id": S, "caption": "2 styrene (C\u2088H\u2088 \u00d72)", "is_root": True,
             "w": 0.205, "xyz": f"{STY}/two_styrene.xyz", "pos": [0.13, 0.51]},
            {"id": DCB, "caption": "1,2-diphenylcyclobutane", "w": 0.185,
             "run_dir": f"{NEAT}/styrene_dimer_forward", "candidate_id": "cand_0001",
             "which": "product", "frame_color": _FORMED_COLOR,
             "highlight_bonds": [[0, 16], [1, 17]], "pos": [0.62, 0.73]},
            {"id": AH, "caption": "AH dimer (Diels\u2013Alder adduct)", "w": 0.185,
             "run_dir": f"{NEAT}/AH_retro", "candidate_id": "cand_0001",
             "which": "reactant", "pos": [0.62, 0.19]},
            {"id": FR, "caption": "styrene fragments", "w": 0.175,
             "run_dir": f"{NEAT}/AH_retro", "candidate_id": "cand_0001",
             "which": "product", "pos": [0.90, 0.19]},
        ],
        "reactions": [
            {"src": S, "dst": DCB, "name": "[2+2]", "feasible": True,
             "run_dir": f"{NEAT}/styrene_dimer_forward", "candidate_id": "cand_0001",
             "rad": -0.16, "label_t": 0.60},
            {"src": DCB, "dst": S, "name": "retro-[2+2]", "feasible": True,
             "run_dir": f"{NEAT}/dcb12_retro", "candidate_id": "cand_0001",
             "rad": -0.16, "label_t": 0.66},
            {"src": S, "dst": AH, "name": "Diels\u2013Alder", "feasible": False,
             "note": "(no clean converged path)", "rad": -0.13, "label_t": 0.5,
             "label_off": 0.02},
            {"src": AH, "dst": FR, "name": "retro-DA", "feasible": True,
             "run_dir": f"{NEAT}/AH_retro", "candidate_id": "cand_0001",
             "rad": 0.0, "label_t": 0.5, "label_off": 0.16},
        ],
        "legend": [
            [_FEASIBLE_COLOR, "-", "feasible path (TS located / product ranked)"],
            [_ATTEMPTED_COLOR, [0, [4, 3]], "attempted \u2014 no clean converged path"],
        ],
    }


PRESETS = {"styrene_dimers": _styrene_dimers_spec}


def _normalize_legend(spec: dict) -> None:
    """JSON can't hold tuples; coerce legend entries to (color, linestyle, label)
    and dashed linestyles from ``[offset, [on, off]]`` lists to tuples."""
    leg = spec.get("legend")
    if not leg:
        return
    fixed = []
    for entry in leg:
        color, ls, label = entry
        if isinstance(ls, list):
            ls = (ls[0], tuple(ls[1])) if len(ls) == 2 and isinstance(ls[1], list) else tuple(ls)
        fixed.append((color, ls, label))
    spec["legend"] = fixed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--preset", choices=sorted(PRESETS), help="built-in network spec")
    src.add_argument("--spec", help="path to a network spec JSON")
    ap.add_argument("--base-dir", default=str(REPO_ROOT),
                    help="resolve relative xyz/run_dir paths against this (default: repo root)")
    ap.add_argument("--output", default=None, help="output PNG (default: figures/network_composite.png)")
    ap.add_argument("--figsize", default="13.0,8.0", help="W,H inches (default 13.0,8.0)")
    args = ap.parse_args()

    if args.preset:
        spec = PRESETS[args.preset]()
    else:
        spec = json.loads(Path(args.spec).read_text())
    _normalize_legend(spec)

    out = args.output or "figures/network_composite.png"
    w, h = (float(v) for v in args.figsize.split(","))
    written = build_composite_network(spec, out, base_dir=args.base_dir, figsize=(w, h))
    print("wrote:", ", ".join(str(p) for p in written))


if __name__ == "__main__":
    main()
