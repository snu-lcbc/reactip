#!/usr/bin/env python3
"""Backwards-compat shim. The canonical implementation now lives in
``reactip.reaction_network`` so the default reporting pipeline can import it.

Existing imports such as ``from scripts.reaction_network import draw_network``
or ``from reaction_network import load_search`` keep working via this re-export.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reactip.reaction_network import (  # noqa: E402,F401
    ROOT,
    DeltaEColor,
    bond_change,
    build_composite_network,
    build_multistep_network,
    build_onestep_network,
    candidate_structures,
    draw_network,
    load_search,
    node_png,
    root_structure,
    step_label,
    _FEASIBLE_COLOR,
    _ATTEMPTED_COLOR,
    _FORMED_COLOR,
    _ROOT_FRAME,
    _first_structure,
    _resolve_dir,
)
