"""Consistency tests for the shared defaults in reactip.defaults.

These guard against the historical drift where the CLI, the library API, and
the calculator each carried their own copy of the safety thresholds and the
eV->kcal/mol constant (23.0609 vs 23.060548).
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reactip import defaults


def test_ev_to_kcal_mol_matches_codata():
    # 1 eV = 23.060548 kcal/mol (CODATA); allow for small CODATA-revision drift.
    assert defaults.EV_TO_KCAL_MOL == pytest.approx(23.060548, abs=1e-5)


def test_validated_production_defaults():
    assert defaults.DEFAULT_MAX_FORCE == 500.0
    assert defaults.DEFAULT_MAX_ABS_ENERGY == 10000.0
    assert defaults.DEFAULT_NUM_NODES == 30
    assert defaults.DEFAULT_COORDINATE_TYPE == "DLC"


def test_research_cli_parser_uses_shared_defaults():
    import run_se_gsm as research_runner

    parser = research_runner.build_parser()
    ns = parser.parse_args(["--model", "dummy.zip", "--xyz", "dummy.xyz"])
    assert ns.num_nodes == defaults.DEFAULT_NUM_NODES
    assert ns.coord_type == defaults.DEFAULT_COORDINATE_TYPE
    assert ns.max_force == defaults.DEFAULT_MAX_FORCE
    assert ns.max_abs_energy == defaults.DEFAULT_MAX_ABS_ENERGY
    assert research_runner._EV_TO_KCAL_MOL == defaults.EV_TO_KCAL_MOL


def test_library_api_uses_shared_defaults():
    pygsm = pytest.importorskip("pyGSM", reason="pyGSM not importable")
    del pygsm
    import inspect

    from reactip import se_gsm

    sig = inspect.signature(se_gsm.run_se_gsm)
    assert sig.parameters["num_nodes"].default == defaults.DEFAULT_NUM_NODES
    assert sig.parameters["coordinate_type"].default == defaults.DEFAULT_COORDINATE_TYPE
    assert sig.parameters["max_force"].default == defaults.DEFAULT_MAX_FORCE
    assert sig.parameters["max_abs_energy"].default == defaults.DEFAULT_MAX_ABS_ENERGY

    lot_sig = inspect.signature(se_gsm.build_reactip_lot)
    assert lot_sig.parameters["max_force"].default == defaults.DEFAULT_MAX_FORCE
    assert lot_sig.parameters["max_abs_energy"].default == defaults.DEFAULT_MAX_ABS_ENERGY
