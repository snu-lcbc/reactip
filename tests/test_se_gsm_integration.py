from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
from ase import units as ase_units

REACTIP_ROOT = Path(__file__).resolve().parents[1]   # reactip/ project dir
NEQUIP_ROOT  = REACTIP_ROOT.parent                    # nequip repo root
sys.path.insert(0, str(REACTIP_ROOT))
sys.path.insert(0, str(NEQUIP_ROOT / "se-gsm" / "pyGSM"))

from pyGSM.utilities import units as pygsm_units

from reactip import ReactIPCalculator
from reactip.se_gsm import build_reactip_lot, run_se_gsm

MODEL_PATH_ENV = os.environ.get("REACTIP_TEST_MODEL")
pytestmark = pytest.mark.skipif(
    not MODEL_PATH_ENV,
    reason="Set REACTIP_TEST_MODEL to run model-backed ReactIP integration tests.",
)
MODEL_PATH = Path(MODEL_PATH_ENV) if MODEL_PATH_ENV else None

CH4_GEOM = [
    ["C", 0.000000, 0.000000, 0.000000],
    ["H", 0.629118, 0.629118, 0.629118],
    ["H", -0.629118, -0.629118, 0.629118],
    ["H", -0.629118, 0.629118, -0.629118],
    ["H", 0.629118, -0.629118, -0.629118],
]

CH4_XYZ = """\
5
methane
C 0.000000 0.000000 0.000000
H 0.629118 0.629118 0.629118
H -0.629118 -0.629118 0.629118
H -0.629118 0.629118 -0.629118
H 0.629118 -0.629118 -0.629118
"""


@pytest.fixture(scope="session")
def calculator():
    return ReactIPCalculator(str(MODEL_PATH), device="cpu")


@pytest.fixture()
def ch4_xyz_file(tmp_path: Path) -> Path:
    path = tmp_path / "methane.xyz"
    path.write_text(CH4_XYZ)
    return path


def test_reactip_lot_matches_calculator_units(calculator):
    lot = build_reactip_lot(geom=CH4_GEOM, calculator=calculator, device="cpu")

    result = calculator.calculate_xyz(
        """\
5
Properties=species:S:1:pos:R:3
C 0.000000 0.000000 0.000000
H 0.629118 0.629118 0.629118
H -0.629118 -0.629118 0.629118
H -0.629118 0.629118 -0.629118
H 0.629118 -0.629118 -0.629118
"""
    )

    energy = lot.get_energy(lot.currentCoords, multiplicity=1, state=0)
    gradient = lot.get_gradient(lot.currentCoords, multiplicity=1, state=0)

    expected_energy = result["energy"] / ase_units.Ha * pygsm_units.KCAL_MOL_PER_AU
    expected_gradient = -result["forces"] / ase_units.Ha

    assert np.isclose(energy, expected_energy)
    assert np.max(np.abs(gradient - expected_gradient)) < 1e-6


def test_run_se_gsm_reports_no_ts_for_monotonic_control(
    calculator,
    ch4_xyz_file: Path,
    monkeypatch,
    tmp_path: Path,
):
    monkeypatch.chdir(tmp_path)

    result = run_se_gsm(
        calculator=calculator,
        xyz_file=str(ch4_xyz_file),
        driving_coords=[("BREAK", 1, 2)],
        device="cpu",
        optimizer="lbfgs",
        num_nodes=3,
        max_gsm_iters=1,
        max_opt_steps=1,
        reactant_geom_fixed=True,
        ID=11,
    )

    assert result["status"] == "converged_no_ts"
    assert result["has_ts"] is False
    assert result["ts_node"] is None
    assert result["ts_energy"] is None
    assert result["npeaks"] == 0


def test_run_se_gsm_supports_prebuilt_lot(
    calculator,
    ch4_xyz_file: Path,
    monkeypatch,
    tmp_path: Path,
):
    monkeypatch.chdir(tmp_path)
    lot = build_reactip_lot(geom=CH4_GEOM, calculator=calculator, device="cpu")

    result = run_se_gsm(
        lot=lot,
        xyz_file=str(ch4_xyz_file),
        driving_coords=[("BREAK", 1, 2)],
        optimizer="lbfgs",
        num_nodes=3,
        max_gsm_iters=1,
        max_opt_steps=1,
        reactant_geom_fixed=True,
        ID=12,
    )

    assert result["status"].endswith("_no_ts")
    assert result["has_ts"] is False


def test_unsupported_state_fails_fast(calculator):
    with pytest.raises(NotImplementedError):
        build_reactip_lot(
            geom=CH4_GEOM,
            calculator=calculator,
            multiplicity=3,
        )


def test_run_se_gsm_model_path_smoke_diels_alder(monkeypatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)

    xyz_file = NEQUIP_ROOT / "se-gsm" / "molecularGSM" / "TEST" / "dielsAlder" / "qchem" / "se-gsm" / "scratch" / "initial0001.xyz"
    isomers = NEQUIP_ROOT / "se-gsm" / "molecularGSM" / "TEST" / "dielsAlder" / "qchem" / "se-gsm" / "ISOMERS0001"

    result = run_se_gsm(
        model_path=str(MODEL_PATH),
        xyz_file=str(xyz_file),
        driving_coords=str(isomers),
        device="cpu",
        optimizer="lbfgs",
        num_nodes=4,
        max_gsm_iters=1,
        max_opt_steps=1,
        reactant_geom_fixed=True,
        ID=13,
    )

    assert result["status"] in {
        "converged_no_ts",
        "converged_ts",
        "ran_out_no_ts",
        "ran_out_with_ts_candidate",
        "completed_no_ts",
        "completed_with_ts_candidate",
    }
    assert len(result["energies"]) >= 2
