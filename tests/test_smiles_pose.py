from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REACTIP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REACTIP_ROOT))

pytest.importorskip("rdkit")
from reactip import smiles as rs  # noqa: E402


def _parse(xyz_text):
    lines = xyz_text.splitlines()
    n = int(lines[0])
    rows = [line.split() for line in lines[2 : 2 + n]]
    return [r[0] for r in rows], np.array([[float(v) for v in r[1:4]] for r in rows]), lines[1]


def test_contact_pose_docks_water_on_the_carbonyl_carbon():
    # Atom order (1-based): C1 C2 O3 Cl4 H5-7 | O8 H9 H10, as in benchmark R03.
    symbols, xyz, comment = _parse(rs.smiles_to_reactant_xyz("CC(=O)Cl.O", pose="contact"))
    separated, _, _ = _parse(rs.smiles_to_reactant_xyz("CC(=O)Cl.O"))
    assert symbols == separated
    assert np.linalg.norm(xyz[1] - xyz[7]) == pytest.approx(rs.CONTACT_DISTANCE, abs=1e-6)
    relay = min(np.linalg.norm(xyz[h] - xyz[x]) for h in (8, 9) for x in (2, 3))
    assert relay < 2.6  # a water H points at the carbonyl O or the Cl
    others = [
        np.linalg.norm(xyz[a] - xyz[b])
        for a in range(7)
        for b in range(7, 10)
        if (a, b) != (1, 7)
    ]
    assert min(others) > 1.5
    assert "contact pose C2-O8 2.80" in comment


def test_contact_pose_is_deterministic_and_leaves_single_molecules_alone():
    a = rs.smiles_to_reactant_xyz("CC(=O)Cl.O", pose="contact")
    assert a == rs.smiles_to_reactant_xyz("CC(=O)Cl.O", pose="contact")
    assert rs.smiles_to_reactant_xyz("CCO", pose="contact") == rs.smiles_to_reactant_xyz("CCO")


def test_contact_pose_handles_three_molecules():
    symbols, xyz, _ = _parse(rs.smiles_to_reactant_xyz("CC(=O)Cl.O.O", pose="contact"))
    assert len(symbols) == 13
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    blocks = [range(0, 7), range(7, 10), range(10, 13)]
    for p, q in ((0, 1), (0, 2), (1, 2)):
        assert min(d[a, b] for a in blocks[p] for b in blocks[q]) > 1.2


def test_unknown_pose_is_rejected():
    with pytest.raises(ValueError):
        rs.smiles_to_reactant_xyz("C.O", pose="nearby")
