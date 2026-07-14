"""Tests for the 2D reaction-pathway renderer (reactip.pathway_2d)."""

from __future__ import annotations

import sys
from pathlib import Path

REACTIP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REACTIP_ROOT))

import pytest

from reactip import pathway_2d

pytest.importorskip("rdkit")
pytest.importorskip("matplotlib")

WATER_XYZ = """3
water
O 0.000 0.000 0.000
H 0.758 0.586 0.000
H -0.758 0.586 0.000
"""


def _write(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.write_text(text)
    return p


def test_perceive_full_on_clean_geometry(tmp_path):
    xyz = _write(tmp_path, "water.xyz", WATER_XYZ)
    mol, mode = pathway_2d._perceive(xyz)
    assert mol is not None
    assert mode in ("full", "graph")  # clean water -> full


def test_perceive_missing_file_is_graceful(tmp_path):
    mol, mode = pathway_2d._perceive(tmp_path / "nope.xyz")
    assert mol is None
    assert mode == "missing"


# Extended-XYZ (ASE-style) reactant geometry: element + xyz + per-atom
# energy/forces, with a ``Properties=...`` comment. This is exactly the format
# the SE-GSM pipeline writes for reactant.xyz, and it previously tripped
# RDKit's MolFromXYZBlock -> parse_fail ("structure unavailable").
EXTXYZ_WATER = """3
Properties=species:S:1:pos:R:3:energies:R:1:forces:R:3 energy=-2079.5 pbc="F F F"
O 0.000 0.000 0.000 -693.2 0.01 -0.02 0.00
H 0.758 0.586 0.000 -462.8 0.03 0.01 -0.01
H -0.758 0.586 0.000 -462.8 -0.03 0.01 -0.01
"""


def test_perceive_handles_extended_xyz(tmp_path):
    """Regression: extxyz (energy+forces columns) must perceive, not parse_fail."""
    xyz = _write(tmp_path, "reactant_extxyz.xyz", EXTXYZ_WATER)
    mol, mode = pathway_2d._perceive(xyz)
    assert mol is not None, "extended-XYZ reactant should not parse_fail"
    assert mode in ("full", "graph")
    assert mol.GetNumAtoms() == 3


def test_plain_xyz_block_strips_extra_columns():
    block = pathway_2d._plain_xyz_block(EXTXYZ_WATER)
    assert block is not None
    lines = block.strip().splitlines()
    assert lines[0].strip() == "3"
    # each atom line reduced to element + 3 coordinates
    for atom_line in lines[2:5]:
        assert len(atom_line.split()) == 4


def test_changed_atoms_bonds_parsing():
    formed, broken = pathway_2d._changed_atoms_bonds(["ADD 1 3", "BREAK 2 4"])
    assert formed == [(0, 2)]     # 1-based -> 0-based
    assert broken == [(1, 3)]


def test_pretty_dc_with_symbols():
    labels = pathway_2d._pretty_dc(["ADD 1 3", "BREAK 2 4"], symbols=["C", "O", "O", "C"])
    assert labels == ["form C1\u2013O3", "break O2\u2013C4"]


def test_render_pathway_two_node(tmp_path):
    a = _write(tmp_path, "a.xyz", WATER_XYZ)
    b = _write(tmp_path, "b.xyz", WATER_XYZ)
    out = tmp_path / "pathway.png"
    info = pathway_2d.render_pathway(
        [pathway_2d.PathNode(str(a), label="reactant", delta_e=0.0),
         pathway_2d.PathNode(str(b), label="product", delta_e=-5.0)],
        [pathway_2d.PathStep(driving_coords=["ADD 1 2"])],
        out,
        title="test",
    )
    assert out.exists() and out.stat().st_size > 0
    assert info["nodes"] == 2
    assert len(info["perception_modes"]) == 2
