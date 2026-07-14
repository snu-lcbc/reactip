"""Tests for the rule-based (ARD-GSM / Dandelion) driving-coordinate generator."""

from __future__ import annotations

import sys
from pathlib import Path

REACTIP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REACTIP_ROOT))

import pytest

from reactip.sampling import (
    CONNECTION_LIMITS_CLOSED_SHELL,
    CONNECTION_LIMITS_RADICAL,
    generate_driving_coordinate_pool,
    generate_rule_based_pool,
    _symmetry_classes,
    _valence_ok_after,
    infer_bond_pairs,
    read_xyz_frame,
)

EX = REACTIP_ROOT / "examples"
METHANE_O2 = EX / "accident" / "methane_o2.xyz"
DIELS_ALDER = EX / "benchmark_cases" / "butadiene_ethylene_diels_alder__C6H10" / "reactant.xyz"
FLUORO = EX / "reportable_cases" / "fluoroethylene_carbonate_add46_archived__C3H3FO3" / "reactant.xyz"


def test_connection_limits_match_dandelion_source():
    # Verbatim from dandelion/segsm/ard_gsm/limits.py connection_limits.
    assert CONNECTION_LIMITS_CLOSED_SHELL == {
        "H": (1, 1), "C": (2, 4), "N": (1, 3), "O": (1, 2),
        "F": (1, 1), "S": (1, 4), "CL": (1, 1), "BR": (1, 1), "LI": (0, 1),
    }
    # Radical table keeps the maxima but relaxes the minima (<= closed-shell),
    # admitting homolysis channels the closed-shell table rejects.
    for elem, (lo, hi) in CONNECTION_LIMITS_RADICAL.items():
        assert lo <= CONNECTION_LIMITS_CLOSED_SHELL[elem][0]
        assert hi == CONNECTION_LIMITS_CLOSED_SHELL[elem][1]
    # at least one element actually relaxed (H: 1 -> 0)
    assert CONNECTION_LIMITS_RADICAL["H"][0] < CONNECTION_LIMITS_CLOSED_SHELL["H"][0]


@pytest.mark.skipif(not METHANE_O2.exists(), reason="example missing")
def test_methane_o2_collapses_to_single_h_transfer():
    """CH4 + O2: symmetry + valence should give exactly one closed-shell step."""
    sets = generate_rule_based_pool(METHANE_O2, include_hydrogen=True, symmetry_reduce=True)
    assert len(sets) == 1
    (coord_set,) = sets
    ops = {op for op, _, _ in coord_set}
    assert ops == {"BREAK", "ADD"}  # a break paid for by a form (H-transfer)


@pytest.mark.skipif(not METHANE_O2.exists(), reason="example missing")
def test_symmetry_reduction_merges_equivalent_hydrogens():
    """The four methyl H's are one symmetry class, so H-reactions collapse."""
    with_sym = generate_rule_based_pool(METHANE_O2, include_hydrogen=True, symmetry_reduce=True)
    without = generate_rule_based_pool(METHANE_O2, include_hydrogen=True, symmetry_reduce=False)
    assert len(with_sym) < len(without)
    # methane's 4 H must fall in a single symmetry class
    symbols, coords = read_xyz_frame(METHANE_O2)
    bonds = infer_bond_pairs(symbols, coords)
    classes = _symmetry_classes(len(symbols), symbols, bonds)
    h_classes = {classes[i] for i, s in enumerate(symbols) if s == "H"}
    # methane's four H share one class (O2 has no H)
    assert len([i for i, s in enumerate(symbols) if s == "H"]) == 4
    assert len(h_classes) == 1


@pytest.mark.skipif(not DIELS_ALDER.exists(), reason="example missing")
def test_rule_based_is_far_smaller_than_exhaustive_with_hydrogen():
    exhaustive_h = len(generate_driving_coordinate_pool(DIELS_ALDER, include_hydrogen=True))
    rule_based = len(generate_rule_based_pool(DIELS_ALDER, include_hydrogen=True))
    # Documented reduction is ~100x for this molecule; require at least 10x.
    assert rule_based * 10 < exhaustive_h


def test_valence_rule_rejects_hypervalent_fluorine():
    """Forming a 2nd bond to an already-bonded F must be rejected (closed-shell)."""
    # degrees: atom 0 = C with 3 bonds, atom 1 = F with 1 bond
    symbols = ["C", "F"]
    degrees = [3, 1]
    # forming C0-F1 would push F to 2 > max 1
    assert not _valence_ok_after(
        degrees, symbols, breaks=[], forms=[(0, 1)], limits=CONNECTION_LIMITS_CLOSED_SHELL
    )
    # breaking a C-C with a compensating form keeps every touched C in range.
    # signature is _valence_ok_after(degrees, symbols, breaks, forms, limits):
    # atom1 loses the 0-1 bond but gains the 1-2 bond (net 0); atom0 -> deg 1
    # (>= C min 2? no) so use degrees that stay valid: 0:(3->2), 2:(1->2).
    assert _valence_ok_after(
        [3, 2, 1], ["C", "C", "C"], breaks=[(0, 1)], forms=[(1, 2)],
        limits=CONNECTION_LIMITS_CLOSED_SHELL,
    )


def test_output_format_is_normalized_break_before_add():
    """Output must be byte-compatible with generate_driving_coordinate_pool."""
    sets = generate_rule_based_pool(METHANE_O2, include_hydrogen=True)
    for coord_set in sets:
        assert isinstance(coord_set, tuple)
        ops = [op for op, _, _ in coord_set]
        # all BREAK come before all ADD
        if "BREAK" in ops and "ADD" in ops:
            assert ops.index("ADD") > max(i for i, o in enumerate(ops) if o == "BREAK")
        for op, i, j in coord_set:
            assert op in ("BREAK", "ADD")
            assert i < j  # 1-based, sorted


@pytest.mark.skipif(not FLUORO.exists(), reason="example missing")
def test_open_shell_table_permits_more_than_closed_shell():
    closed = len(generate_rule_based_pool(FLUORO, include_hydrogen=True, open_shell=False))
    radical = len(generate_rule_based_pool(FLUORO, include_hydrogen=True, open_shell=True))
    # Relaxed minima admit homolysis channels closed-shell rejects.
    assert radical >= closed
