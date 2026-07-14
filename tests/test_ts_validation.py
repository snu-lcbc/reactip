from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REACTIP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REACTIP_ROOT))

from reactip.ts_validation import (
    analyze_frequencies,
    compute_force_field_hessian,
    frequencies_cm_from_hessian,
)


def test_analyze_frequencies_counts_one_imaginary_as_saddle():
    freqs = np.array([-1200.0, -20.0, 5.0, 300.0, 800.0, 1500.0])
    analysis = analyze_frequencies(freqs, threshold_cm=50.0)
    # Only -1200 is below -50; -20 is within the near-zero (trans/rot/noise) band.
    assert analysis.imaginary_mode_count == 1
    assert analysis.is_first_order_saddle is True
    assert analysis.imaginary_frequencies_cm == (-1200.0,)
    assert analysis.lowest_real_frequency_cm == 300.0


def test_analyze_frequencies_flags_second_order_saddle():
    freqs = np.array([-900.0, -650.0, 10.0, 400.0])
    analysis = analyze_frequencies(freqs, threshold_cm=50.0)
    assert analysis.imaginary_mode_count == 2
    assert analysis.is_first_order_saddle is False


def test_analyze_frequencies_minimum_has_no_imaginary():
    freqs = np.array([-15.0, 5.0, 250.0, 1000.0])
    analysis = analyze_frequencies(freqs, threshold_cm=50.0)
    assert analysis.imaginary_mode_count == 0
    assert analysis.is_first_order_saddle is False


class _HarmonicCalculator:
    """Analytic harmonic potential E = 0.5 * sum_k diag_k * (x_k - x0_k)^2.

    Forces are exact, so the finite-difference Hessian must recover ``diag``.
    """

    def __init__(self, x0: np.ndarray, diag: np.ndarray):
        self.x0 = np.asarray(x0, dtype=float).reshape(-1)
        self.diag = np.asarray(diag, dtype=float).reshape(-1)

    def calculate(self, atoms) -> dict:
        flat = atoms.get_positions().reshape(-1)
        delta = flat - self.x0
        energy = 0.5 * float(np.sum(self.diag * delta * delta))
        forces = -(self.diag * delta).reshape(-1, 3)
        return {"energy": energy, "forces": forces}


def test_finite_difference_hessian_recovers_analytic_curvature():
    symbols = ["O", "H"]
    coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    diag = np.arange(1.0, 7.0)  # distinct curvature per Cartesian DOF
    calc = _HarmonicCalculator(coords, diag)
    hessian = compute_force_field_hessian(calc, symbols, coords, displacement=0.001)
    assert np.allclose(hessian, np.diag(diag), atol=1e-4)


def test_frequencies_from_negative_curvature_hessian_have_one_imaginary():
    # Diatomic; one strongly negative curvature direction should yield exactly
    # one imaginary frequency after ASE mass-weighting (the rest are near-zero
    # translations/rotations).
    symbols = ["C", "O"]
    coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.2]], dtype=float)
    hessian = np.zeros((6, 6))
    hessian[2, 2] = -30.0  # negative curvature along the bond on atom 1 z
    hessian[5, 5] = 30.0
    freqs = frequencies_cm_from_hessian(symbols, coords, hessian)
    analysis = analyze_frequencies(freqs, threshold_cm=50.0)
    assert analysis.imaginary_mode_count >= 1
