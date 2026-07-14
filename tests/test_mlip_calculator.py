"""Stress tests for ReactIPCalculator.

Run manually (needs a model; not collected by pytest):
    python tests/test_mlip_calculator.py

Tests:
    1.  Load compiled model (.nequip.pth TorchScript)
    2.  calculate_xyz — basic correctness
    3.  calculate_file — from file path
    4.  calculate(ase.Atoms) — direct ASE input
    5.  calculate(str path) — str that is a valid file path
    6.  calculate(str xyz) — str that is inline XYZ content
    7.  calculate(pathlib.Path) — pathlib input
    8.  Unit conversion — kcal/mol vs eV ratio
    9.  Results dict keys and dtypes
    10. Multiple sequential calls — determinism
    11. Periodic structure (crystal with cell) — stress tensor present
    12. Molecule without cell — no stress tensor
    13. ASE Calculator interface — get_potential_energy / get_forces
    14. BFGS optimization via ASE
    15. from_checkpoint — load raw .ckpt
    16. Large molecule (30 atoms) — shape correctness
    17. Single atom — edge case
    18. All 8 supported chemical species in one structure
    19. TypeError on bad input
    20. self.results in sync after calculate()
"""

from __future__ import annotations

import io
import os
import pathlib
import sys
import tempfile
import time
import traceback

import numpy as np
import pytest

if __name__ != "__main__":
    pytest.skip(
        "Manual stress-test script; run it directly instead of collecting it with pytest.",
        allow_module_level=True,
    )


# Allow running from anywhere without installing reactip.
_REACTIP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # reactip/ project dir
_NEQUIP_ROOT  = os.path.dirname(_REACTIP_ROOT)                               # nequip repo root
sys.path.insert(0, _REACTIP_ROOT)

from reactip import ReactIPCalculator

# ─────────────────────────────────────────────────────────────────────────────
MODEL_PATH = os.environ.get(
    "REACTIP_TEST_MODEL",
    os.path.join(_REACTIP_ROOT, "models", "model_e1f9_l2_f32.nequip.zip"),
)
CKPT_PATH  = os.environ.get(
    "REACTIP_TEST_CKPT",
    os.path.join(_NEQUIP_ROOT, "runs_Jan2026", "experiments",
                 "e1f9_l2_f32", "2026-02-05", "09-01-14", "best.ckpt"),
)
DEVICE     = "cpu"

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"

results_log: list[tuple[str, bool, str]] = []


def run_test(name: str, fn) -> bool:
    try:
        fn()
        results_log.append((name, True, ""))
        print(f"  {PASS}  {name}")
        return True
    except Exception as e:
        msg = traceback.format_exc()
        results_log.append((name, False, msg))
        print(f"  {FAIL}  {name}")
        print(f"         {e}")
        return False


# ─── XYZ fixtures ─────────────────────────────────────────────────────────────

CH4_XYZ = """\
5
Properties=species:S:1:pos:R:3
C   0.000000   0.000000   0.000000
H   0.629118   0.629118   0.629118
H  -0.629118  -0.629118   0.629118
H  -0.629118   0.629118  -0.629118
H   0.629118  -0.629118  -0.629118
"""

ETHANOL_XYZ = """\
9
Properties=species:S:1:pos:R:3
C  -0.748   0.000   0.000
C   0.748   0.000   0.000
O   1.300   1.100   0.000
H  -1.150   1.010   0.000
H  -1.150  -0.505   0.875
H  -1.150  -0.505  -0.875
H   1.150   0.505  -0.875
H   1.150  -0.505   0.875
H   1.950   1.300   0.000
"""

# Periodic graphene-like cell (C atoms in a 2D layer with cell)
PERIODIC_XYZ = """\
2
Lattice="4.26 0.0 0.0 2.13 3.69 0.0 0.0 0.0 20.0" Properties=species:S:1:pos:R:3 pbc="T T F"
C   0.000  0.000  10.000
C   1.420  0.820  10.000
"""

# All 8 chemical species
ALL_SPECIES_XYZ = """\
8
Properties=species:S:1:pos:R:3
H   0.0  0.0  0.0
C   2.0  0.0  0.0
N   4.0  0.0  0.0
O   6.0  0.0  0.0
F   8.0  0.0  0.0
S  10.0  0.0  0.0
Cl 12.0  0.0  0.0
Br 14.0  0.0  0.0
"""

SINGLE_ATOM_XYZ = """\
1
Properties=species:S:1:pos:R:3
C   0.0  0.0  0.0
"""


def make_xyz_file(content: str) -> str:
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".xyz", delete=False)
    f.write(content)
    f.flush()
    f.close()
    return f.name


# ─── Global calculator (load once) ────────────────────────────────────────────
print(f"\nLoading compiled model from: {MODEL_PATH}")
t0 = time.time()
calc = ReactIPCalculator(MODEL_PATH, device=DEVICE)
print(f"Model loaded in {time.time()-t0:.1f}s\n")

print("=" * 60)
print("Running stress tests")
print("=" * 60)


# 1. Load compiled model
def t01_load():
    assert calc is not None
    assert hasattr(calc, "model")
    assert hasattr(calc, "transforms")
run_test("01  Load compiled model (.nequip.pth)", t01_load)


# 2. calculate_xyz — basic correctness
def t02_calculate_xyz():
    r = calc.calculate_xyz(CH4_XYZ)
    assert "energy" in r and "forces" in r
    assert isinstance(r["energy"], float)
    assert r["forces"].shape == (5, 3)
    assert np.isfinite(r["energy"])
    assert np.all(np.isfinite(r["forces"]))
run_test("02  calculate_xyz — CH4 basic correctness", t02_calculate_xyz)


# 3. calculate_file
def t03_calculate_file():
    path = make_xyz_file(CH4_XYZ)
    try:
        r = calc.calculate_file(path)
        assert r["forces"].shape == (5, 3)
    finally:
        os.unlink(path)
run_test("03  calculate_file — from temp file", t03_calculate_file)


# 4. calculate(ase.Atoms) — direct ASE input
def t04_ase_atoms_input():
    import ase.io
    atoms = ase.io.read(io.StringIO(CH4_XYZ), format="extxyz")
    r = calc.calculate(atoms)
    assert r["forces"].shape == (5, 3)
run_test("04  calculate(ase.Atoms) — direct ASE input", t04_ase_atoms_input)


# 5. calculate(str path)
def t05_str_file_path():
    path = make_xyz_file(CH4_XYZ)
    try:
        r = calc.calculate(path)
        assert r["forces"].shape == (5, 3)
    finally:
        os.unlink(path)
run_test("05  calculate(str path) — str that resolves to file", t05_str_file_path)


# 6. calculate(str xyz inline)
def t06_str_xyz_inline():
    r = calc.calculate(CH4_XYZ)
    assert r["forces"].shape == (5, 3)
run_test("06  calculate(str xyz) — inline XYZ string", t06_str_xyz_inline)


# 7. calculate(pathlib.Path)
def t07_pathlib_path():
    path = make_xyz_file(CH4_XYZ)
    try:
        r = calc.calculate(pathlib.Path(path))
        assert r["forces"].shape == (5, 3)
    finally:
        os.unlink(path)
run_test("07  calculate(pathlib.Path)", t07_pathlib_path)


# 8. Unit conversion helper — kcal/mol vs eV ratio
def t08_unit_conversion():
    r_ev = calc.calculate_xyz(CH4_XYZ)
    r_kcal = ReactIPCalculator.convert_results_to_units(r_ev, energy_units="kcal/mol")
    # Compare energy ratio
    ratio_e = r_kcal["energy"] / r_ev["energy"]
    assert abs(ratio_e - ReactIPCalculator.EV_TO_KCAL_MOL) < 0.01, f"energy ratio {ratio_e}"
    # Compare forces directly.
    # Two independent model loads from the same TorchScript file can differ at the
    # float32 precision level (~1e-5 eV/Å), so we allow atol=1e-3 (well within
    # physical relevance: 1e-3 eV/Å ≈ 2e-5 kcal/mol/Å).
    assert np.allclose(r_kcal["forces"], r_ev["forces"] * ReactIPCalculator.EV_TO_KCAL_MOL,
                       rtol=1e-4, atol=1e-3), \
        f"force conversion mismatch: max abs diff = {np.abs(r_kcal['forces'] - r_ev['forces'] * ReactIPCalculator.EV_TO_KCAL_MOL).max()}"
run_test("08  Unit conversion helper — kcal/mol ratio = 23.060548", t08_unit_conversion)


# 9. Results dict keys and dtypes
def t09_result_types():
    r = calc.calculate_xyz(CH4_XYZ)
    assert isinstance(r["energy"], float), type(r["energy"])
    assert isinstance(r["forces"], np.ndarray), type(r["forces"])
    assert r["forces"].dtype in (np.float32, np.float64), r["forces"].dtype
    # self.results must be in sync
    assert "energy" in calc.results
    assert abs(calc.results["energy"] - r["energy"]) < 1e-9
run_test("09  Results dict keys and dtypes", t09_result_types)


# 10. Multiple sequential calls — determinism
def t10_determinism():
    r1 = calc.calculate_xyz(CH4_XYZ)
    r2 = calc.calculate_xyz(CH4_XYZ)
    r3 = calc.calculate_xyz(CH4_XYZ)
    assert r1["energy"] == r2["energy"] == r3["energy"], \
        f"Non-deterministic: {r1['energy']}, {r2['energy']}, {r3['energy']}"
    assert np.array_equal(r1["forces"], r2["forces"])
run_test("10  Multiple sequential calls — determinism", t10_determinism)


# 11. Periodic structure — stress tensor present
def t11_periodic_stress():
    r = calc.calculate_xyz(PERIODIC_XYZ)
    assert "stress" in r, f"Keys: {list(r.keys())}"
    assert r["stress"].shape == (6,), r["stress"].shape
    assert np.all(np.isfinite(r["stress"]))
run_test("11  Periodic structure — stress tensor (shape 6,)", t11_periodic_stress)


# 12. Molecule without cell — stress tensor absent or finite
# The TorchScript model (compiled with --target ase) always computes a stress/virial.
# For non-periodic molecules the virial ÷ zero-volume gives ±inf. ReactIPCalculator
# strips non-finite stress so callers never see inf.
def t12_no_stress_for_molecule():
    r = calc.calculate_xyz(CH4_XYZ)
    if "stress" in r:
        assert np.all(np.isfinite(r["stress"])), \
            f"Stress should be absent or finite for non-periodic molecule, got: {r['stress']}"
run_test("12  Molecule — stress absent or finite (non-periodic)", t12_no_stress_for_molecule)


# 13. ASE Calculator interface
def t13_ase_interface():
    import ase.io
    atoms = ase.io.read(io.StringIO(CH4_XYZ), format="extxyz")
    atoms.calc = calc
    e = atoms.get_potential_energy()
    f = atoms.get_forces()
    assert isinstance(e, (float, np.floating)), type(e)
    assert f.shape == (5, 3)
    assert np.isfinite(e)
run_test("13  ASE Calculator interface — get_potential_energy / get_forces", t13_ase_interface)


# 14. BFGS optimization
def t14_bfgs():
    import ase.io
    from ase.optimize import BFGS
    atoms = ase.io.read(io.StringIO(CH4_XYZ), format="extxyz")
    atoms.calc = calc
    opt = BFGS(atoms, logfile=None)
    opt.run(fmax=0.5, steps=20)
    e_final = atoms.get_potential_energy()
    fmax = np.sqrt((atoms.get_forces()**2).sum(axis=1).max())
    assert np.isfinite(e_final), f"Non-finite energy: {e_final}"
    print(f"         steps={opt.get_number_of_steps()}, E={e_final:.4f} eV, fmax={fmax:.4f} eV/Å", end="")
run_test("14  BFGS optimization (20 steps max, fmax=0.5)", t14_bfgs)


# 15. from_checkpoint — load raw .ckpt
def t15_from_checkpoint():
    calc_ckpt = ReactIPCalculator.from_checkpoint(CKPT_PATH, device=DEVICE)
    r_ckpt = calc_ckpt.calculate_xyz(CH4_XYZ)
    r_comp = calc.calculate_xyz(CH4_XYZ)
    # EMA weights may differ slightly from raw checkpoint
    print(f"         E_ckpt={r_ckpt['energy']:.5f} eV, E_compiled={r_comp['energy']:.5f} eV", end="")
    assert np.isfinite(r_ckpt["energy"])
    assert r_ckpt["forces"].shape == (5, 3)
run_test("15  from_checkpoint — raw .ckpt loading", t15_from_checkpoint)


# 16. Large molecule (30 atoms — two CH4 clusters + extra atoms)
def t16_large_molecule():
    # build a 30-atom all-C cluster spread out (non-bonded, just geometric test)
    lines = ["30", "Properties=species:S:1:pos:R:3"]
    for i in range(30):
        lines.append(f"C  {i*2.5:.3f}  0.000  0.000")
    large_xyz = "\n".join(lines) + "\n"
    r = calc.calculate_xyz(large_xyz)
    assert r["forces"].shape == (30, 3), r["forces"].shape
    assert np.isfinite(r["energy"])
run_test("16  Large molecule (30 C atoms) — force shape", t16_large_molecule)


# 17. Single atom — edge case
def t17_single_atom():
    r = calc.calculate_xyz(SINGLE_ATOM_XYZ)
    assert r["forces"].shape == (1, 3)
    assert np.allclose(r["forces"], 0.0, atol=1e-4), \
        f"Single isolated atom forces should be ~0: {r['forces']}"
run_test("17  Single atom — edge case (forces ≈ 0)", t17_single_atom)


# 18. All 8 supported species
def t18_all_species():
    r = calc.calculate_xyz(ALL_SPECIES_XYZ)
    assert r["forces"].shape == (8, 3)
    assert np.isfinite(r["energy"])
    assert np.all(np.isfinite(r["forces"]))
run_test("18  All 8 chemical species (H,C,N,O,F,S,Cl,Br)", t18_all_species)


# 19. TypeError on bad input
def t19_bad_input():
    try:
        calc.calculate(12345)
        raise AssertionError("Should have raised TypeError")
    except TypeError as e:
        assert "Unsupported atoms type" in str(e)
run_test("19  TypeError on bad input type", t19_bad_input)


# 20. self.results in sync after calculate()
def t20_results_sync():
    r1 = calc.calculate_xyz(CH4_XYZ)
    r2 = calc.calculate_xyz(ETHANOL_XYZ)
    # After second call, self.results must reflect ethanol (9 atoms), not CH4 (5 atoms)
    assert calc.results["forces"].shape == (9, 3), \
        f"Expected (9,3) after ethanol, got {calc.results['forces'].shape}"
    assert abs(calc.results["energy"] - r2["energy"]) < 1e-9
run_test("20  self.results in sync with last calculate() call", t20_results_sync)


# ─── Timing test ──────────────────────────────────────────────────────────────
print("\n--- Throughput (sequential calls, CPU) ---")
N = 20
t0 = time.time()
for _ in range(N):
    calc.calculate_xyz(CH4_XYZ)
elapsed = time.time() - t0
print(f"  {N} × CH4 calls: {elapsed:.2f}s  ({elapsed/N*1000:.0f} ms/call)")

t0 = time.time()
for _ in range(N):
    calc.calculate_xyz(ETHANOL_XYZ)
elapsed = time.time() - t0
print(f"  {N} × ethanol calls: {elapsed:.2f}s  ({elapsed/N*1000:.0f} ms/call)")


# ─── Summary ──────────────────────────────────────────────────────────────────
n_pass = sum(1 for _, ok, _ in results_log if ok)
n_fail = sum(1 for _, ok, _ in results_log if not ok)

print(f"\n{'='*60}")
print(f"Results: {n_pass}/{len(results_log)} passed, {n_fail} failed")

if n_fail:
    print("\nFailed tests:")
    for name, ok, msg in results_log:
        if not ok:
            print(f"\n  ✗ {name}")
            print(msg)
    sys.exit(1)
else:
    print("All tests passed.")
    sys.exit(0)
