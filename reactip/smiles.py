"""SMILES <-> XYZ conversion for ReactIP.

This module bridges the GUI (which speaks SMILES) and the SE-GSM engine (which
speaks XYZ). It provides four public helpers:

* :func:`smiles_to_xyz`           - one SMILES -> a single 3D geometry (XYZ text).
* :func:`smiles_to_reactant_xyz`  - one or more SMILES -> a single combined
  reactant frame with each molecule placed a few Angstrom apart. Crucially, the
  atoms of each fragment are written as a **contiguous block** (all of molecule
  A, then all of molecule B, ...). Interleaved multi-fragment numbering is what
  triggers the pyGSM ``get_hybrid_indices`` crash, so contiguous ordering here
  keeps GUI-generated bimolecular inputs (e.g. Diels-Alder) out of that failure
  mode.
* :func:`xyz_to_smiles`           - a 3D geometry -> SMILES via RDKit bond
  perception, for labelling ReactIP's XYZ products in the GUI reaction map.
* :func:`validate_domain`         - reject inputs outside the ReactIP MLIP's
  training domain (neutral, closed-shell, elements CHNOFSSClBr) with a clear
  message, instead of letting the run fail deep inside SE-GSM.

All geometry generation is deterministic for a fixed ``seed`` (ETKDG + MMFF/UFF).

RDKit is required. It is a dependency of the ReactIP conda environment; if it is
missing, :func:`_require_rdkit` raises a clear ImportError.

Command line
------------
    python -m reactip.smiles "C=CC=C.C=C" -o reactant.xyz          # bimolecular
    python -m reactip.smiles "C1=CC=C(C=C1)C=O" -o benzaldehyde.xyz
    python -m reactip.smiles --to-smiles product.xyz              # XYZ -> SMILES
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

# ---------------------------------------------------------------------------
# MLIP training domain
# ---------------------------------------------------------------------------
# The ReactIP potential is trained on closed-shell, neutral molecules built from
# these elements only (matches reactip.utils._COVALENT_RADII).
ALLOWED_ELEMENTS: frozenset[str] = frozenset({"H", "C", "N", "O", "F", "S", "Cl", "Br"})
# NOTE: no molecule-size cap. NequIP is size-extensive (no architectural atom
# limit), and out-of-domain *geometry* is caught at runtime by the calculator's
# max-force guard. n_heavy_atoms is still reported for information.

# Default pre-reaction separation for placing multiple fragments (Angstrom,
# closest-approach gap between fragment surfaces along the placement axis).
DEFAULT_FRAGMENT_GAP: float = 4.0


class DomainError(ValueError):
    """Raised when a SMILES/molecule falls outside the ReactIP MLIP domain."""


class SmilesConversionError(ValueError):
    """Raised when RDKit cannot parse a SMILES or embed a 3D geometry."""


def _require_rdkit():
    """Import RDKit lazily with a clear error if it is missing."""
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        # Availability check: rdDetermineBonds is used in xyz_to_smiles and must be
        # present in this RDKit build. Probing it here gives one clear error site.
        from rdkit.Chem import rdDetermineBonds
    except ModuleNotFoundError as exc:  # pragma: no cover - environment guard
        raise ImportError(
            "reactip.smiles requires RDKit. Install it into the ReactIP "
            "environment (conda install -c conda-forge rdkit)."
        ) from exc
    assert rdDetermineBonds is not None
    return Chem, AllChem


# ---------------------------------------------------------------------------
# Domain validation
# ---------------------------------------------------------------------------
@dataclass
class DomainReport:
    """Structured result of a domain check (useful for GUI-side validation)."""

    ok: bool
    smiles: str
    n_heavy_atoms: int
    elements: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def raise_if_bad(self) -> "DomainReport":
        if not self.ok:
            raise DomainError(
                f"SMILES {self.smiles!r} is outside the ReactIP MLIP domain: "
                + "; ".join(self.reasons)
            )
        return self


def validate_domain(smiles: str, *, raise_on_error: bool = False) -> DomainReport:
    """Check a single SMILES against the ReactIP MLIP training domain.

    Domain: neutral, closed-shell (no unpaired electrons), only CHNOFSSClBr.
    Molecule size is NOT restricted (NequIP is size-extensive; distorted
    geometry is caught at runtime by the max-force guard). Returns a
    :class:`DomainReport`; pass ``raise_on_error=True`` to raise
    :class:`DomainError` instead of returning a failed report.
    """
    Chem, _ = _require_rdkit()
    reasons: list[str] = []
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        report = DomainReport(False, smiles, 0, [], ["RDKit could not parse the SMILES"])
        return report.raise_if_bad() if raise_on_error else report

    elements = sorted({atom.GetSymbol() for atom in mol.GetAtoms()})
    n_heavy = mol.GetNumHeavyAtoms()

    bad_elements = sorted(set(elements) - ALLOWED_ELEMENTS)
    if bad_elements:
        reasons.append(
            f"unsupported element(s) {bad_elements} (allowed: "
            f"{sorted(ALLOWED_ELEMENTS)})"
        )
    total_charge = Chem.GetFormalCharge(mol)
    if total_charge != 0:
        reasons.append(f"net charge {total_charge:+d} (model is trained on neutrals)")
    n_radical = sum(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms())
    if n_radical != 0:
        reasons.append(
            f"{n_radical} unpaired electron(s) (model is trained on closed-shell "
            "species)"
        )

    report = DomainReport(not reasons, smiles, n_heavy, elements, reasons)
    return report.raise_if_bad() if raise_on_error else report


# ---------------------------------------------------------------------------
# SMILES -> 3D geometry
# ---------------------------------------------------------------------------
def _embed_3d(smiles: str, *, seed: int, max_attempts: int):
    """Parse a SMILES, add explicit H, embed with ETKDGv3, optimize with MMFF
    (falling back to UFF). Returns an RDKit Mol with a single 3D conformer."""
    Chem, AllChem = _require_rdkit()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise SmilesConversionError(f"RDKit could not parse SMILES {smiles!r}")
    mol = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    if AllChem.EmbedMolecule(mol, params) != 0:
        # Retry with random coordinates for stubborn small/strained systems.
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol, params) != 0:
            raise SmilesConversionError(
                f"RDKit failed to embed a 3D conformer for {smiles!r}"
            )

    # Geometry refinement: MMFF where parameterized, else UFF.
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol):
            AllChem.MMFFOptimizeMolecule(mol, maxIters=max_attempts)
        else:
            AllChem.UFFOptimizeMolecule(mol, maxIters=max_attempts)
    except Exception:  # pragma: no cover - optimizer numerical edge cases
        # A failed FF refinement is non-fatal; the embedded geometry is still a
        # reasonable starting point for SE-GSM pre-optimization.
        pass
    return mol


def _mol_to_symbols_coords(mol) -> tuple[list[str], np.ndarray]:
    """Extract (symbols, Nx3 coords) from an RDKit Mol's first conformer."""
    conf = mol.GetConformer()
    symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    coords = np.array(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
         for i in range(mol.GetNumAtoms())],
        dtype=float,
    )
    return symbols, coords


def _format_xyz(symbols: Sequence[str], coords: np.ndarray, comment: str = "") -> str:
    """Render (symbols, coords) as a standard XYZ text block."""
    lines = [str(len(symbols)), comment]
    for sym, (x, y, z) in zip(symbols, coords):
        lines.append(f"{sym:2s} {x: .8f} {y: .8f} {z: .8f}")
    return "\n".join(lines) + "\n"


def smiles_to_xyz(
    smiles: str,
    *,
    seed: int = 42,
    validate: bool = True,
    max_attempts: int = 200,
    comment: str | None = None,
) -> str:
    """Convert a single SMILES to an XYZ text block (deterministic for ``seed``).

    Parameters
    ----------
    smiles : str
        A single-molecule SMILES (no ``.`` fragment separators; for
        multi-molecule input use :func:`smiles_to_reactant_xyz`).
    validate : bool
        If True (default), enforce the MLIP domain and raise :class:`DomainError`
        on violations.
    """
    if "." in smiles:
        raise SmilesConversionError(
            f"smiles_to_xyz expects a single molecule but got {smiles!r} "
            "(contains '.'). Use smiles_to_reactant_xyz for multi-molecule input."
        )
    if validate:
        validate_domain(smiles, raise_on_error=True)
    mol = _embed_3d(smiles, seed=seed, max_attempts=max_attempts)
    symbols, coords = _mol_to_symbols_coords(mol)
    return _format_xyz(symbols, coords, comment if comment is not None else smiles)


def _fragment_radius(coords: np.ndarray) -> float:
    """Approximate radius of a fragment about its centroid (max atom distance)."""
    if len(coords) == 0:
        return 0.0
    centroid = coords.mean(axis=0)
    return float(np.max(np.linalg.norm(coords - centroid, axis=1)))


def smiles_to_reactant_xyz(
    smiles: str | Sequence[str],
    *,
    seed: int = 42,
    validate: bool = True,
    gap: float = DEFAULT_FRAGMENT_GAP,
    max_attempts: int = 200,
    comment: str | None = None,
    pose: str = "separated",
) -> str:
    """Convert one or more SMILES into a single combined reactant XYZ frame.

    Accepts either a list of SMILES or a single dot-separated string
    (``"C=CC=C.C=C"``). Each molecule is embedded independently, then placed
    along the +x axis with its centroid separated from the previous fragment by
    ``gap`` Angstrom of clear space (sum of fragment radii + gap). Atoms are
    written as **contiguous per-fragment blocks** so the reactant never has the
    interleaved multi-fragment numbering that trips pyGSM's ``get_hybrid_indices``.

    With ``pose="contact"`` the molecules are instead docked at reactive
    contact (see :func:`_contact_reactant_xyz`); ``gap`` is then unused.

    For a single molecule this is equivalent to :func:`smiles_to_xyz`.
    """
    if pose not in FRAGMENT_POSES:
        raise ValueError(f"pose must be one of {FRAGMENT_POSES}, got {pose!r}")
    if isinstance(smiles, str):
        fragments = [s.strip() for s in smiles.split(".") if s.strip()]
    else:
        fragments = [s.strip() for part in smiles for s in str(part).split(".") if s.strip()]
    if not fragments:
        raise SmilesConversionError("No SMILES fragments provided.")

    if validate:
        for frag in fragments:
            validate_domain(frag, raise_on_error=True)

    if len(fragments) == 1:
        return smiles_to_xyz(
            fragments[0], seed=seed, validate=False, max_attempts=max_attempts,
            comment=comment if comment is not None else fragments[0],
        )

    if pose == "contact":
        return _contact_reactant_xyz(
            fragments, seed=seed, max_attempts=max_attempts, comment=comment
        )

    all_symbols: list[str] = []
    all_coords: list[np.ndarray] = []
    cursor_x = 0.0  # x-position for the centroid of the next fragment
    prev_radius = 0.0
    for i, frag in enumerate(fragments):
        # Deterministic but distinct seed per fragment.
        mol = _embed_3d(frag, seed=seed + i, max_attempts=max_attempts)
        symbols, coords = _mol_to_symbols_coords(mol)
        coords = coords - coords.mean(axis=0)  # center at origin
        radius = _fragment_radius(coords)
        if i > 0:
            cursor_x += prev_radius + gap + radius
        coords = coords + np.array([cursor_x, 0.0, 0.0])
        all_symbols.extend(symbols)           # contiguous block for this fragment
        all_coords.append(coords)
        prev_radius = radius

    coords = np.vstack(all_coords)
    default_comment = " + ".join(fragments) + " (ReactIP reactant, contiguous fragments)"
    return _format_xyz(all_symbols, coords, comment if comment is not None else default_comment)


# ---------------------------------------------------------------------------
# Reactive-contact placement for multi-molecule input (pose="contact")
# ---------------------------------------------------------------------------
# With pose="separated" (the default) molecules sit DEFAULT_FRAGMENT_GAP apart
# in arbitrary orientations. That suits a targeted search, but a sampled search
# then starts with the reactive atoms 5-7 A apart and often facing away, so the
# driving coordinates it needs are never generated (seen in the GUI on acetyl
# chloride + water). pose="contact" docks each later molecule onto the ones
# already placed, the way the rxn_sogan benchmark poses its cases by hand:
# the most electrophilic heavy atom on one side (highest Gasteiger charge) is
# put CONTACT_DISTANCE from the most nucleophilic heavy atom on the other
# (lowest charge); when the nucleophile carries an H, that H is turned toward a
# heteroatom neighbour of the electrophile (RELAY_DISTANCE, a proton relay);
# every other pair is kept near van der Waals contact or farther.
FRAGMENT_POSES: tuple[str, ...] = ("separated", "contact")
CONTACT_DISTANCE: float = 2.8
RELAY_DISTANCE: float = 2.05
_VDW_RADII = {"H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47, "S": 1.80, "Cl": 1.75, "Br": 1.85}


def _hard_floor(a: str, b: str) -> float:
    """Closest allowed non-bonded contact (same floors as the benchmark poses)."""
    if a == "H" and b == "H":
        return 1.25
    if a == "H" or b == "H":
        return 1.55
    return 2.20


def _fragment_info(mol) -> dict:
    """Symbols, centred coordinates, Gasteiger charges and neighbour lists."""
    Chem, _ = _require_rdkit()
    from rdkit.Chem import rdPartialCharges

    symbols, coords = _mol_to_symbols_coords(mol)
    work = Chem.Mol(mol)
    rdPartialCharges.ComputeGasteigerCharges(work)
    charges = np.nan_to_num(
        np.array([a.GetDoubleProp("_GasteigerCharge") for a in work.GetAtoms()], dtype=float)
    )
    neighbors = [[n.GetIdx() for n in atom.GetNeighbors()] for atom in mol.GetAtoms()]
    return {
        "symbols": symbols,
        "coords": coords - coords.mean(axis=0),
        "charges": charges,
        "neighbors": neighbors,
    }


def _merge_info(a: dict, b: dict) -> dict:
    offset = len(a["symbols"])
    return {
        "symbols": a["symbols"] + b["symbols"],
        "coords": np.vstack([a["coords"], b["coords"]]),
        "charges": np.concatenate([a["charges"], b["charges"]]),
        "neighbors": a["neighbors"] + [[n + offset for n in nb] for nb in b["neighbors"]],
    }


def _reactive_pair(fixed: dict, mobile: dict) -> tuple[int, int]:
    """(fixed atom, mobile atom) with the largest Gasteiger charge difference."""

    def heavy(side):
        idx = [i for i, sym in enumerate(side["symbols"]) if sym != "H"]
        return idx or list(range(len(side["symbols"])))

    best = None
    for i in heavy(fixed):
        for j in heavy(mobile):
            diff = abs(fixed["charges"][i] - mobile["charges"][j])
            if best is None or diff > best[0] + 1e-12:
                best = (diff, i, j)
    return best[1], best[2]


def _relay_pairs(fixed: dict, mobile: dict, i: int, j: int) -> list[tuple[int, int]]:
    """(fixed, mobile) pairs: an H on the nucleophile and a heteroatom on the electrophile."""
    electrophile_is_fixed = fixed["charges"][i] >= mobile["charges"][j]
    e_side, e, n_side, n = (fixed, i, mobile, j) if electrophile_is_fixed else (mobile, j, fixed, i)
    hydrogens = [h for h in n_side["neighbors"][n] if n_side["symbols"][h] == "H"]
    acceptors = [x for x in e_side["neighbors"][e] if e_side["symbols"][x] not in ("C", "H")]
    return [
        (x, h) if electrophile_is_fixed else (h, x)
        for h in hydrogens
        for x in acceptors
    ]


def _random_rotations(seed: int, n: int = 180) -> np.ndarray:
    """``n`` uniformly random rotation matrices (unit quaternions), deterministic."""
    q = np.random.default_rng(seed).normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        1,
    )


def _sphere_directions(n: int = 180) -> np.ndarray:
    """``n`` near-uniform unit vectors (Fibonacci sphere)."""
    golden = math.pi * (3.0 - math.sqrt(5.0))
    k = np.arange(n) + 0.5
    z = 1.0 - 2.0 * k / n
    r = np.sqrt(np.clip(1.0 - z * z, 0.0, None))
    return np.stack([r * np.cos(golden * np.arange(n)), r * np.sin(golden * np.arange(n)), z], -1)


def _dock(fixed: dict, mobile: dict, seed: int):
    """Place ``mobile`` against ``fixed``; returns (coords, anchor pair, relay pairs)."""
    i, j = _reactive_pair(fixed, mobile)
    relay = _relay_pairs(fixed, mobile, i, j)
    fs, ms = fixed["symbols"], mobile["symbols"]
    hard = np.array([[_hard_floor(a, b) for b in ms] for a in fs])
    soft = np.array(
        [[0.9 * (_VDW_RADII.get(a, 1.7) + _VDW_RADII.get(b, 1.7)) for b in ms] for a in fs]
    )
    free = np.ones(hard.shape, dtype=bool)
    for pair in [(i, j), *relay]:
        free[pair] = False
    rotations, directions = _random_rotations(seed), _sphere_directions()
    best_score, best = math.inf, None
    for k in range(2 * max(len(rotations), len(directions))):
        trial = mobile["coords"] @ rotations[k % len(rotations)].T
        target = fixed["coords"][i] + directions[(k * 37) % len(directions)] * CONTACT_DISTANCE
        trial = trial + (target - trial[j])
        d = np.linalg.norm(fixed["coords"][:, None, :] - trial[None, :, :], axis=-1)
        score = 100.0 * float(np.sum(np.clip(hard - d, 0.0, None)[free] ** 2))
        score += 10.0 * float(np.sum(np.clip(soft - d, 0.0, None)[free] ** 2))
        if relay:
            score += 10.0 * (min(d[p] for p in relay) - RELAY_DISTANCE) ** 2
        if score < best_score:
            best_score, best = score, trial
    return best, (i, j), relay


def _contact_reactant_xyz(
    fragments: Sequence[str], *, seed: int, max_attempts: int, comment: str | None
) -> str:
    """Multi-molecule reactant with each later molecule docked at reactive contact.

    Molecules keep their input order as contiguous atom blocks and use the same
    per-fragment embeddings as pose="separated"; only their placement differs.
    The XYZ comment records the docked pairs (1-based atom numbers).
    """
    infos = [
        _fragment_info(_embed_3d(frag, seed=seed + k, max_attempts=max_attempts))
        for k, frag in enumerate(fragments)
    ]
    placed = infos[0]
    notes: list[str] = []

    def label(side, idx, offset=0):
        return f"{side['symbols'][idx]}{offset + idx + 1}"

    for k, mobile in enumerate(infos[1:], start=1):
        coords, (i, j), relay = _dock(placed, mobile, seed=seed + 1000 * k)
        offset = len(placed["symbols"])
        dist = lambda a, b: float(np.linalg.norm(placed["coords"][a] - coords[b]))  # noqa: E731
        notes.append(f"{label(placed, i)}-{label(mobile, j, offset)} {dist(i, j):.2f}")
        if relay:
            a, b = min(relay, key=lambda pair: dist(*pair))
            notes.append(f"{label(placed, a)}-{label(mobile, b, offset)} {dist(a, b):.2f}")
        placed = _merge_info(placed, dict(mobile, coords=coords))

    default_comment = (
        " + ".join(fragments)
        + " (ReactIP reactant, contiguous fragments; contact pose "
        + ", ".join(notes)
        + " A)"
    )
    return _format_xyz(
        placed["symbols"], placed["coords"], comment if comment is not None else default_comment
    )


# ---------------------------------------------------------------------------
# 3D geometry -> SMILES  (for GUI product labels; see Q5)
# ---------------------------------------------------------------------------
def xyz_to_smiles(
    xyz: str | Path,
    *,
    charge: int = 0,
    canonical: bool = True,
    with_hs: bool = False,
) -> str:
    """Perceive bonds from a 3D geometry and return a SMILES label.

    Uses RDKit ``DetermineBonds`` (connectivity + bond orders from coordinates).
    Accepts an XYZ file path or an XYZ text block.

    NOTE: bond perception is a heuristic and can be ambiguous for strained or
    partial-bond geometries (e.g. a transition state). Treat the returned SMILES
    as a *display label*, not ground truth. Raises :class:`SmilesConversionError`
    if perception fails (e.g. on a TS-like geometry).
    """
    Chem, _ = _require_rdkit()
    from rdkit.Chem import rdDetermineBonds

    text = Path(xyz).read_text() if _looks_like_path(xyz) else str(xyz)
    mol = Chem.MolFromXYZBlock(text)
    if mol is None:
        raise SmilesConversionError("RDKit could not read the XYZ block.")
    try:
        rdDetermineBonds.DetermineBonds(mol, charge=int(charge))
    except Exception as exc:
        raise SmilesConversionError(
            f"RDKit bond perception failed (geometry may be a TS / partial-bond "
            f"structure): {exc}"
        ) from exc
    if not with_hs:
        mol = Chem.RemoveHs(mol)
    return Chem.MolToSmiles(mol, canonical=canonical)


def _looks_like_path(value) -> bool:
    if isinstance(value, Path):
        return True
    if isinstance(value, str):
        # An XYZ block starts with an integer atom count; a path does not span lines.
        return "\n" not in value.strip() and Path(value).exists()
    return False


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="reactip.smiles",
        description="Convert SMILES <-> XYZ for ReactIP (with MLIP-domain checks).",
    )
    p.add_argument(
        "input",
        help="SMILES (single, or dot-separated for multiple molecules), or an XYZ "
        "file path when --to-smiles is set.",
    )
    p.add_argument("-o", "--output", default=None, help="Output XYZ path (default: stdout).")
    p.add_argument("--to-smiles", action="store_true", help="Reverse mode: XYZ -> SMILES.")
    p.add_argument("--seed", type=int, default=42, help="ETKDG random seed (deterministic).")
    p.add_argument("--gap", type=float, default=DEFAULT_FRAGMENT_GAP,
                   help="Clear separation (A) between fragments for multi-molecule input.")
    p.add_argument("--pose", choices=FRAGMENT_POSES, default="separated",
                   help="Placement of multiple molecules: separated by --gap, or docked at reactive contact.")
    p.add_argument("--charge", type=int, default=0, help="Total charge for --to-smiles bond perception.")
    p.add_argument("--no-validate", action="store_true", help="Skip the MLIP-domain check.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_cli().parse_args(argv)
    if args.to_smiles:
        smi = xyz_to_smiles(args.input, charge=args.charge)
        print(smi)
        return 0

    xyz_text = smiles_to_reactant_xyz(
        args.input, seed=args.seed, validate=not args.no_validate, gap=args.gap,
        pose=args.pose,
    )
    if args.output:
        Path(args.output).write_text(xyz_text)
        n_atoms = xyz_text.splitlines()[0]
        print(f"Wrote {args.output} ({n_atoms} atoms)")
    else:
        sys.stdout.write(xyz_text)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
