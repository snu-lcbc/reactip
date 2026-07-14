"""DFT energetic validation of the ReactIP SE-GSM benchmark (ORCA wB97X-3c).

The Zimmerman SI gives only an absolute TS energy (UB3LYP/6-31G**) and no
reactant/product energies, so a *reference activation barrier* cannot be formed
from the dataset.  Instead we validate the MLIP energetics directly against the
model's own training reference method, wB97X-3c, by running single-point
energies on the exact geometries the search produced:

    reactant node 0  (from opt_converged_000.xyz)   -> E_react
    TSnode_0.xyz     (the Hessian-verified saddle)   -> E_TS
    reactip_product.xyz (the relaxed product node)   -> E_prod

The MLIP already reports, relative to the reactant node, the forward barrier
``ts_energy`` (= E_TS) and the reaction energy ``delta_e`` (= E_prod).  Running
wB97X-3c at the *same* three geometries gives the reference

    dft_barrier = 627.509 * (E_TS  - E_react)
    dft_delta_e = 627.509 * (E_prod - E_react)

so a barrier/ΔE parity (MLIP vs wB97X-3c, identical geometries) measures the
potential's energy fidelity with no geometry mismatch confounding it.

Two stages (prep runs anywhere with plain Python; collect too — only the ORCA
single-points in between need the cluster):

    # 1. write one ORCA input per geometry under runs/zimmerman_dft/<id>/
    python scripts/dft_validate_zimmerman.py prep \
        --run-dir runs/zimmerman_benchmark --out runs/zimmerman_dft --nproc 8

    # 2. (Slurm) run ORCA on every input          -> *.out
    sbatch scripts/slurm/dft_validate_zimmerman.sbatch

    # 3. parse energies -> runs/zimmerman_dft/dft_energies.json
    python scripts/dft_validate_zimmerman.py collect --out runs/zimmerman_dft
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HARTREE_TO_KCAL = 627.5094740631

# --------------------------------------------------------------------------- #
# Minimal, dependency-free XYZ handling (no ASE — prep must run on the login node)
# --------------------------------------------------------------------------- #
Atom = tuple[str, float, float, float]


def read_xyz_single(path: Path) -> list[Atom]:
    """Read a single-geometry .xyz (natoms / comment / atom lines)."""
    lines = path.read_text().splitlines()
    n = int(lines[0].split()[0])
    atoms: list[Atom] = []
    for ln in lines[2:2 + n]:
        p = ln.split()
        atoms.append((p[0], float(p[1]), float(p[2]), float(p[3])))
    return atoms


def read_xyz_frames(path: Path) -> list[list[Atom]]:
    """Read a multi-frame trajectory; tolerates a leading Molden header."""
    lines = path.read_text().splitlines()
    # Skip any "[Molden Format]" / "[Geometries] (XYZ)" preamble: advance to the
    # first line that is a bare integer (the first frame's atom count).
    i = 0
    while i < len(lines) and not lines[i].strip().isdigit():
        i += 1
    frames: list[list[Atom]] = []
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        if not lines[i].strip().isdigit():
            break
        n = int(lines[i].strip())
        atoms = []
        for ln in lines[i + 2:i + 2 + n]:
            p = ln.split()
            if len(p) >= 4:
                atoms.append((p[0], float(p[1]), float(p[2]), float(p[3])))
        if len(atoms) == n:
            frames.append(atoms)
        i += 2 + n
    return frames


def write_orca_input(path: Path, atoms: list[Atom], *, method: str, nproc: int,
                     charge: int = 0, mult: int = 1) -> None:
    body = [
        f"! {method}",
        "%maxcore 3000",
        "%scf",
        " MaxIter 300",
        "end",
        f"%pal nproc {nproc} end",
        f"* xyz {charge} {mult}",
    ]
    for el, x, y, z in atoms:
        body.append(f"  {el:<3s} {x:>14.8f} {y:>14.8f} {z:>14.8f}")
    body.append("*")
    path.write_text("\n".join(body) + "\n")


# --------------------------------------------------------------------------- #
# prep
# --------------------------------------------------------------------------- #
def cmd_prep(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    records = []
    for jsonl in sorted(run_dir.glob("_shard_*.jsonl")):
        for line in jsonl.read_text().splitlines():
            if line.strip():
                records.append(json.loads(line))
    by_id = {r.get("id"): r for r in records}
    records = [by_id[k] for k in sorted(by_id)]

    manifest = []
    prepared = 0
    for r in records:
        rid = r.get("id")
        if not r.get("has_ts"):
            continue
        case = run_dir / rid
        ts_xyz = case / "TSnode_0.xyz"
        prod_xyz = case / "reactip_product.xyz"
        traj = case / "opt_converged_000.xyz"
        if not (ts_xyz.exists() and prod_xyz.exists() and traj.exists()):
            print(f"[skip] {rid}: missing geometry file(s)")
            continue
        try:
            frames = read_xyz_frames(traj)
            r_node = int(r.get("reactant_node") or 0)
            reactant = frames[r_node] if r_node < len(frames) else frames[0]
            ts = read_xyz_single(ts_xyz)
            product = read_xyz_single(prod_xyz)
        except Exception as exc:  # noqa: BLE001
            print(f"[skip] {rid}: parse error {exc.__class__.__name__}: {exc}")
            continue
        if not (len(reactant) == len(ts) == len(product)):
            print(f"[skip] {rid}: atom-count mismatch R{len(reactant)}/TS{len(ts)}/P{len(product)}")
            continue

        d = out / rid
        d.mkdir(parents=True, exist_ok=True)
        for name, atoms in (("reactant", reactant), ("ts", ts), ("product", product)):
            write_orca_input(d / f"{name}.inp", atoms, method=args.method,
                             nproc=args.nproc, charge=0, mult=1)
        manifest.append({
            "id": rid,
            "formula": r.get("formula"),
            "n_atoms": r.get("n_atoms"),
            "mlip_ts_energy_kcal": r.get("ts_energy"),
            "mlip_delta_e_kcal": r.get("delta_e"),
            "ts_is_first_order_saddle": r.get("ts_is_first_order_saddle"),
            "product_bond_match": r.get("product_bond_match"),
            "ts_rmsd_heavy_angstrom": r.get("ts_rmsd_heavy_angstrom"),
        })
        prepared += 1

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / "tasks.txt").write_text("\n".join(m["id"] for m in manifest) + "\n")
    print(f"[prep] {prepared} reactions prepared under {out}")
    print(f"[prep] method={args.method} nproc={args.nproc}  "
          f"({3 * prepared} single-points; array size {prepared})")


# --------------------------------------------------------------------------- #
# collect
# --------------------------------------------------------------------------- #
_E_RE = re.compile(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)")


def _final_energy(out_file: Path) -> float | None:
    if not out_file.exists():
        return None
    matches = _E_RE.findall(out_file.read_text())
    return float(matches[-1]) if matches else None


def cmd_collect(args: argparse.Namespace) -> None:
    out = Path(args.out).resolve()
    manifest = json.loads((out / "manifest.json").read_text())

    rows = []
    n_ok = 0
    for m in manifest:
        rid = m["id"]
        d = out / rid
        e_r = _final_energy(d / "reactant.out")
        e_ts = _final_energy(d / "ts.out")
        e_p = _final_energy(d / "product.out")
        row = dict(m)
        row["dft_E_reactant_hartree"] = e_r
        row["dft_E_ts_hartree"] = e_ts
        row["dft_E_product_hartree"] = e_p
        if None not in (e_r, e_ts):
            row["dft_barrier_kcal"] = (e_ts - e_r) * HARTREE_TO_KCAL
        if None not in (e_r, e_p):
            row["dft_delta_e_kcal"] = (e_p - e_r) * HARTREE_TO_KCAL
        # signed errors (MLIP - DFT)
        if row.get("dft_barrier_kcal") is not None and m.get("mlip_ts_energy_kcal") is not None:
            row["barrier_error_kcal"] = m["mlip_ts_energy_kcal"] - row["dft_barrier_kcal"]
        if row.get("dft_delta_e_kcal") is not None and m.get("mlip_delta_e_kcal") is not None:
            row["delta_e_error_kcal"] = m["mlip_delta_e_kcal"] - row["dft_delta_e_kcal"]
        if row.get("dft_barrier_kcal") is not None:
            n_ok += 1
        rows.append(row)

    def _stat(key, fn):
        vs = [r[key] for r in rows if r.get(key) is not None]
        return fn(vs) if vs else None

    import statistics as _st
    _mae = lambda key: _stat(key, lambda vs: sum(abs(v) for v in vs) / len(vs))
    _bias = lambda key: _stat(key, lambda vs: sum(vs) / len(vs))  # mean signed (MLIP − DFT)
    _medae = lambda key: _stat(key, lambda vs: _st.median([abs(v) for v in vs]))  # robust

    summary = {
        "method": args.method,
        "n_reactions": len(rows),
        "n_with_dft_barrier": n_ok,
        "barrier_mae_kcal": _mae("barrier_error_kcal"),
        "delta_e_mae_kcal": _mae("delta_e_error_kcal"),
        "barrier_bias_kcal": _bias("barrier_error_kcal"),   # systematic offset, signed
        "delta_e_bias_kcal": _bias("delta_e_error_kcal"),
        "barrier_medae_kcal": _medae("barrier_error_kcal"),  # outlier-robust
        "delta_e_medae_kcal": _medae("delta_e_error_kcal"),
        "rows": rows,
    }
    (out / "dft_energies.json").write_text(json.dumps(summary, indent=2))
    print(f"[collect] {n_ok}/{len(rows)} reactions with a DFT barrier")
    if summary["barrier_mae_kcal"] is not None:
        print(f"[collect] barrier  MAE={summary['barrier_mae_kcal']:.1f}  "
              f"bias={summary['barrier_bias_kcal']:+.1f}  medAE={summary['barrier_medae_kcal']:.1f} kcal/mol")
        print(f"[collect] ΔE       MAE={summary['delta_e_mae_kcal']:.1f}  "
              f"bias={summary['delta_e_bias_kcal']:+.1f}  medAE={summary['delta_e_medae_kcal']:.1f} kcal/mol")
    print(f"[collect] -> {out / 'dft_energies.json'}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prep", help="write ORCA inputs from MLIP node geometries")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--method", default="wB97X-3c")
    p.add_argument("--nproc", type=int, default=8)
    p.set_defaults(func=cmd_prep)

    p = sub.add_parser("collect", help="parse ORCA outputs -> dft_energies.json")
    p.add_argument("--out", required=True)
    p.add_argument("--method", default="wB97X-3c")
    p.set_defaults(func=cmd_collect)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
