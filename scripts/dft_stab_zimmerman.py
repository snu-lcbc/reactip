"""Wavefunction-stability sweep for the Zimmerman wB97X-3c validation set.

The energetic validation (``scripts/dft_validate_zimmerman.py``) computes
closed-shell (RKS) wB97X-3c single-points on the MLIP reactant/TS/product
geometries of every TS-bearing benchmark reaction. Because the MLIP TS is a
saddle on the *MLIP* surface, the DFT wavefunction at that geometry can be
RKS-unstable, inflating the apparent barrier and contaminating the measured
MLIP barrier bias. This harness re-runs all three single-points per reaction
with ORCA's stability analysis (``STABPerform`` +
``STABRestartUHFifUnstable``): stable cases reproduce the RKS energy, unstable
cases relax to the broken-symmetry UKS energy — giving a stability-corrected
reference for every reaction.

Usage (prep is I/O only; run the sbatch on the cluster; collect is I/O only)::

    python scripts/dft_stab_zimmerman.py prep \
        --dft-root runs/zimmerman_dft --out runs/zimmerman_dft_stab_full
    sbatch --array=0-23 scripts/slurm/dft_stab_zimmerman.sbatch
    python scripts/dft_stab_zimmerman.py collect \
        --dft-root runs/zimmerman_dft --out runs/zimmerman_dft_stab_full
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

HARTREE_TO_KCAL = 627.5094740631

# Serial deliberately (no %pal): these single points are MPI-startup-bound,
# and mpirun/PMIX fails fatally on some CPU nodes with TMPDIR on shared /home.
STAB_HEADER = """! wB97X-3c
%maxcore 3000
%scf
 MaxIter 300
 STABPerform true
 STABRestartUHFifUnstable true
end
"""

GEOMS = ("reactant", "ts", "product")


def _extract_xyz_block(inp_path: Path) -> str | None:
    """Return the '* xyz ... *' block of an existing ORCA input verbatim."""
    lines = inp_path.read_text().splitlines()
    start = next((i for i, l in enumerate(lines) if l.strip().lower().startswith("* xyz")), None)
    if start is None:
        return None
    end = next((i for i in range(start + 1, len(lines)) if lines[i].strip() == "*"), None)
    if end is None:
        return None
    return "\n".join(lines[start : end + 1]) + "\n"


def prep(dft_root: Path, out_root: Path) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    case_dirs = sorted(
        d for d in dft_root.iterdir() if d.is_dir() and (d / "ts.inp").exists()
    )
    task_ids = []
    for case in case_dirs:
        dest = out_root / case.name
        dest.mkdir(exist_ok=True)
        wrote_any = False
        for geom in GEOMS:
            src = case / f"{geom}.inp"
            if not src.exists():
                continue
            block = _extract_xyz_block(src)
            if block is None:
                print(f"[warn] {src}: no coordinate block found; skipped")
                continue
            (dest / f"{geom}.inp").write_text(STAB_HEADER + block)
            wrote_any = True
        if wrote_any:
            task_ids.append(case.name)
    (out_root / "tasks.txt").write_text("\n".join(task_ids) + "\n")
    print(f"[prep] {len(task_ids)} reactions -> {out_root}/tasks.txt")
    print(f"[prep] submit with: sbatch --array=0-{len(task_ids) - 1} "
          f"scripts/slurm/dft_stab_zimmerman.sbatch")


def _parse_out(out_path: Path) -> dict:
    """Parse stability verdict(s) and the final single-point energy."""
    rec: dict = {
        "exists": out_path.exists(),
        "rks_unstable": None,
        "final_stable": None,
        "energy_hartree": None,
        "terminated_normally": False,
    }
    if not out_path.exists():
        return rec
    text = out_path.read_text(errors="replace")
    # Verdict lines (in order). The echoed input's 'STABRestartUHFifUnstable'
    # never matches these full sentences.
    unstable_seen = "indicates that the wavefunction is unstable" in text
    stable_seen = "shows that the wavefunction is stable" in text
    rec["rks_unstable"] = unstable_seen
    rec["final_stable"] = stable_seen
    for line in reversed(text.splitlines()):
        if "FINAL SINGLE POINT ENERGY" in line:
            rec["energy_hartree"] = float(line.split()[-1])
            break
    rec["terminated_normally"] = "ORCA TERMINATED NORMALLY" in text
    return rec


def _stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mae": statistics.fmean(abs(v) for v in values),
        "bias": statistics.fmean(values),
        "median_abs": statistics.median(abs(v) for v in values),
    }


def collect(dft_root: Path, out_root: Path) -> None:
    baseline = json.loads((dft_root / "dft_energies.json").read_text())
    base_rows = {row["id"]: row for row in baseline["rows"]}

    rows = []
    for rid in (out_root / "tasks.txt").read_text().split():
        case = out_root / rid
        geoms = {g: _parse_out(case / f"{g}.out") for g in GEOMS}
        row: dict = {"id": rid, **{f"{g}_{k}": v for g, r in geoms.items() for k, v in r.items()}}
        e_r = geoms["reactant"]["energy_hartree"]
        e_t = geoms["ts"]["energy_hartree"]
        e_p = geoms["product"]["energy_hartree"]
        if e_r is not None and e_t is not None:
            row["dft_barrier_kcal_stab"] = (e_t - e_r) * HARTREE_TO_KCAL
        if e_r is not None and e_p is not None:
            row["dft_delta_e_kcal_stab"] = (e_p - e_r) * HARTREE_TO_KCAL
        base = base_rows.get(rid, {})
        row["mlip_ts_energy_kcal"] = base.get("mlip_ts_energy_kcal")
        row["mlip_delta_e_kcal"] = base.get("mlip_delta_e_kcal")
        row["dft_barrier_kcal_rks"] = base.get("dft_barrier_kcal")
        row["dft_delta_e_kcal_rks"] = base.get("dft_delta_e_kcal")
        row["any_geom_rks_unstable"] = any(g["rks_unstable"] for g in geoms.values() if g["exists"])
        if row.get("dft_barrier_kcal_stab") is not None and row["mlip_ts_energy_kcal"] is not None:
            row["barrier_error_kcal_stab"] = row["mlip_ts_energy_kcal"] - row["dft_barrier_kcal_stab"]
        if row.get("dft_delta_e_kcal_stab") is not None and row["mlip_delta_e_kcal"] is not None:
            row["delta_e_error_kcal_stab"] = row["mlip_delta_e_kcal"] - row["dft_delta_e_kcal_stab"]
        rows.append(row)

    n_ts_unstable = sum(1 for r in rows if r.get("ts_rks_unstable"))
    barrier_err_all = [r["barrier_error_kcal_stab"] for r in rows if "barrier_error_kcal_stab" in r]
    barrier_err_stable = [
        r["barrier_error_kcal_stab"] for r in rows
        if "barrier_error_kcal_stab" in r and not r.get("any_geom_rks_unstable")
    ]
    delta_err_all = [r["delta_e_error_kcal_stab"] for r in rows if "delta_e_error_kcal_stab" in r]

    summary = {
        "method": "wB97X-3c + STABPerform/STABRestartUHFifUnstable (ORCA 6.1.1)",
        "n_reactions": len(rows),
        "n_ts_rks_unstable": n_ts_unstable,
        "n_reactant_rks_unstable": sum(1 for r in rows if r.get("reactant_rks_unstable")),
        "n_product_rks_unstable": sum(1 for r in rows if r.get("product_rks_unstable")),
        "barrier_error_vs_stability_corrected_ref": _stats(barrier_err_all),
        "barrier_error_all_geoms_rks_stable_subset": _stats(barrier_err_stable),
        "delta_e_error_vs_stability_corrected_ref": _stats(delta_err_all),
        "rows": rows,
    }
    out_json = out_root / "stab_energies.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"[collect] {len(rows)} reactions -> {out_json}")
    print(f"  TS RKS-unstable          : {n_ts_unstable}/{len(rows)}")
    print(f"  barrier err (corr. ref)  : {summary['barrier_error_vs_stability_corrected_ref']}")
    print(f"  barrier err (stable-only): {summary['barrier_error_all_geoms_rks_stable_subset']}")
    print(f"  delta_e err (corr. ref)  : {summary['delta_e_error_vs_stability_corrected_ref']}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["prep", "collect"])
    ap.add_argument("--dft-root", default="runs/zimmerman_dft")
    ap.add_argument("--out", default="runs/zimmerman_dft_stab_full")
    args = ap.parse_args(argv)
    dft_root = Path(args.dft_root).resolve()
    out_root = Path(args.out).resolve()
    if args.mode == "prep":
        prep(dft_root, out_root)
    else:
        collect(dft_root, out_root)


if __name__ == "__main__":
    sys.exit(main())
