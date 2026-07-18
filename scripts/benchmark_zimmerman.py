"""Benchmark ReactIP-driven SE-GSM on the Zimmerman 2013 reaction set.

For each reaction directory (``reactant.xyz`` + ``ISOMERS0001`` + DFT reference
``product.xyz``/``ts.xyz``), run a single-ended growing-string search on the
ReactIP MLIP surface, verify the located transition state with a
finite-difference Hessian (one imaginary mode == first-order saddle), and score
the result against the published DFT references:

  * did SE-GSM find a unique TS (single energy peak)?
  * is that TS a verified first-order saddle (exactly one imaginary frequency)?
  * how close is the ReactIP TS geometry to the DFT TS (Kabsch RMSD)?
  * does the product ReactIP relaxes into match the DFT product bond graph?
  * MLIP barrier / reaction energy, and wall-clock time.

The model is loaded once and reused across every reaction in the shard. Each
reaction is bounded by a wall-clock timeout so one pathological search cannot
stall the shard; a timeout is recorded as a runtime error and the loop
continues.

Run from the ``reactip/`` repository root::

    python scripts/benchmark_zimmerman.py \
        --model models/model_e1f9_l2_f32.nequip.zip \
        --dataset ../growth_string_method/gsm_reaction_dataset \
        --out runs/zimmerman_benchmark \
        --shard-index 0 --shard-count 10 --device cuda
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import signal
import sys
import traceback
from pathlib import Path
from time import perf_counter

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# Reuse the production single-run reporting path (chdir, model reuse, verify_ts,
# summary.json, graceful error capture) and the bond-graph helpers.
from run_se_gsm import run_with_reporting, _write_product_xyz_from_summary  # noqa: E402
from reactip.defaults import DEFAULT_MAX_ABS_ENERGY, DEFAULT_MAX_FORCE  # noqa: E402
from reactip.sampling import bond_signature, count_bond_changes  # noqa: E402

CHEMICAL_SYMBOLS = ("H", "C", "N", "O", "F", "S", "Cl", "Br")


class XTBAdapterCalculator:
    """ReactIPCalculator-compatible adapter over GFN2-xTB (xtb-python).

    Implements the one method the ReactIPLoT boundary uses —
    ``calculate(atoms) -> {"energy": eV, "forces": eV/A}`` — plus the same
    non-finite/threshold guards as ``ReactIPCalculator._validate``, so SE-GSM,
    finite-difference TS verification, and every downstream benchmark metric
    run unchanged on the semiempirical baseline engine.
    """

    def __init__(
        self,
        method: str = "GFN2-xTB",
        max_force: float = DEFAULT_MAX_FORCE,
        max_abs_energy: float = DEFAULT_MAX_ABS_ENERGY,
    ) -> None:
        from xtb.ase.calculator import XTB

        self.method = method
        self._max_force = max_force
        self._max_abs_energy = max_abs_energy
        self._xtb_cls = XTB

    def calculate(self, atoms=None, properties=None, system_changes=None) -> dict:
        from ase.calculators.calculator import CalculationFailed

        work = atoms.copy()
        # Fresh xtb calculator per point: xtb-python caches the previous
        # geometry's wavefunction and can hard-fail on large geometry jumps.
        work.calc = self._xtb_cls(method=self.method)
        try:
            energy = float(work.get_potential_energy())
            forces = np.asarray(work.get_forces(), dtype=float)
        except _ReactionTimeout:
            raise  # the per-reaction SIGALRM must reach the harness untouched
        except Exception as exc:
            raise CalculationFailed(
                f"{self.method} single point failed: {exc.__class__.__name__}: {exc}"
            ) from exc
        if not math.isfinite(energy):
            raise CalculationFailed(f"{self.method}: energy is not finite ({energy})")
        if self._max_abs_energy is not None and abs(energy) > self._max_abs_energy:
            raise CalculationFailed(
                f"{self.method}: |energy| = {abs(energy):.1f} exceeds threshold "
                f"{self._max_abs_energy}"
            )
        if not np.all(np.isfinite(forces)):
            raise CalculationFailed(f"{self.method}: forces contain NaN or Inf")
        if self._max_force is not None:
            fmax = float(np.max(np.abs(forces)))
            if fmax > self._max_force:
                raise CalculationFailed(
                    f"{self.method}: max force component = {fmax:.1f} exceeds "
                    f"threshold {self._max_force}"
                )
        return {"energy": energy, "forces": forces}


class _ReactionTimeout(Exception):
    """Raised by the SIGALRM handler to bound a single SE-GSM search."""


def _alarm_handler(signum, frame):  # noqa: ARG001
    raise _ReactionTimeout("per-reaction wall-clock timeout reached")


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def _read_xyz(path: str | Path) -> tuple[list[str], np.ndarray]:
    import ase.io

    atoms = ase.io.read(str(path))
    return list(atoms.get_chemical_symbols()), np.asarray(atoms.get_positions(), dtype=float)


def _kabsch_rmsd(p: np.ndarray, q: np.ndarray) -> float:
    """Minimal-RMSD after optimal rigid-body alignment of p onto q."""
    pc = p - p.mean(axis=0)
    qc = q - q.mean(axis=0)
    h = pc.T @ qc
    u, _s, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    p_rot = pc @ rot.T
    return float(np.sqrt(np.mean(np.sum((p_rot - qc) ** 2, axis=1))))


def _compare_ts_geometry(reactip_ts: str | Path, reference_ts: str | Path) -> dict:
    """Align the ReactIP TS to the DFT reference TS; return all/heavy-atom RMSD."""
    try:
        sym_a, xyz_a = _read_xyz(reactip_ts)
        sym_b, xyz_b = _read_xyz(reference_ts)
    except Exception as exc:
        return {"ts_rmsd_error": f"{exc.__class__.__name__}: {exc}"}
    if len(sym_a) != len(sym_b):
        return {"ts_rmsd_error": f"atom-count mismatch {len(sym_a)} vs {len(sym_b)}"}
    if sym_a != sym_b:
        return {"ts_rmsd_error": "atom-ordering/element mismatch between ReactIP and reference TS"}
    out = {"ts_rmsd_all_angstrom": _kabsch_rmsd(xyz_a, xyz_b)}
    heavy = np.array([s != "H" for s in sym_a])
    if heavy.sum() >= 3:
        out["ts_rmsd_heavy_angstrom"] = _kabsch_rmsd(xyz_a[heavy], xyz_b[heavy])
    return out


def _compare_product(
    reactip_product: str | Path,
    reference_product: str | Path,
    reactant: str | Path,
    *,
    scale: float = 1.20,
) -> dict:
    """Compare ReactIP's relaxed product to the DFT product by bond graph."""
    out: dict = {}
    try:
        sig_rip = bond_signature(reactip_product, scale=scale)
        sig_ref = bond_signature(reference_product, scale=scale)
        out["product_bond_match"] = bool(tuple(sig_rip) == tuple(sig_ref))
        added, removed = count_bond_changes(reference_product, reactip_product, scale=scale)
        out["product_vs_ref_bonds_added"] = int(added)
        out["product_vs_ref_bonds_removed"] = int(removed)
        # Confirm a reaction actually happened (product differs from reactant).
        r_added, r_removed = count_bond_changes(reactant, reactip_product, scale=scale)
        out["product_vs_reactant_bonds_changed"] = int(r_added + r_removed)
        out["is_null_reaction"] = bool(r_added + r_removed == 0)
    except Exception as exc:
        out["product_compare_error"] = f"{exc.__class__.__name__}: {exc}"
    return out


# --------------------------------------------------------------------------- #
# Reaction selection
# --------------------------------------------------------------------------- #
def _truthy(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def select_reactions(dataset: Path, subset: str, only: list[str] | None) -> list[dict]:
    manifest = dataset / "manifest.csv"
    rows = list(csv.DictReader(manifest.open()))
    reaction_root = dataset / "zimmerman2013"
    selected = []
    for row in rows:
        rid = row["id"]
        rdir = reaction_root / rid
        if only is not None:
            if rid not in only and rid.split("_")[0] not in only:
                continue
        elif subset == "domain" and not _truthy(row.get("reactip_domain")):
            continue
        elif subset == "organic" and not _truthy(row.get("is_organic")):
            continue
        if not (rdir / "reactant.xyz").exists() or not (rdir / "ISOMERS0001").exists():
            continue
        row["_dir"] = str(rdir)
        selected.append(row)
    selected.sort(key=lambda r: r["id"])
    return selected


# --------------------------------------------------------------------------- #
# Single reaction
# --------------------------------------------------------------------------- #
def run_one_reaction(
    reaction: dict,
    *,
    calculator,
    model_path: Path,
    out_dir: Path,
    se_gsm_kwargs: dict,
    timeout_s: int,
    bond_scale: float,
    export_artifacts: bool = True,
    engine: str = "reactip",
) -> dict:
    rid = reaction["id"]
    rdir = Path(reaction["_dir"])
    case_out = out_dir / rid
    case_out.mkdir(parents=True, exist_ok=True)

    reactant_xyz = rdir / "reactant.xyz"
    isomers = rdir / "ISOMERS0001"
    ref_ts = rdir / "ts.xyz"
    ref_product = rdir / "product.xyz"

    record: dict = {
        "id": rid,
        "engine": engine,
        "reactant_name": reaction.get("reactant_name"),
        "formula": reaction.get("formula"),
        "n_atoms": int(reaction["n_atoms"]) if reaction.get("n_atoms") else None,
        "driving_type": reaction.get("driving_type"),
        "status_flag": reaction.get("status"),
        "ts_energy_hartree_ref": (
            float(reaction["ts_energy_hartree"]) if reaction.get("ts_energy_hartree") else None
        ),
        "level_of_theory_ref": "UB3LYP/6-31G**",
    }

    started = perf_counter()
    summary: dict | None = None
    had_timeout = False
    try:
        signal.signal(signal.SIGALRM, _alarm_handler)
        signal.alarm(int(timeout_s))
        try:
            summary, _summary_path, _exit = run_with_reporting(
                model_path=model_path,
                xyz_file=reactant_xyz,
                isomers_file=isomers,
                run_dir=case_out,
                label=rid,
                reaction_label=reaction.get("reactant_name") or rid,
                formula=reaction.get("formula"),
                case_kind="zimmerman_benchmark",
                source_fixture="Zimmerman2013 SI",
                calculator=calculator,
                verify_ts=True,
                export_artifacts=export_artifacts,
                **se_gsm_kwargs,
            )
        finally:
            signal.alarm(0)
    except _ReactionTimeout:
        had_timeout = True
        record["runtime_error"] = f"per-reaction timeout after {timeout_s}s"
    except Exception as exc:  # noqa: BLE001
        record["runtime_error"] = f"{exc.__class__.__name__}: {exc}"
        record["runtime_error_traceback"] = traceback.format_exc()

    record["elapsed_seconds"] = perf_counter() - started
    record["timed_out"] = had_timeout

    if summary is not None:
        for key in (
            "status", "converged", "has_ts", "npeaks", "nnodes", "ran_out", "end_early",
            "ts_node", "ts_energy", "delta_e", "reactant_node", "product_node",
            "product_energy", "product_delta_e",
            "ts_imaginary_mode_count", "ts_is_first_order_saddle",
            "ts_imaginary_frequencies_cm", "ts_lowest_real_frequency_cm",
            "ts_verification_error", "runtime_error",
        ):
            if key in summary and summary.get(key) is not None:
                record.setdefault(key, summary.get(key))
        record.setdefault("status", summary.get("status"))

        # Write ReactIP's relaxed product geometry, then score vs references.
        reactip_product, product_warn = _write_product_xyz_from_summary(
            summary, case_out / "reactip_product.xyz",
            comment=f"{rid} ReactIP product node",
        )
        if reactip_product is not None and ref_product.exists():
            record.update(
                _compare_product(reactip_product, ref_product, reactant_xyz, scale=bond_scale)
            )
        elif product_warn:
            record["product_compare_error"] = product_warn

        # TS geometry RMSD vs DFT reference (only meaningful when a TS was found).
        reactip_ts = case_out / f"TSnode_{se_gsm_kwargs.get('run_id', 0)}.xyz"
        if not record.get("has_ts"):
            record["ts_rmsd_skip_reason"] = "no unique TS located"
        elif not ref_ts.exists():
            record["ts_rmsd_skip_reason"] = "no DFT reference ts.xyz (extraction casualty)"
        elif not reactip_ts.exists():
            record["ts_rmsd_skip_reason"] = "ReactIP TSnode file not written"
        else:
            record.update(_compare_ts_geometry(reactip_ts, ref_ts))

    record["reactip_product_xyz"] = str(case_out / "reactip_product.xyz")
    record["case_dir"] = str(case_out)

    # Persist the per-reaction record next to the pyGSM/summary output.
    (case_out / "benchmark_record.json").write_text(json.dumps(record, indent=2))
    return record


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def build_calculator(model_path: Path, fallback: Path | None, device: str,
                     max_force: float, max_abs_energy: float):
    from reactip import ReactIPCalculator

    for candidate in (model_path, fallback):
        if candidate is None:
            continue
        try:
            calc = ReactIPCalculator(
                str(candidate),
                device=device,
                chemical_symbols=CHEMICAL_SYMBOLS,
                max_force=max_force,
                max_abs_energy=max_abs_energy,
            )
            print(f"[model] loaded {candidate} on {device}", flush=True)
            return calc, candidate
        except Exception as exc:  # noqa: BLE001
            print(f"[model] FAILED to load {candidate}: {exc.__class__.__name__}: {exc}", flush=True)
    raise RuntimeError("Could not load any model (primary or fallback).")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--engine",
        default="reactip",
        choices=["reactip", "xtb"],
        help="Energy/force engine: the ReactIP MLIP (default) or the GFN2-xTB "
             "semiempirical baseline (same SE-GSM settings, same scoring).",
    )
    ap.add_argument("--model", default=None, help="Model path (required for --engine reactip).")
    ap.add_argument("--fallback-model", default=None, help="Tried if --model fails to load (e.g. portable .zip).")
    ap.add_argument("--dataset", required=True, help="gsm_reaction_dataset root (has manifest.csv + zimmerman2013/).")
    ap.add_argument("--out", required=True, help="Output root for runs + shard JSONL.")
    ap.add_argument("--subset", default="domain", choices=["domain", "organic", "all"])
    ap.add_argument("--only", default=None, help="Comma-separated reaction ids/prefixes (overrides --subset).")
    ap.add_argument("--limit", type=int, default=0, help="Cap number of reactions (after shard/selection); 0 = no cap.")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--timeout", type=int, default=900, help="Per-reaction wall-clock timeout (s).")
    # SE-GSM production-ish settings (match the manuscript's representative values).
    ap.add_argument("--num-nodes", type=int, default=30)
    ap.add_argument("--max-iters", type=int, default=100)
    ap.add_argument("--max-opt-steps", type=int, default=20)
    ap.add_argument("--conv-tol", type=float, default=0.0005)
    ap.add_argument("--optimizer", default="eigenvector_follow")
    ap.add_argument("--coord-type", default="DLC")
    ap.add_argument("--rtype", type=int, default=2)
    ap.add_argument("--max-force", type=float, default=DEFAULT_MAX_FORCE)
    ap.add_argument("--max-abs-energy", type=float, default=DEFAULT_MAX_ABS_ENERGY)
    # String-growth knobs — smaller dqmag-max grows the string more gradually,
    # reducing the optimizer overshoot into atomic clashes that trips the force guard.
    ap.add_argument("--dqmag-max", type=float, default=0.8, help="Max node-addition step along the driving coordinate.")
    ap.add_argument("--bdist-ratio", type=float, default=0.5, help="Bond-distance growth ratio for node addition.")
    ap.add_argument("--add-node-tol", type=float, default=0.01, help="Perp-gradient tolerance for adding the next node.")
    ap.add_argument("--bond-scale", type=float, default=1.20)
    ap.add_argument(
        "--no-export-artifacts",
        dest="export_artifacts",
        action="store_false",
        help="Skip per-reaction trajectory.gif/.sdf rendering (default: render them). "
             "Use for fast/headless runs; regenerate later with render_zimmerman_trajectories.py.",
    )
    ap.set_defaults(export_artifacts=True)
    ap.add_argument("--list", action="store_true", help="Only list the selected reactions and exit (no compute).")
    args = ap.parse_args(argv)

    dataset = Path(args.dataset).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    only = [s.strip() for s in args.only.split(",")] if args.only else None
    reactions = select_reactions(dataset, args.subset, only)
    if args.shard_count > 1:
        reactions = reactions[args.shard_index :: args.shard_count]
    if args.limit:
        reactions = reactions[: args.limit]

    print(f"[select] subset={args.subset} only={only} shard={args.shard_index}/{args.shard_count} "
          f"-> {len(reactions)} reactions", flush=True)
    for r in reactions:
        print(f"  {r['id']:<32} {r['formula']:<14} {r['n_atoms']:>2} atoms  {r['driving_type']}", flush=True)
    if args.list or not reactions:
        return

    if args.engine == "xtb":
        calculator = XTBAdapterCalculator(
            max_force=args.max_force, max_abs_energy=args.max_abs_energy
        )
        used_model = "GFN2-xTB"
        print("[model] GFN2-xTB baseline engine (xtb-python)", flush=True)
    else:
        if not args.model:
            ap.error("--model is required for --engine reactip")
        model_path = Path(args.model).resolve()
        fallback = Path(args.fallback_model).resolve() if args.fallback_model else None
        calculator, used_model = build_calculator(
            model_path, fallback, args.device, args.max_force, args.max_abs_energy
        )

    se_gsm_kwargs = dict(
        device=args.device,
        num_nodes=args.num_nodes,
        max_gsm_iters=args.max_iters,
        max_opt_steps=args.max_opt_steps,
        conv_tol=args.conv_tol,
        optimizer=args.optimizer,
        coordinate_type=args.coord_type,
        rtype=args.rtype,
        max_force=args.max_force,
        max_abs_energy=args.max_abs_energy,
        dqmag_max=args.dqmag_max,
        bdist_ratio=args.bdist_ratio,
        add_node_tol=args.add_node_tol,
        run_id=0,
    )

    shard_jsonl = out_dir / f"_shard_{args.shard_index:02d}_of_{args.shard_count:02d}.jsonl"
    with shard_jsonl.open("w") as fh:
        for i, reaction in enumerate(reactions, start=1):
            print(f"\n[{i}/{len(reactions)}] {reaction['id']} "
                  f"({reaction['formula']}, {reaction['n_atoms']} atoms)", flush=True)
            try:
                record = run_one_reaction(
                    reaction,
                    calculator=calculator,
                    model_path=Path(used_model),
                    out_dir=out_dir,
                    se_gsm_kwargs=se_gsm_kwargs,
                    timeout_s=args.timeout,
                    bond_scale=args.bond_scale,
                    export_artifacts=args.export_artifacts,
                    engine=args.engine,
                )
            except Exception as exc:  # noqa: BLE001 -- never let one reaction kill the shard
                record = {
                    "id": reaction["id"],
                    "fatal_harness_error": f"{exc.__class__.__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
            fh.write(json.dumps(record) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            print(f"    -> status={record.get('status')} has_ts={record.get('has_ts')} "
                  f"saddle={record.get('ts_is_first_order_saddle')} "
                  f"ts_rmsd_heavy={record.get('ts_rmsd_heavy_angstrom')} "
                  f"product_match={record.get('product_bond_match')} "
                  f"t={record.get('elapsed_seconds', 0):.1f}s", flush=True)

    print(f"\n[done] shard {args.shard_index}/{args.shard_count} -> {shard_jsonl}", flush=True)


if __name__ == "__main__":
    main()
