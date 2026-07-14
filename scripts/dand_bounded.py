#!/usr/bin/env python3
"""Bounded dandelion run for out-of-domain / combustion systems.

Picks the single lowest-energy (GFN2-xTB) conformer, enumerates ARD driving
coordinates, randomly caps them to --cap seeds, then runs the STANDARD dand
sample tail (run_gsm -> filter_gsm -> run_neb -> filter_neb -> compile_neb) and
the DFT refine (refine_forces -> compile_refined). Everything except the
1-conformer selection + seed cap is the unmodified dandelion pipeline.
"""
import os, glob, random, argparse, subprocess
from ase.io import read
from ase.optimize import BFGS
from xtb.ase.calculator import XTB

from dandelion import merge_args_with_defaults
from dandelion.segsm.ard_gsm.mol import MolGraph
from dandelion.segsm.ard_gsm.driving_coords import generate_driving_coords
from dandelion.segsm.run_gsm import main as run_gsm, get_parser as run_gsm_parser
from dandelion.segsm.filter_gsm import main as filter_gsm, get_parser as filter_gsm_parser
from dandelion.neb.run_neb import main as run_neb, get_parser as run_neb_parser
from dandelion.neb.filter_neb import main as filter_neb, get_parser as filter_neb_parser
from dandelion.neb.compile_neb import main as compile_neb, get_parser as compile_neb_parser
from dandelion.refine.refine_forces import main as refine_forces, get_parser as refine_forces_parser
from dandelion.refine.compile_refined import main as compile_refined, get_parser as compile_refined_parser

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def ensure_reactants(WD):
    """If prep never populated 0_reactants (e.g. confab too slow for a big/flexible
    molecule), generate ONE conformer via obabel --gen3d + GFN2-xTB opt. Bounded
    runs only use a single conformer anyway."""
    react = os.path.join(WD, "0_reactants")
    if glob.glob(os.path.join(react, "**", "*.xyz"), recursive=True):
        return
    smi = open(os.path.join(WD, "smiles.txt")).read().strip()
    print(f"[bounded] 0_reactants empty -> generating 1 conformer for {smi}", flush=True)
    d = os.path.join(react, "m1-i1-c1"); os.makedirs(d, exist_ok=True)
    gen = os.path.join(d, "gen3d.xyz")
    p = subprocess.Popen(["obabel", "-ismi", "-", "-O", gen, "--gen3d"],
                         stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    p.communicate(input=smi.encode())
    a = read(gen)
    a.calc = XTB(method="GFN2-xTB")
    BFGS(a, logfile=None).run(fmax=1e-4)
    with open(os.path.join(d, "struc.xyz"), "w") as f:
        f.write(f"{len(a)}\n\n")
        for at in a:
            f.write(f"{at.symbol:<2}  {at.position[0]:15.8f}  {at.position[1]:15.8f}  {at.position[2]:15.8f}\n")
    os.remove(gen)

def lowest_energy_conformer(reactants_dir):
    best, bestE = None, None
    for x in sorted(glob.glob(os.path.join(reactants_dir, "**", "*.xyz"), recursive=True)):
        a = read(x)
        try:
            a.calc = XTB(method="GFN2-xTB")
            E = a.get_potential_energy()
        except Exception:
            continue
        if bestE is None or E < bestE:
            bestE, best = E, x
    return best, bestE

def bounded_create_gsm(mother_xyz, gsm_root, cap, rng_seed):
    a = read(mother_xyz)
    symbols, coords = a.get_chemical_symbols(), a.get_positions()
    mol = MolGraph(symbols=symbols, coords=coords); mol.infer_connections()
    name = os.path.basename(os.path.dirname(mother_xyz))
    seeds = generate_driving_coords(mol, maxbreak=2, maxform=2, maxchange=3,
                                    single_change=True, equiv_Hs=False,
                                    minbreak=0, minform=0, minchange=1)
    seeds = list(seeds)          # generate_driving_coords returns a set
    total = len(seeds)
    random.Random(rng_seed).shuffle(seeds)
    seeds = seeds[:cap]
    out = os.path.join(gsm_root, name); os.makedirs(out, exist_ok=True)
    for idx, sd in enumerate(seeds):
        d = os.path.join(out, f"gsm{idx:04}"); os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "gsm.sh"), "w") as f:
            f.write('\ngsm -xyzfile initial.xyz \\\n    -mode SE_GSM \\\n    -num_nodes 30 \\\n'
                    '    -package xTB_lot \\\n    -isomers ISOMERS.txt \\\n'
                    '    -xyz_output_format multixyz \\\n    -coordinate_type DLC > gsm_log 2>&1')
        with open(os.path.join(d, "ISOMERS.txt"), "w") as f:
            f.write(str(sd))
        with open(os.path.join(d, "initial.xyz"), "w") as f:
            f.write(f"{len(symbols)}\n\n")
            for s, xyz in zip(symbols, coords):
                f.write('{0}  {1[0]: .10f}  {1[1]: .10f}  {1[2]: .10f}\n'.format(s, xyz))
    return name, total, len(seeds)

def step(fn, parser, custom):
    fn(merge_args_with_defaults(parser, custom))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("system")
    ap.add_argument("--cap", type=int, default=1000)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--orca", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true",
                    help="Skip prep/create; run the tail (run_gsm onward) on existing 1_gsm.")
    a = ap.parse_args()

    WD = os.path.join(REPO, "runs/dand", a.system)
    react = os.path.join(WD, "0_reactants")
    gsm_root = os.path.join(WD, "1_gsm")

    if a.resume:
        n_seeds = len(glob.glob(os.path.join(gsm_root, "*", "*", "gsm.sh")))
        print(f"[resume] {a.system}: tail on existing 1_gsm ({n_seeds} seeds)", flush=True)
    else:
        ensure_reactants(WD)
        print(f"[bounded] {a.system}: choosing lowest-energy GFN2-xTB conformer ...", flush=True)
        mother, E = lowest_energy_conformer(react)
        if mother is None:
            raise SystemExit(f"No usable conformer in {react}")
        print(f"[bounded] chosen conformer: {mother}  (E={E:.4f} eV)", flush=True)
        os.makedirs(gsm_root, exist_ok=True)
        name, total, kept = bounded_create_gsm(mother, gsm_root, a.cap, a.seed)
        print(f"[bounded] {name}: {total} ARD seeds enumerated -> capped to {kept}", flush=True)

    step(run_gsm,        run_gsm_parser,        {"input_path": gsm_root, "max_workers": a.n})
    step(filter_gsm,     filter_gsm_parser,     {"input_path": gsm_root, "output_path": os.path.join(WD, "2_gsm_filtered")})
    step(run_neb,        run_neb_parser,        {"input_path": os.path.join(WD, "2_gsm_filtered"), "output_path": os.path.join(WD, "3_neb"), "max_workers": a.n})
    step(filter_neb,     filter_neb_parser,     {"input_path": os.path.join(WD, "3_neb"), "output_path": os.path.join(WD, "4_neb_filtered")})
    step(compile_neb,    compile_neb_parser,    {"input_path": os.path.join(WD, "4_neb_filtered", "reactions.json"), "output_path": os.path.join(WD, "xtb.h5")})

    if os.path.isfile(os.path.join(WD, "xtb.h5")):
        step(refine_forces,  refine_forces_parser,  {"input_path": os.path.join(WD, "xtb.h5"), "output_path": os.path.join(WD, "wb97x.db"), "orca": a.orca, "max_workers": a.n})
        step(compile_refined, compile_refined_parser, {"input_path": os.path.join(WD, "wb97x.db"), "output_path": os.path.join(WD, "wb97x.h5")})
        print(f"[bounded] {a.system} DONE: {WD}/wb97x.h5", flush=True)
    else:
        print(f"[bounded] {a.system}: no xtb.h5 produced (no reactions survived filtering); skipping refine", flush=True)

if __name__ == "__main__":
    main()
