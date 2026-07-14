#!/usr/bin/env bash
#SBATCH --job-name=dand_prep
#SBATCH --partition=skylake_short
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --output=runs/dand/logs/%x.%j.out
#SBATCH --error=runs/dand/logs/%x.%j.err

# Dandelion stage 1 (prep) for all systems + measure the driving-coord seed count
# per system WITHOUT writing the (potentially huge) gsm job dirs. This tells us
# the scale before committing to the heavy SE-GSM / NEB / DFT stages.

set -uo pipefail
REPO=/home/alatoo/projects/ml_potentials/workdir_reactip/reactip
cd "$REPO"
source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate ts
mkdir -p runs/dand/logs

SYSTEMS=(fluoroethylene_carbonate propylene_carbonate styrene_butadiene diphenylpentane styrene_butadiene_o2 diphenylpentane_o2)

for sys in "${SYSTEMS[@]}"; do
  WD="$REPO/runs/dand/$sys"
  echo "############################## PREP: $sys ##############################"
  dand prep -i "$WD/smiles.txt" -n 16 2>&1 | tail -5 || echo "[warn] prep $sys nonzero"
done

echo
echo "############################## SEED-COUNT MEASUREMENT ##############################"
python - <<'PY'
import glob, os
from ase.io import read
from dandelion.segsm.ard_gsm.mol import MolGraph
from dandelion.segsm.ard_gsm.driving_coords import generate_driving_coords
repo="/home/alatoo/projects/ml_potentials/workdir_reactip/reactip"
systems=["fluoroethylene_carbonate","propylene_carbonate","styrene_butadiene","diphenylpentane","styrene_butadiene_o2","diphenylpentane_o2"]
print(f"{'system':28s} {'heavy':>5} {'confs':>6} {'seeds/conf':>11} {'TOTAL seeds':>12}")
print("-"*70)
for sys in systems:
    wd=os.path.join(repo,"runs/dand",sys,"0_reactants")
    xyzs=sorted(glob.glob(os.path.join(wd,"**","*.xyz"),recursive=True))
    if not xyzs:
        print(f"{sys:28s}  (no reactants — prep failed?)"); continue
    total=0; per=[]
    heavy=None
    for x in xyzs:
        a=read(x)
        if heavy is None:
            heavy=sum(1 for s in a.get_chemical_symbols() if s!="H")
        mol=MolGraph(symbols=a.get_chemical_symbols(), coords=a.get_positions()); mol.infer_connections()
        try:
            seeds=generate_driving_coords(mol, maxbreak=2,maxform=2,maxchange=3,
                                          single_change=True,equiv_Hs=False,minbreak=0,minform=0,minchange=1)
            n=len(seeds)
        except Exception as e:
            n=-1
        total+=max(n,0); per.append(n)
    avg = total/len(xyzs) if xyzs else 0
    print(f"{sys:28s} {heavy:>5} {len(xyzs):>6} {avg:>11.0f} {total:>12}")
print("\n(TOTAL seeds = number of SE-GSM jobs the full enumeration would launch)")
PY
echo "DONE prep+measure"
