#!/usr/bin/env bash
#SBATCH --job-name=rip_ene
#SBATCH --partition=skylake_veryshort
#SBATCH --qos=veryshort
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=runs/ene_reaction/logs/%x.%j.out
#SBATCH --error=runs/ene_reaction/logs/%x.%j.err

# Alder-ene reaction: 1-butene (ene) + ethene (enophile) -> 4-hexene-type adduct.
# Concerted 6-membered pericyclic TS [sigma2s + pi2s + pi2s]; logical driving set:
#   BREAK 2 7   allylic Calpha-H on the ene (C2-H7)
#   ADD   9 13  new C-C sigma bond: ene terminal C (Cgamma=C9) to enophile C13
#   ADD   7 14  H transfer: the abstracted H7 to the other enophile carbon C14
# Ring atoms: C2-C6=C9...C13=C14...H7-C2. Fully closed-shell, 6 heavy atoms
# (in the ReactIP <=8-heavy-atom domain), no O2/radicals -> the cleanest case.

set -uo pipefail

REPO_ROOT=/home/alatoo/projects/ml_potentials/workdir_reactip/reactip
OUT_DIR="$REPO_ROOT/runs/ene_reaction/butene_ethene"
PYGSM_DIR=/home/alatoo/projects/ml_potentials/workdir_reactip/growth_string_method/pyGSM
MODEL="$REPO_ROOT/models/model_e1f9_l2_f32.nequip.zip"

cd "$REPO_ROOT"

if [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
fi
conda activate reactip

export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export REACTIP_PYGSM_DIR="$PYGSM_DIR"
export PYTHONPATH="$PYGSM_DIR${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="$REPO_ROOT/runs/ene_reaction/_mplconfig"

mkdir -p "$OUT_DIR" "$REPO_ROOT/runs/ene_reaction/logs" "$MPLCONFIGDIR"

python run_se_gsm.py \
  --model "$MODEL" \
  --xyz examples/accident/ethene_pentene_ene.xyz \
  --isomers examples/accident/ethene_pentene_ene_isomers.txt \
  --label butene_ethene_ene \
  --reaction-label "Alder-ene: 1-butene + ethene" \
  --formula C6H12 \
  --case-kind ene_reaction \
  --source-fixture "examples/accident/ethene_pentene_ene.xyz" \
  --device cpu \
  --coord-type DLC \
  --optimizer eigenvector_follow \
  --rtype 2 \
  --num-nodes 30 \
  --max-iters 150 \
  --max-opt-steps 20 \
  --max-force 500 \
  --max-abs-energy 10000 \
  --output-dir "$OUT_DIR"

echo "Done: $OUT_DIR/summary.json"
