#!/usr/bin/env bash
#SBATCH --job-name=orphk2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:08:00
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
pkill -9 -u "$USER" -f xTB_lot
pkill -9 -u "$USER" -f SE_GSM
pkill -9 -u "$USER" -f "bin/gsm"
pkill -9 -u "$USER" -x xtb
pkill -9 -u "$USER" -f gsm.sh
pkill -9 -u "$USER" -f dand_bounded
