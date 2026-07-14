#!/usr/bin/env bash
#SBATCH --job-name=orphkill
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:02:00
#SBATCH --output=runs/dand/logs/orphkill.%j.out
echo "$(hostname) BEFORE load=$(cut -d' ' -f1 /proc/loadavg) gsm=$(pgrep -u $USER -fc xTB_lot) xtb=$(pgrep -u $USER -xc xtb)"
pkill -9 -u "$USER" -f "xTB_lot"        || true
pkill -9 -u "$USER" -f "SE_GSM"         || true
pkill -9 -u "$USER" -f "bin/gsm"        || true
pkill -9 -u "$USER" -f "gsm\.sh"        || true
pkill -9 -u "$USER" -f "dand_bounded"   || true
pkill -9 -u "$USER" -x xtb              || true
sleep 6
echo "$(hostname) AFTER  load=$(cut -d' ' -f1 /proc/loadavg) gsm=$(pgrep -u $USER -fc xTB_lot) xtb=$(pgrep -u $USER -xc xtb)"
