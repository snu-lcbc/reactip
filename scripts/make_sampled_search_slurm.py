#!/usr/bin/env python3
"""Generate Slurm array scripts for sampled-product ReactIP searches."""

from __future__ import annotations

import argparse
import csv
import shlex
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a Slurm array script for run_se_gsm.py --sample-products."
    )
    parser.add_argument("--manifest", required=True, help="CSV manifest with rxn_key and formula columns.")
    parser.add_argument("--reactants-dir", required=True, help="Directory containing <rxn_key>.xyz files.")
    parser.add_argument("--output-script", required=True, help="Slurm script to write.")
    parser.add_argument("--run-root", required=True, help="Root directory for sampled-search outputs.")
    parser.add_argument(
        "--model",
        default="models/model_e1f9_l2_f32.nequip.zip",
        help="ReactIP model path passed to run_se_gsm.py.",
    )
    parser.add_argument(
        "--rxn-key",
        action="append",
        default=[],
        help="Restrict to a specific rxn_key. May be repeated.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Keep only the first N manifest rows.")
    parser.add_argument("--partition", default="a5000_veryshort", help="Slurm partition.")
    parser.add_argument("--gres", default="gpu:1", help="Slurm GRES request.")
    parser.add_argument("--cpus-per-task", type=int, default=4, help="Slurm CPUs per task.")
    parser.add_argument(
        "--array-concurrency",
        type=int,
        default=None,
        help="Optional Slurm array concurrency cap, e.g. 4 for --array=0-N%4.",
    )
    parser.add_argument("--job-name", default="reactip_sampled", help="Slurm job name.")
    parser.add_argument("--conda-env", default="reactip", help="Conda environment activated in the job.")
    parser.add_argument("--sample-count", type=int, default=10)
    parser.add_argument("--sample-iterations", type=int, default=3)
    parser.add_argument("--resample-top-k", type=int, default=3)
    parser.add_argument("--print-top", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=298.15)
    parser.add_argument("--sample-score-mode", default="thermodynamic")
    parser.add_argument("--sample-min-quality", default="converged")
    parser.add_argument("--sample-seed", type=int, default=0)
    parser.add_argument("--sample-modes", default="exchange,add,break,two_add")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--coord-type", default="DLC")
    parser.add_argument("--optimizer", default="eigenvector_follow")
    parser.add_argument("--rtype", type=int, default=2)
    parser.add_argument("--num-nodes", type=int, default=30)
    parser.add_argument("--max-iters", type=int, default=100)
    parser.add_argument("--max-opt-steps", type=int, default=20)
    parser.add_argument("--conv-tol", type=float, default=0.0005)
    parser.add_argument("--max-force", type=float, default=500.0)
    parser.add_argument("--max-abs-energy", type=float, default=10000.0)
    parser.add_argument("--case-kind", default="sampled_search")
    parser.add_argument("--source-fixture", default=None)
    parser.add_argument(
        "--no-skip-existing",
        action="store_true",
        help="Rerun even when candidate_search_summary.json already exists.",
    )
    return parser.parse_args()


def shell_quote(value: str | Path) -> str:
    return shlex.quote(str(value))


def load_cases(args: argparse.Namespace) -> list[dict[str, Any]]:
    manifest = Path(args.manifest).resolve()
    reactants_dir = Path(args.reactants_dir).resolve()
    wanted = set(args.rxn_key or [])
    rows: list[dict[str, Any]] = []
    with manifest.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rxn_key = row.get("rxn_key") or row.get("rxn_id")
            if not rxn_key:
                continue
            if wanted and rxn_key not in wanted:
                continue
            xyz = reactants_dir / f"{rxn_key}.xyz"
            if not xyz.exists():
                raise FileNotFoundError(f"Missing XYZ for {rxn_key}: {xyz}")
            rows.append(
                {
                    "rxn_key": rxn_key,
                    "formula": row.get("formula") or "",
                    "rxn_id": row.get("rxn_id") or rxn_key,
                    "xyz": xyz,
                }
            )
            if args.limit is not None and len(rows) >= args.limit:
                break
    if not rows:
        raise SystemExit("No cases selected from manifest.")
    return rows


def bash_array(name: str, values: list[str | Path]) -> str:
    rendered = " ".join(shell_quote(value) for value in values)
    return f"{name}=({rendered})"


def build_script(args: argparse.Namespace, cases: list[dict[str, Any]]) -> str:
    repo_root = Path.cwd().resolve()
    run_root = Path(args.run_root).resolve()
    output_script = Path(args.output_script).resolve()
    log_dir = output_script.parent / "slurm_logs" / output_script.stem
    array_spec = f"0-{len(cases) - 1}"
    if args.array_concurrency:
        array_spec = f"{array_spec}%{args.array_concurrency}"
    source_fixture = args.source_fixture or f"{Path(args.manifest).resolve()} sampled-product manifest"
    skip_existing = "0" if args.no_skip_existing else "1"

    lines = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name={args.job_name}",
        f"#SBATCH --partition={args.partition}",
        f"#SBATCH --gres={args.gres}",
        f"#SBATCH --cpus-per-task={args.cpus_per_task}",
        f"#SBATCH --array={array_spec}",
        f"#SBATCH --output={log_dir}/%x.%A_%a.out",
        "",
        "set -euo pipefail",
        "",
        bash_array("RXN_KEYS", [case["rxn_key"] for case in cases]),
        bash_array("FORMULAS", [case["formula"] for case in cases]),
        bash_array("XYZ_FILES", [case["xyz"] for case in cases]),
        "",
        f"REPO_ROOT={shell_quote(repo_root)}",
        f"RUN_ROOT={shell_quote(run_root)}",
        f"MODEL_PATH={shell_quote(Path(args.model).resolve())}",
        f"CONDA_ENV={shell_quote(args.conda_env)}",
        f"SOURCE_FIXTURE={shell_quote(source_fixture)}",
        f"SKIP_EXISTING={skip_existing}",
        "",
        'mkdir -p "$RUN_ROOT"',
        f"mkdir -p {shell_quote(log_dir)}",
        'cd "$REPO_ROOT"',
        "",
        'if [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then',
        '  source "$HOME/anaconda3/etc/profile.d/conda.sh"',
        'elif [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then',
        '  source "$HOME/miniconda3/etc/profile.d/conda.sh"',
        "fi",
        'conda activate "$CONDA_ENV"',
        'export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"',
        'export MPLCONFIGDIR="${MPLCONFIGDIR:-$RUN_ROOT/_mplconfig}"',
        'mkdir -p "$MPLCONFIGDIR"',
        "",
        'TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"',
        'RXN_KEY="${RXN_KEYS[$TASK_ID]}"',
        'FORMULA="${FORMULAS[$TASK_ID]}"',
        'XYZ_FILE="${XYZ_FILES[$TASK_ID]}"',
        'OUT_DIR="$RUN_ROOT/$RXN_KEY"',
        "",
        'if [[ "$SKIP_EXISTING" == "1" && -f "$OUT_DIR/candidate_search_summary.json" ]]; then',
        '  echo "Summary already exists, skipping: $OUT_DIR/candidate_search_summary.json"',
        "  exit 0",
        "fi",
        "",
        'echo "Running sampled search for $RXN_KEY"',
        'echo "XYZ: $XYZ_FILE"',
        'echo "Output: $OUT_DIR"',
        "",
        "python run_se_gsm.py \\",
        '  --model "$MODEL_PATH" \\',
        '  --xyz "$XYZ_FILE" \\',
        '  --label "$RXN_KEY" \\',
        '  --reaction-label "$RXN_KEY sampled products" \\',
        '  --formula "$FORMULA" \\',
        f"  --case-kind {shell_quote(args.case_kind)} \\",
        '  --source-fixture "$SOURCE_FIXTURE" \\',
        "  --sample-products \\",
        f"  --sample-count {args.sample_count} \\",
        f"  --sample-iterations {args.sample_iterations} \\",
        f"  --resample-top-k {args.resample_top_k} \\",
        f"  --print-top {args.print_top} \\",
        f"  --temperature {args.temperature} \\",
        f"  --sample-score-mode {shell_quote(args.sample_score_mode)} \\",
        f"  --sample-min-quality {shell_quote(args.sample_min_quality)} \\",
        f"  --sample-seed {args.sample_seed} \\",
        f"  --sample-modes {shell_quote(args.sample_modes)} \\",
        f"  --device {shell_quote(args.device)} \\",
        f"  --coord-type {shell_quote(args.coord_type)} \\",
        f"  --optimizer {shell_quote(args.optimizer)} \\",
        f"  --rtype {args.rtype} \\",
        f"  --num-nodes {args.num_nodes} \\",
        f"  --max-iters {args.max_iters} \\",
        f"  --max-opt-steps {args.max_opt_steps} \\",
        f"  --conv-tol {args.conv_tol} \\",
        f"  --max-force {args.max_force} \\",
        f"  --max-abs-energy {args.max_abs_energy} \\",
        '  --output-dir "$OUT_DIR"',
        "",
        'echo "Done: $OUT_DIR/candidate_search_summary.json"',
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    cases = load_cases(args)
    output_script = Path(args.output_script).resolve()
    log_dir = output_script.parent / "slurm_logs" / output_script.stem
    output_script.parent.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    output_script.write_text(build_script(args, cases))
    print(f"Wrote Slurm array script: {output_script}")
    print(f"Wrote Slurm log directory: {log_dir}")
    print(f"Selected cases: {len(cases)}")
    print(f"Submit with: sbatch {output_script}")


if __name__ == "__main__":
    main()
