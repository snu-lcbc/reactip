# Reportable ReactIP SE-GSM Cases

These fixtures are small ReactIP/pyGSM cases that produced `converged_ts`
results in Slurm validation runs on 2026-06-15. They are intended for reports,
smoke validation, and reproducible demos. They are not independent ab initio
benchmarks.

Use the Slurm scripts from the repository root:

```bash
sbatch scripts/slurm/t1x_c2h3no_rxn00122_cand0010_validation.sbatch
sbatch scripts/slurm/fec_add46_archived_validation.sbatch
```

## `t1x_c2h3no_rxn00122_cand0010__C2H3NO`

- Driving coordinate: `BREAK 2 3`
- Validation job: `448284`
- Slurm elapsed: `00:01:13`
- ReactIP elapsed: `56.02 s`
- Result: `converged_ts`, `npeaks=1`, `nnodes=6`
- TS barrier: `0.196083 kcal/mol`
- Product `dE`: `0.023258 kcal/mol`
- Output: `runs/slurm_example_validation/t1x_c2h3no_rxn00122_cand0010_cpu/summary.json`

This is the preferred quick example because it completes on CPU in about one
minute on the tested Slurm node.

## `fluoroethylene_carbonate_add46_archived__C3H3FO3`

- Driving coordinate: `ADD 4 6`
- Validation job: `448264`
- Slurm elapsed: `00:18:55`
- ReactIP elapsed: `1108.13 s`
- Result: `converged_ts`, `npeaks=1`, `nnodes=6`
- TS barrier: `0.175559 kcal/mol`
- Product `dE`: `-0.251863 kcal/mol`
- Output: `runs/slurm_example_validation/fec_add46_archived_geometry_cpu/summary.json`

This is a stronger chemistry-facing example, but it is much slower on CPU than
the compact C2H3NO case.
