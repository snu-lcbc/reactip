# accident examples — geometry sets

Three geometry sets for each molecule. SE-GSM evaluates on the ReactIP MLIP PES, so
**`mlip/` is the recommended starting structure** (self-consistent with the search surface,
reproducible). `orca/` is the DFT reference at the exact training level.

| location | geometry | how |
|---|---|---|
| `*.xyz` (top level) | original hand-built input | as drawn / placed |
| `mlip/*.xyz` | relaxed on the ReactIP NequIP PES | ASE BFGS, fmax 0.02 eV/Å |
| `orca/*.xyz` | ωB97X-3c optimized (the training level) | ORCA 6.1.1, `! wB97X-3c Opt` |

Use, e.g.: `run_se_gsm.py --xyz examples/accident/mlip/ethylene_carbonate.xyz ...`

## Does the choice matter?
For the **rigid** carbonates: no — input/MLIP/ORCA give byte-identical driving-coordinate
pools. For **floppy** molecules it can: styrene_butadiene's ORCA conformer shifts ~4% of the
pool (33/786 sets) vs input/MLIP because different atom pairs cross the 5 Å bond-forming
cutoff. The reactant pre-opt is a *local* minimizer (no conformer search), so the input
conformer is largely preserved — which is why a reproducible MLIP/DFT minimum is preferred
over a seed-dependent RDKit embedding.

## styrene_butadiene_o2 (combustion complex) — special handling
- **Not in `mlip/`**: the spin-agnostic MLIP can't bind triplet O₂, so MLIP relaxation
  ejects the O₂ (2.84 Å → 6.5 Å, past the 5 Å ADD cutoff → no combustion coordinates).
  For combustion SE-GSM use the **top-level `styrene_butadiene_o2.xyz`** (the hand-placed
  pre-reactive complex, O₂ 3.0 Å over the C=C).
- `orca/styrene_butadiene_o2.xyz`: optimized as a **triplet (UKS, mult 3)** — ORCA *can*
  describe the O₂···fuel interaction. (Pending until that job converges.)
