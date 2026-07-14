"""Compare two Zimmerman benchmark runs (e.g. v1 baseline vs v2 gentler-growth).

Loads the per-reaction records of two run directories and reports the change in
recall/quality, plus the explicit list of reactions that flipped (recovered:
failure → located TS; regressed: TS → failure). Use it to judge whether a
parameter change actually helped, and where.

    python scripts/compare_zimmerman_runs.py \
        --baseline runs/zimmerman_benchmark \
        --candidate runs/zimmerman_benchmark_v2 \
        --baseline-label v1_dqmag0.8_f500 \
        --candidate-label v2_dqmag0.5_f1000 \
        --out reports/zimmerman_benchmark/COMPARISON.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_zimmerman_benchmark import (  # noqa: E402
    classify_error, compute_metrics, load_records,
)


def _outcome(r: dict) -> str:
    if r.get("has_ts"):
        return "saddle" if r.get("ts_is_first_order_saddle") is True else "ts_unverified"
    k = classify_error(r.get("runtime_error"))
    if k:
        if "force-guard" in k:
            return "force_abort"
        if "energy-guard" in k:
            return "energy_abort"
        if "timeout" in k:
            return "timeout"
        return "pygsm_error"
    return "no_ts"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--baseline-label", default="baseline")
    ap.add_argument("--candidate-label", default="candidate")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    base = {r["id"]: r for r in load_records(Path(args.baseline))}
    cand = {r["id"]: r for r in load_records(Path(args.candidate))}
    mb = compute_metrics(list(base.values()))
    mc = compute_metrics(list(cand.values()))
    bl, cl = args.baseline_label, args.candidate_label

    ids = sorted(set(base) & set(cand))
    recovered, regressed, changed = [], [], []
    for rid in ids:
        ob, oc = _outcome(base[rid]), _outcome(cand[rid])
        b_ts = base[rid].get("has_ts")
        c_ts = cand[rid].get("has_ts")
        if not b_ts and c_ts:
            recovered.append((rid, ob, oc, cand[rid]))
        elif b_ts and not c_ts:
            regressed.append((rid, ob, oc))
        elif ob != oc:
            changed.append((rid, ob, oc))

    L = []
    A = L.append
    A(f"# Benchmark comparison — {bl} vs {cl}\n")
    A(f"Baseline = `{args.baseline}` ({bl}); candidate = `{args.candidate}` ({cl}). "
      f"{len(ids)} reactions in common.\n")

    A("## Aggregate change\n")
    A(f"| metric | {bl} | {cl} | Δ |")
    A("|---|--:|--:|--:|")
    def row(label, kb, kc):
        d = kc - kb
        A(f"| {label} | {kb} | {kc} | {'+' if d >= 0 else ''}{d} |")
    row("located a unique TS", mb["n_has_ts"], mc["n_has_ts"])
    row("verified first-order saddle", mb["n_saddle"], mc["n_saddle"])
    row("product bond-graph match (AB)", mb["n_prod_match"], mc["n_prod_match"])
    row("aborted on runtime error", mb["n_errored"], mc["n_errored"])
    fb = mb["error_kinds"]; fc = mc["error_kinds"]
    for k in sorted(set(fb) | set(fc)):
        row(f"— {k}", fb.get(k, 0), fc.get(k, 0))
    rb = mb["rmsd_heavy_stats"]; rc = mc["rmsd_heavy_stats"]
    if rb and rc:
        A(f"| TS RMSD heavy median (Å) | {rb['median']:.2f} (n={rb['n']}) | "
          f"{rc['median']:.2f} (n={rc['n']}) | {rc['median'] - rb['median']:+.2f} |")
    A("")

    A(f"## Recovered ({len(recovered)}): failure in {bl} → located TS in {cl}\n")
    if recovered:
        A("| id | " + bl + " | " + cl + " | saddle? | TS RMSD heavy (Å) |")
        A("|---|---|---|:--:|--:|")
        for rid, ob, oc, rec in recovered:
            rmsd = rec.get("ts_rmsd_heavy_angstrom")
            sad = rec.get("ts_is_first_order_saddle")
            A(f"| {rid} | {ob} | {oc} | {'✓' if sad else ('✗' if sad is False else '—')} | "
              f"{f'{rmsd:.2f}' if isinstance(rmsd, (int, float)) else '—'} |")
    else:
        A("_none_")
    A("")

    A(f"## Regressed ({len(regressed)}): located TS in {bl} → failure in {cl}\n")
    if regressed:
        A("| id | " + bl + " | " + cl + " |")
        A("|---|---|---|")
        for rid, ob, oc in regressed:
            A(f"| {rid} | {ob} | {oc} |")
    else:
        A("_none_")
    A("")

    A(f"## Other outcome changes ({len(changed)})\n")
    if changed:
        A("| id | " + bl + " | " + cl + " |")
        A("|---|---|---|")
        for rid, ob, oc in changed:
            A(f"| {rid} | {ob} | {oc} |")
    else:
        A("_none_")
    A("")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L))
    print(f"{bl}: TS={mb['n_has_ts']} saddle={mb['n_saddle']} aborts={mb['n_errored']}")
    print(f"{cl}: TS={mc['n_has_ts']} saddle={mc['n_saddle']} aborts={mc['n_errored']}")
    print(f"recovered={len(recovered)} regressed={len(regressed)} other-changes={len(changed)}")
    print(f"comparison -> {out}")


if __name__ == "__main__":
    main()
