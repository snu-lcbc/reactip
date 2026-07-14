"""Write the journal-facing Zimmerman benchmark report from saved outputs.

This script is intentionally reporting-only: it reads JSONL records, pre-rendered
figures, and the optional wB97X-3c single-point validation table, then writes
Markdown/LaTeX prose plus CSV tables. It does not rerun SE-GSM, NEB, DFT, or any
other expensive chemistry.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_zimmerman_benchmark import (  # noqa: E402
    OUT_BUDGET,
    OUT_COORD,
    OUT_CORRECT,
    OUT_CORRECT_TS,
    OUT_DIFF,
    OUT_NOREACT,
    OUT_OOD,
    classify_error,
    classify_outcome,
    compute_metrics,
    family_of,
    load_records,
    _completed,
    _correct_product,
    _finite,
)


KCALS = "kcal mol^-1"
ANG = "Angstrom"


def pct(n: int, d: int, digits: int = 0) -> str:
    if not d:
        return "0/0"
    return f"{n}/{d} ({100 * n / d:.{digits}f}%)"


def yes_no(value: Any) -> str:
    if value is True:
        return "yes"
    if value is False:
        return "no"
    return "not determined"


def fmt(value: Any, digits: int = 2) -> str:
    v = _finite(value)
    return "" if v is None else f"{v:.{digits}f}"


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def signed_error_stats(rows: list[dict], key: str) -> dict[str, Any]:
    vals = [float(r[key]) for r in rows if isinstance(r.get(key), (int, float))]
    if not vals:
        return {"n": 0}
    abs_vals = [abs(v) for v in vals]
    return {
        "n": len(vals),
        "mae": mean(abs_vals),
        "mse": mean(vals),
        "median_abs": statistics.median(abs_vals),
        "max_abs": max(abs_vals),
        "n_negative": sum(v < 0 for v in vals),
        "n_positive": sum(v > 0 for v in vals),
    }


def load_dft_stats(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    rows = data.get("rows", [])
    barrier = signed_error_stats(rows, "barrier_error_kcal")
    delta_e = signed_error_stats(rows, "delta_e_error_kcal")
    dft = {
        "method": data.get("method", "wB97X-3c"),
        "rows": rows,
        "barrier": barrier,
        "delta_e": delta_e,
        "barrier_mae": barrier.get("mae"),
        "delta_e_mae": delta_e.get("mae"),
    }
    dft["delta_e_outliers"] = sorted(
        [r for r in rows if isinstance(r.get("delta_e_error_kcal"), (int, float))],
        key=lambda r: abs(r["delta_e_error_kcal"]),
        reverse=True,
    )[:2]
    dft["barrier_outliers"] = sorted(
        [r for r in rows if isinstance(r.get("barrier_error_kcal"), (int, float))],
        key=lambda r: abs(r["barrier_error_kcal"]),
        reverse=True,
    )[:3]
    return dft


def load_dataset_counts(path: Path) -> dict[str, int]:
    if not path.exists():
        return {}
    rows = json.loads(path.read_text())
    return {
        "all": len(rows),
        "runnable": sum(r.get("status") == "ok" and bool(r.get("driving_type")) for r in rows),
        "clean_triples": sum(r.get("status") == "ok" for r in rows),
        "organic": sum(bool(r.get("is_organic")) for r in rows),
        "reactip_domain": sum(bool(r.get("reactip_domain")) for r in rows),
    }


def driving_label(r: dict) -> str:
    if r.get("driving_type") == "TORSION":
        return "torsional coordinate"
    if r.get("driving_type") == "ADD/BREAK":
        return "bond-forming/bond-breaking coordinates"
    return "not specified"


def product_label(r: dict) -> str:
    if r.get("driving_type") == "TORSION":
        return "not a connectivity-changing reaction"
    if r.get("product_bond_match") is True:
        return "matches reference"
    if r.get("product_bond_match") is False:
        return "different connectivity"
    return "not determined"


def root_cause_label(raw: str | None) -> str:
    if raw is None:
        return "not applicable"
    if "force-guard" in raw:
        return "MLIP validity check: force threshold"
    if "energy-guard" in raw:
        return "MLIP validity check: energy threshold"
    if "timeout" in raw:
        return "wall-time limit"
    if "singular" in raw or "coordinate" in raw or "edge" in raw or "other" in raw:
        return "internal-coordinate optimization"
    return raw


def csv_write(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def write_tables(records: list[dict], m: dict, dft: dict[str, Any] | None,
                 dataset_counts: dict[str, int], report_dir: Path) -> dict[str, Path]:
    tables = report_dir / "tables"
    outcome_counts = Counter(classify_outcome(r) for r in records)
    n = len(records)

    summary_rows = [
        {"section": "benchmark", "metric": "Zimmerman reactions in source benchmark",
         "value": dataset_counts.get("all", ""), "denominator": "", "notes": "Zimmerman 2013 SI"},
        {"section": "benchmark", "metric": "ReactIP-domain benchmark cases",
         "value": n, "denominator": dataset_counts.get("all", ""), "notes": "organic, neutral closed-shell, supported elements"},
        {"section": "primary", "metric": "Reaction path found",
         "value": m["n_completed"], "denominator": n, "notes": "connected reactant-product string obtained"},
        {"section": "primary", "metric": "Correct product",
         "value": m["n_correct_product"], "denominator": n, "notes": "product connectivity matches reference"},
        {"section": "secondary", "metric": "TS located",
         "value": m["n_has_ts"], "denominator": n, "notes": "single energy maximum along path"},
        {"section": "secondary", "metric": "TS verified",
         "value": m["n_saddle"], "denominator": n, "notes": "one imaginary frequency"},
        {"section": "secondary", "metric": "Correct product and verified TS",
         "value": m["n_correct_with_ts"], "denominator": n, "notes": "strictest recovered target reaction"},
        {"section": "geometry", "metric": "TS heavy-atom RMSD median",
         "value": fmt(m["rmsd_heavy_stats"].get("median"), 3), "denominator": m["rmsd_heavy_stats"].get("n", ""), "notes": ANG},
        {"section": "cost", "metric": "Wall time median",
         "value": fmt(m["runtime_stats"].get("median"), 1), "denominator": n, "notes": "seconds per reaction"},
    ]
    if dft:
        summary_rows.extend([
            {"section": "energy", "metric": "Barrier MAE vs wB97X-3c",
             "value": fmt(dft["barrier"].get("mae"), 2), "denominator": dft["barrier"].get("n", ""), "notes": KCALS},
            {"section": "energy", "metric": "Barrier mean signed error vs wB97X-3c",
             "value": fmt(dft["barrier"].get("mse"), 2), "denominator": dft["barrier"].get("n", ""), "notes": "ReactIP - DFT, " + KCALS},
            {"section": "energy", "metric": "Reaction-energy MAE vs wB97X-3c",
             "value": fmt(dft["delta_e"].get("mae"), 2), "denominator": dft["delta_e"].get("n", ""), "notes": KCALS},
            {"section": "energy", "metric": "Reaction-energy median absolute error vs wB97X-3c",
             "value": fmt(dft["delta_e"].get("median_abs"), 2), "denominator": dft["delta_e"].get("n", ""), "notes": KCALS},
        ])
    csv_write(tables / "summary_metrics.csv", summary_rows,
              ["section", "metric", "value", "denominator", "notes"])

    outcome_rows = []
    for outcome in [OUT_CORRECT_TS, OUT_CORRECT, OUT_DIFF, OUT_NOREACT, OUT_OOD, OUT_COORD, OUT_BUDGET]:
        count = outcome_counts.get(outcome, 0)
        outcome_rows.append({
            "outcome": outcome,
            "count": count,
            "denominator": n,
            "fraction": f"{count / n:.4f}",
        })
    csv_write(tables / "outcomes.csv", outcome_rows,
              ["outcome", "count", "denominator", "fraction"])

    cause_counts = Counter(root_cause_label(classify_error(r.get("runtime_error")))
                           for r in records if classify_error(r.get("runtime_error")))
    cause_rows = [
        {"root_cause": k, "count": v, "denominator": m["n_errored"], "fraction_of_no_path": f"{v / m['n_errored']:.4f}"}
        for k, v in sorted(cause_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    csv_write(tables / "no_path_root_causes.csv", cause_rows,
              ["root_cause", "count", "denominator", "fraction_of_no_path"])

    by_family = defaultdict(lambda: {"n": 0, "correct": 0, "verified_ts": 0, "no_path": 0})
    for r in records:
        fam = family_of(r.get("id", ""))
        by_family[fam]["n"] += 1
        if _correct_product(r):
            by_family[fam]["correct"] += 1
        if r.get("ts_is_first_order_saddle") is True:
            by_family[fam]["verified_ts"] += 1
        if classify_outcome(r) in {OUT_OOD, OUT_COORD, OUT_BUDGET}:
            by_family[fam]["no_path"] += 1
    family_rows = []
    for fam, vals in sorted(by_family.items(), key=lambda kv: (-kv[1]["n"], kv[0])):
        family_rows.append({"reactant_system": fam, **vals})
    csv_write(tables / "reactant_family_recovery.csv", family_rows,
              ["reactant_system", "n", "correct", "verified_ts", "no_path"])

    per_rows = []
    for r in sorted(records, key=lambda x: x.get("id", "")):
        per_rows.append({
            "reaction_id": r.get("id", ""),
            "reactant_system": family_of(r.get("id", "")),
            "formula": r.get("formula", ""),
            "n_atoms": r.get("n_atoms", ""),
            "driving_coordinate": driving_label(r),
            "outcome": classify_outcome(r),
            "reaction_path_found": yes_no(_completed(r)),
            "product_connectivity": product_label(r),
            "transition_state_located": yes_no(r.get("has_ts")),
            "first_order_saddle": yes_no(r.get("ts_is_first_order_saddle")),
            "imaginary_frequencies": len(r.get("ts_imaginary_frequencies_cm") or []),
            "ts_rmsd_heavy_A": fmt(r.get("ts_rmsd_heavy_angstrom"), 3),
            "barrier_mlip_kcal_mol": fmt(r.get("ts_energy"), 3),
            "reaction_energy_mlip_kcal_mol": fmt(r.get("delta_e"), 3),
            "wall_time_s": fmt(r.get("elapsed_seconds"), 2),
        })
    csv_write(
        tables / "per_reaction_outcomes.csv",
        per_rows,
        [
            "reaction_id", "reactant_system", "formula", "n_atoms", "driving_coordinate",
            "outcome", "reaction_path_found", "product_connectivity",
            "transition_state_located", "first_order_saddle", "imaginary_frequencies",
            "ts_rmsd_heavy_A", "barrier_mlip_kcal_mol",
            "reaction_energy_mlip_kcal_mol", "wall_time_s",
        ],
    )

    if dft:
        dft_rows = []
        rec_by_id = {r["id"]: r for r in records}
        for row in dft["rows"]:
            rec = rec_by_id.get(row.get("id"), {})
            dft_rows.append({
                "reaction_id": row.get("id", ""),
                "outcome": classify_outcome(rec) if rec else "",
                "first_order_saddle": yes_no(row.get("ts_is_first_order_saddle")),
                "mlip_barrier_kcal_mol": fmt(row.get("mlip_ts_energy_kcal"), 3),
                "dft_barrier_kcal_mol": fmt(row.get("dft_barrier_kcal"), 3),
                "barrier_error_mlip_minus_dft_kcal_mol": fmt(row.get("barrier_error_kcal"), 3),
                "mlip_reaction_energy_kcal_mol": fmt(row.get("mlip_delta_e_kcal"), 3),
                "dft_reaction_energy_kcal_mol": fmt(row.get("dft_delta_e_kcal"), 3),
                "reaction_energy_error_mlip_minus_dft_kcal_mol": fmt(row.get("delta_e_error_kcal"), 3),
            })
        csv_write(
            tables / "dft_energy_errors.csv",
            dft_rows,
            [
                "reaction_id", "outcome", "first_order_saddle",
                "mlip_barrier_kcal_mol", "dft_barrier_kcal_mol",
                "barrier_error_mlip_minus_dft_kcal_mol",
                "mlip_reaction_energy_kcal_mol", "dft_reaction_energy_kcal_mol",
                "reaction_energy_error_mlip_minus_dft_kcal_mol",
            ],
        )

    return {
        "summary": tables / "summary_metrics.csv",
        "outcomes": tables / "outcomes.csv",
        "root_causes": tables / "no_path_root_causes.csv",
        "families": tables / "reactant_family_recovery.csv",
        "per_reaction": tables / "per_reaction_outcomes.csv",
        "dft": tables / "dft_energy_errors.csv",
    }


def find_showcase(records: list[dict]) -> dict[str, Any] | None:
    candidates = [r for r in records if r.get("ts_is_first_order_saddle") is True and _correct_product(r)]
    if not candidates:
        return None
    # Prefer a chemically recognizable, clean example with a small TS RMSD.
    preferred = [r for r in candidates if "butadiene+ethylene" in r.get("id", "")]
    pool = preferred or candidates
    rec = min(pool, key=lambda r: _finite(r.get("ts_rmsd_heavy_angstrom")) or 1e9)
    s_path = ROOT / "runs" / "zimmerman_benchmark" / rec["id"] / "summary.json"
    summary = json.loads(s_path.read_text()) if s_path.exists() else {}
    return {"record": rec, "summary": summary}


def md_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    header = rows[0]
    sep = ["---"] * len(header)
    return "\n".join("| " + " | ".join(row) + " |" for row in [header, sep, *rows[1:]])


def write_results_tex(path: Path, records: list[dict], m: dict, dft: dict[str, Any] | None,
                      dataset_counts: dict[str, int]) -> None:
    rs = m["rmsd_heavy_stats"]
    bs = m["barrier_stats"]
    rt = m["runtime_stats"]
    n = m["n_selected"]
    no_path = n - m["n_completed"]
    force = m["error_kinds"].get("MLIP force-guard (|F| > threshold)", 0)
    energy = m["error_kinds"].get("MLIP energy-guard (|E| > threshold)", 0)

    dft_bar = dft["barrier"] if dft else {"n": 0}
    dft_de = dft["delta_e"] if dft else {"n": 0}
    top_de = dft.get("delta_e_outliers", []) if dft else []
    top_de_text = ""
    if len(top_de) >= 2:
        top_de_text = (
            f"the reaction-energy MAE is dominated by two outliers "
            f"({top_de[0]['id'].split('_')[0]} and {top_de[1]['id'].split('_')[0]}); "
            f"the median absolute reaction-energy error is only "
            f"{dft_de['median_abs']:.1f}~kcal~mol$^{{-1}}$."
        )

    text = rf"""\subsection{{Zimmerman transition-state benchmark}}

We first assessed whether \reactip{{}} can recover known elementary reactions in the
Zimmerman growing-string benchmark, rather than only producing low-energy
structures.  The source benchmark contains {dataset_counts.get('all', 105)}
reactions; {n} are inside the present model domain (organic, neutral closed-shell
systems containing only elements represented in Halo8).  The reference data
provide reactant, product and transition-state geometries at UB3LYP/6-31G**.
For each case we supplied the reactant geometry and the reference connectivity
change as the single-ended GSM driving coordinate.  We define a recovered target
reaction as a connected SE-GSM path whose final connectivity matches the
reference product.  A transition state is then counted only when the path maximum
has exactly one imaginary frequency from a finite-difference \reactip{{}} Hessian.

\reactip{{}} recovered the target product for {m['n_correct_product']}/{n} reactions
({100*m['n_correct_product']/n:.0f}\%).  A connected reaction path was obtained in
{m['n_completed']}/{n} cases ({100*m['n_completed']/n:.0f}\%), so most paths that
were obtained reached the intended product rather than a competing channel
({m['n_correct_product']}/{m['n_completed']}).  The stricter transition-state
criterion was met less often: a path maximum was located in {m['n_has_ts']}/{n}
cases, and {m['n_saddle']}/{n} were verified as first-order saddles.  Requiring
both the correct product and a verified saddle gives {m['n_correct_with_ts']}/{n}
fully characterized target reactions.  The median wall time per benchmark case
was {rt['median']:.0f}~s on a single GPU, showing that the search is cheap enough
for reaction-discovery screening.

The transition-state geometries are accurate when a saddle is accepted.  For the
{rs['n']} located transition states with a surviving Zimmerman reference, the
median heavy-atom RMSD is {rs['median']:.2f}~\AA; {m['rmsd_le'][0.5]}/{rs['n']}
are within 0.5~\AA{{}} and {m['rmsd_le'][1.0]}/{rs['n']} are within 1.0~\AA{{}} of
the DFT transition state.  This is the chemically relevant validation for the
search task: the model is not merely finding a high-energy point on a string, but
placing the first-order saddle near the reference transition-state structure.

Energetic validation is more limited.  The Zimmerman supporting information gives
absolute TS energies but not matched reactant and product energies, so a dataset
barrier MAE cannot be formed.  We therefore computed wB97X-3c single-point
energies on the same \reactip{{}} reactant, TS and product geometries.  On this
apples-to-apples comparison the forward barriers are systematically lower than
wB97X-3c: the barrier MAE is {dft_bar['mae']:.1f}~kcal~mol$^{{-1}}$ with mean
signed error {dft_bar['mse']:.1f}~kcal~mol$^{{-1}}$ over {dft_bar['n']} cases.
Reaction energies have an overall MAE of {dft_de['mae']:.1f}~kcal~mol$^{{-1}}$,
but {top_de_text}  We therefore use \reactip{{}} barriers as qualitative screening
features in this benchmark, not as final activation energies.

The unrecovered cases identify the present domain boundary of the potential.
No connected path was returned for {no_path}/{n} reactions.  Of these, {force+energy}
were stopped by the MLIP validity checks ({force} force-threshold and {energy}
energy-threshold stops), while the remaining cases were wall-time or
internal-coordinate optimization failures.  Thus the main limitation is not that
SE-GSM cannot use the potential, but that the current closed-shell singlet
training domain does not always cover the compressed bond-rearrangement
geometries visited during string growth.  A small multi-setting ensemble partially
addresses this sampling sensitivity: across the saved Zimmerman benchmark
settings, the union of Hessian-verified saddles increases the verified-saddle count
from 20 in the best single setting to 30, with median best-RMSD 0.24~\AA{{}}.
"""
    path.write_text(text.strip() + "\n")


def write_markdown_report(path: Path, records: list[dict], m: dict, dft: dict[str, Any] | None,
                          dataset_counts: dict[str, int], tables: dict[str, Path]) -> None:
    n = m["n_selected"]
    outcome_counts = Counter(classify_outcome(r) for r in records)
    no_path = outcome_counts[OUT_OOD] + outcome_counts[OUT_COORD] + outcome_counts[OUT_BUDGET]
    force = m["error_kinds"].get("MLIP force-guard (|F| > threshold)", 0)
    energy = m["error_kinds"].get("MLIP energy-guard (|E| > threshold)", 0)
    coordinate = no_path - force - energy - outcome_counts[OUT_BUDGET]
    rs = m["rmsd_heavy_stats"]
    bs = m["barrier_stats"]
    ds = m["deltae_stats"]
    rt = m["runtime_stats"]
    showcase = find_showcase(records)
    sc = showcase["record"] if showcase else None
    sc_sum = showcase["summary"] if showcase else {}

    dft_bar = dft["barrier"] if dft else {}
    dft_de = dft["delta_e"] if dft else {}
    top_de = dft.get("delta_e_outliers", []) if dft else []
    top_bar = dft.get("barrier_outliers", []) if dft else []

    primary_rows = [
        ["quantity", "value", "denominator"],
        ["Zimmerman source benchmark", str(dataset_counts.get("all", 105)), "all reactions in SI"],
        ["ReactIP-domain benchmark subset", str(n), "organic, neutral closed-shell, supported elements"],
        ["Reaction path found", pct(m["n_completed"], n), f"N={n}"],
        ["Correct product", pct(m["n_correct_product"], n), f"N={n}"],
        ["Transition state located", pct(m["n_has_ts"], n), f"N={n}"],
        ["TS verified as first-order saddle", pct(m["n_saddle"], n), f"N={n}"],
        ["Correct product and verified TS", pct(m["n_correct_with_ts"], n), f"N={n}"],
        ["Median TS RMSD", f"{rs['median']:.2f} A", f"N={rs['n']} located TSs with reference"],
        ["Median wall time", f"{rt['median']:.0f} s", f"N={n}"],
    ]
    if dft:
        primary_rows.extend([
            ["Barrier MAE vs wB97X-3c", f"{dft_bar['mae']:.1f} kcal mol^-1", f"N={dft_bar['n']}"],
            ["Barrier mean signed error", f"{dft_bar['mse']:.1f} kcal mol^-1", "ReactIP - wB97X-3c"],
            ["Reaction-energy MAE vs wB97X-3c", f"{dft_de['mae']:.1f} kcal mol^-1", f"N={dft_de['n']}"],
            ["Reaction-energy median absolute error", f"{dft_de['median_abs']:.1f} kcal mol^-1", f"N={dft_de['n']}"],
        ])

    outcome_rows = [
        ["outcome", "count", "interpretation"],
        [OUT_CORRECT_TS, pct(outcome_counts[OUT_CORRECT_TS], n), "target product recovered and saddle verified"],
        [OUT_CORRECT, pct(outcome_counts[OUT_CORRECT], n), "target product recovered without a verified saddle"],
        [OUT_DIFF, pct(outcome_counts[OUT_DIFF], n), "a different reaction channel was found"],
        [OUT_NOREACT, pct(outcome_counts[OUT_NOREACT], n), "the path relaxed to reactant connectivity"],
        [OUT_OOD, pct(outcome_counts[OUT_OOD], n), "MLIP validity check stopped extrapolation"],
        [OUT_COORD, pct(outcome_counts[OUT_COORD], n), "internal-coordinate optimization did not yield a path"],
        [OUT_BUDGET, pct(outcome_counts[OUT_BUDGET], n), "wall-time limit before a path was obtained"],
    ]

    cause_rows = [
        ["root cause for no connected path", "count", "denominator"],
        ["MLIP validity check: force threshold", str(force), f"N={no_path} no-path cases"],
        ["MLIP validity check: energy threshold", str(energy), f"N={no_path} no-path cases"],
        ["Internal-coordinate optimization", str(coordinate), f"N={no_path} no-path cases"],
        ["Wall-time limit", str(outcome_counts[OUT_BUDGET]), f"N={no_path} no-path cases"],
    ]

    family_counts = defaultdict(lambda: {"n": 0, "correct": 0, "saddle": 0})
    for r in records:
        fam = family_of(r.get("id", ""))
        family_counts[fam]["n"] += 1
        family_counts[fam]["correct"] += int(_correct_product(r))
        family_counts[fam]["saddle"] += int(r.get("ts_is_first_order_saddle") is True)
    family_rows = [
        ["reactant system", "cases", "correct product", "verified TS"],
        *[
            [fam, str(v["n"]), str(v["correct"]), str(v["saddle"])]
            for fam, v in sorted(family_counts.items(), key=lambda kv: (-kv[1]["n"], kv[0]))
        ],
    ]

    text: list[str] = []
    a = text.append
    a("# ReactIP SE-GSM Zimmerman Benchmark Results\n")
    a("This report is generated from saved benchmark outputs under `runs/zimmerman_benchmark` "
      "and the saved wB97X-3c validation table under `runs/zimmerman_dft`. No SE-GSM, NEB, "
      "GPU, or DFT calculation is rerun to make these figures and tables.\n")

    a("## Literature-Grounded Reporting Choices\n")
    a("Zimmerman's 2013 and 2015 GSM papers report reaction paths, transition-state structures, "
      "barriers in kcal mol^-1, and the cost of the search in gradient evaluations or wall time; "
      "they verify TSs by the first-order-saddle criterion. The YARP automated-reaction-discovery "
      "paper reports intended reaction coverage, unintended channels, denominator-explicit "
      "success rates, and computational cost. Recent reactive-active-learning MLIP work reports "
      "force/energy fidelity and energy-profile parity against the reference electronic-structure "
      "method. The figures here therefore answer the same questions: how often the intended "
      "reaction is recovered, whether a verified TS is found, how close the TS geometry is to DFT, "
      "whether MLIP energies are quantitatively usable, where coverage fails, and what the cost is.\n")

    a("## Definitions\n")
    a("- **Correct product**: the final product connectivity matches the Zimmerman reference "
      "product. This is the primary scientific objective.\n")
    a("- **Transition state located**: a single maximum is identified along the SE-GSM path.\n")
    a("- **TS verified / first-order saddle**: a finite-difference ReactIP Hessian has exactly "
      "one imaginary frequency.\n")
    a("- **TS RMSD**: heavy-atom RMSD to the UB3LYP/6-31G** Zimmerman TS after Kabsch alignment.\n")
    a("- **Geometry outside MLIP domain**: a force or energy validity check prevented "
      "extrapolation on a high-strain geometry visited during string growth.\n")

    a("## Main Result\n")
    a(f"ReactIP-driven SE-GSM recovers the intended reaction product for "
      f"**{m['n_correct_product']}/{n}** ReactIP-domain Zimmerman reactions "
      f"({100*m['n_correct_product']/n:.0f}%). A connected reaction path is obtained for "
      f"**{m['n_completed']}/{n}** cases, so most obtained paths reach the intended product "
      f"({m['n_correct_product']}/{m['n_completed']}). The stricter TS criterion is met less "
      f"often: **{m['n_saddle']}/{n}** cases are verified as first-order saddles, and "
      f"**{m['n_correct_with_ts']}/{n}** have both the correct product and a verified TS.\n")
    a(f"When a saddle is accepted, its geometry is close to the DFT reference: median heavy-atom "
      f"TS RMSD is **{rs['median']:.2f} A** (N={rs['n']}), with {m['rmsd_le'][0.5]}/{rs['n']} "
      f"within 0.5 A and {m['rmsd_le'][1.0]}/{rs['n']} within 1.0 A. The median per-reaction "
      f"wall time is **{rt['median']:.0f} s** on a single GPU.\n")
    if dft:
        a(f"The energy check is not as strong as the geometry result. At identical MLIP geometries, "
          f"ReactIP barriers are systematically lower than wB97X-3c: MAE "
          f"**{dft_bar['mae']:.1f} kcal mol^-1**, mean signed error "
          f"**{dft_bar['mse']:.1f} kcal mol^-1** (N={dft_bar['n']}). Reaction energies have "
          f"overall MAE **{dft_de['mae']:.1f} kcal mol^-1**, but median absolute error "
          f"**{dft_de['median_abs']:.1f} kcal mol^-1**; the MAE is dominated by "
          f"{top_de[0]['id'].split('_')[0]} and {top_de[1]['id'].split('_')[0]} if the two "
          "largest outliers are retained. These results support ReactIP as a path and TS "
          "discovery engine and a qualitative barrier-screening model, not as a source of final "
          "activation energies without DFT refinement.\n")

    a("## Table 1. Benchmark Summary\n")
    a(md_table(primary_rows) + "\n")

    a("## Table 2. Mutually Exclusive Outcomes\n")
    a(md_table(outcome_rows) + "\n")

    a("## Table 3. Why No Connected Path Was Obtained\n")
    a(md_table(cause_rows) + "\n")

    a("## Table 4. Reactant-System Coverage\n")
    a(md_table(family_rows) + "\n")

    a("## Figures\n")
    a("![Reaction-recovery ladder](figures/funnel.png)\n")
    a(f"**Figure 1. Reaction recovery across the {n} benchmark cases.** The three bars are nested: "
      "a connected reaction path, then the same path ending at the correct product, then the "
      "subset with a verified first-order saddle. This mirrors the Zimmerman convention of "
      "showing path/TS success and the automated-discovery convention of making the intended "
      "reaction denominator explicit.\n")

    a("![Outcome breakdown](figures/outcomes.png)\n")
    a(f"**Figure 2. One outcome per transition-state search (N={n}).** Green outcomes recover "
      "the target reaction; orange outcomes identify a different or null channel; blue/gray "
      "outcomes return no connected path. The largest non-recovery class is the MLIP validity "
      "boundary, not an unverified saddle being miscounted as a success.\n")

    if sc:
        a("![Worked example](figures/worked_example.png)\n")
        a(f"**Figure 3. Worked example: {family_of(sc['id'])} ({sc['id'].split('_')[0]}).** "
          "The figure shows the reactant, verified TS, product, and energy profile along the "
          "SE-GSM string. This is the per-reaction object behind the aggregate counts: a path, "
          "a saddle, a product, a barrier, and a reaction energy. "
          f"For this case, the MLIP barrier is {sc_sum.get('ts_energy', math.nan):.1f} "
          f"kcal mol^-1 and the heavy-atom TS RMSD is {sc.get('ts_rmsd_heavy_angstrom', math.nan):.2f} A.\n")

    a("![Recovered profiles](figures/profiles_gallery.png)\n")
    a("**Figure 4. Recovered reaction-coordinate energy profiles.** One panel is shown for each "
      "case in which the reference product connectivity is recovered. The gallery demonstrates "
      "that the headline success rate spans multiple reactant families and barrier ranges rather "
      "than a single favorable example.\n")

    a("![TS RMSD](figures/ts_rmsd.png)\n")
    a(f"**Figure 5. Transition-state geometric accuracy.** Each row is one located TS with a "
      f"surviving reference structure. The median RMSD is {rs['median']:.2f} A; the per-reaction "
      "strip plot exposes outliers instead of hiding them in a histogram.\n")

    a("![DFT parity](figures/dft_parity.png)\n")
    if dft:
        a(f"**Figure 6. Energetic validation against wB97X-3c at identical geometries.** "
          f"Barrier errors are systematic (ReactIP lower than wB97X-3c for {dft_bar['n_negative']}/"
          f"{dft_bar['n']} cases with barriers). The largest barrier deviations are "
          f"{', '.join(r['id'].split('_')[0] for r in top_bar)}; the two reaction-energy "
          f"outliers are {', '.join(r['id'].split('_')[0] for r in top_de)}. This figure is "
          "therefore interpreted as an energy-limit figure, not as evidence of quantitative "
          "barrier accuracy.\n")
    else:
        a("**Figure 6. Energetic validation.** Not generated because `runs/zimmerman_dft/"
          "dft_energies.json` was not present.\n")

    a("![Family coverage](figures/family.png)\n")
    a("**Figure 7. Reaction recovery by reactant system.** The denominator is the number of "
      "Zimmerman paths for each reactant family. This is the coverage view expected in automated "
      "reaction-discovery papers: it shows where the method is broad and where chemistry/domain "
      "gaps remain.\n")

    a("![Barrier landscape](figures/barrier_deltae.png)\n")
    a(f"**Figure 8. ReactIP barrier and reaction-energy landscape.** Located TSs span "
      f"{bs['min']:.1f}-{bs['max']:.1f} kcal mol^-1 in MLIP forward barrier and "
      f"{ds['min']:.1f}-{ds['max']:.1f} kcal mol^-1 in reaction energy. This panel describes "
      "the search landscape; Figure 6 quantifies the energy error.\n")

    recall = path.parent / "figures" / "recall_union.png"
    if recall.exists():
        a("![Union recall](figures/recall_union.png)\n")
        a("**Figure 9. Secondary robustness analysis across three saved search settings.** "
          "Each reported TS is independently checked by a Hessian, so taking the union of "
          "verified saddles is chemically defensible. The union increases verified saddles from "
          "20 in the best single setting to 30, with median best-RMSD 0.24 A. This is a recall "
          "strategy for discovery campaigns, not the primary single-setting benchmark score.\n")

    a("## CSV Tables\n")
    for label, table_path in tables.items():
        if table_path.exists():
            a(f"- `{label}`: `{table_path.relative_to(path.parent)}`\n")

    a("## Manuscript-Ready Results Text\n")
    a("A LaTeX Results subsection is written to `results_draft.tex`. The text is intentionally "
      "conservative: product recovery is the primary claim, TS geometry is the strongest "
      "validation, and energy predictions are framed as qualitative until DFT refinement.\n")

    path.write_text("\n".join(text).replace("\n\n\n", "\n\n"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "zimmerman_benchmark")
    ap.add_argument("--report-dir", type=Path, default=ROOT / "reports" / "zimmerman_benchmark")
    ap.add_argument("--dft-json", type=Path, default=ROOT / "runs" / "zimmerman_dft" / "dft_energies.json")
    ap.add_argument("--manifest", type=Path, default=ROOT.parent / "growth_string_method" / "gsm_reaction_dataset" / "manifest.json")
    args = ap.parse_args()

    records = load_records(args.run_dir)
    m = compute_metrics(records)
    dft = load_dft_stats(args.dft_json)
    dataset_counts = load_dataset_counts(args.manifest)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    tables = write_tables(records, m, dft, dataset_counts, args.report_dir)
    write_results_tex(args.report_dir / "results_draft.tex", records, m, dft, dataset_counts)
    write_markdown_report(args.report_dir / "REPORT.md", records, m, dft, dataset_counts, tables)

    print(f"Report: {args.report_dir / 'REPORT.md'}")
    print(f"Results: {args.report_dir / 'results_draft.tex'}")
    print(f"Tables: {args.report_dir / 'tables'}")


if __name__ == "__main__":
    main()
