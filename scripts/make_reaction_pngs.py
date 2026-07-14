#!/usr/bin/env python3
"""Generate (or regenerate) a static ``reaction.png`` for every SE-GSM run under
one or more directories: a 2D reactant → product chemical depiction with the
changed bonds highlighted (broken = red on the reactant, formed = green on the
product) and CIP stereochemistry annotated, so you can see *what changed*
without scrubbing the animation.

Companion to ``scripts/make_trajectory_gifs.py``. Regenerates in place from raw
outputs (grown-string XYZ + ``summary.json``); no SE-GSM recomputation. The
reactant/product frames are taken from the trajectory using the summary's
``reactant_node`` / ``product_node`` (falling back to first/last frame), so a
"converged" run that did not actually react is shown honestly as a null reaction.

A run directory is any directory containing a ``summary.json``. By default only
*missing* ``reaction.png`` files are rendered (idempotent); pass ``--overwrite``
to re-render all.

Usage:
    python scripts/make_reaction_pngs.py DIR [DIR ...] [-j JOBS] [-n LIMIT] \
        [--overwrite] [--dry-run]
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "reactip_mpl"))

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def find_run_dirs(root: Path) -> list[Path]:
    """Directories holding a per-run ``summary.json`` (one SE-GSM run each)."""
    return sorted({p.parent for p in root.rglob("summary.json")})


def render_task(payload: dict) -> dict:
    from reactip.run_figures import render_run_reaction_png

    run_dir = payload["run_dir"]
    try:
        out = render_run_reaction_png(run_dir, overwrite=payload["overwrite"])
        if out is None:
            return {"run_dir": run_dir, "status": "no_source"}
        return {"run_dir": run_dir, "status": "ok"}
    except Exception as exc:  # never let one bad run abort the batch
        return {"run_dir": run_dir, "status": "fail", "reason": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("directories", nargs="+", help="runs dirs to sweep")
    ap.add_argument("-j", "--jobs", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 1)))
    ap.add_argument("-n", "--limit", type=int, default=0, help="only first N run dirs (0 = all)")
    ap.add_argument("--overwrite", action="store_true", help="re-render even if reaction.png exists")
    ap.add_argument("--dry-run", action="store_true", help="list what would be rendered; write nothing")
    args = ap.parse_args()

    run_dirs: list[Path] = []
    for d in args.directories:
        root = Path(d)
        if not root.exists():
            print(f"[skip] no such directory: {root}")
            continue
        found = find_run_dirs(root)
        run_dirs.extend(found)
        print(f"{root}: {len(found)} run dirs with summary.json")
    if args.limit:
        run_dirs = run_dirs[: args.limit]
    n = len(run_dirs)
    if not args.overwrite:
        pending = [d for d in run_dirs if not (d / "reaction.png").exists()]
        print(f"total run dirs: {n}   missing reaction.png: {len(pending)} (rendering only these; use --overwrite for all)")
        run_dirs = pending
    else:
        print(f"total run dirs: {n} (rendering all; --overwrite)")
    n = len(run_dirs)

    if args.dry_run:
        for d in run_dirs[:15]:
            print(f"  would write {d / 'reaction.png'}")
        if n > 15:
            print(f"  ... (+{n - 15} more)")
        print("dry run: nothing written.")
        return
    if not n:
        print("nothing to do.")
        return

    # Warm matplotlib's font cache in the parent; forked workers inherit it.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(); plt.close()
    import reactip.run_figures  # noqa: F401

    from concurrent.futures import ProcessPoolExecutor, as_completed

    payloads = [{"run_dir": str(d), "overwrite": args.overwrite} for d in run_dirs]
    counts = {"ok": 0, "no_source": 0, "fail": 0}
    failures: list[dict] = []
    done = 0
    print(f"rendering reaction.png with {args.jobs} workers ...", flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(render_task, p) for p in payloads]
        for fut in as_completed(futs):
            r = fut.result()
            counts[r["status"]] = counts.get(r["status"], 0) + 1
            if r["status"] == "fail":
                failures.append(r)
            done += 1
            if done % 25 == 0 or done == n:
                print(f"  [{done}/{n}] ok={counts['ok']} no_source={counts['no_source']} fail={counts['fail']}", flush=True)

    print(f"\nDONE. wrote={counts['ok']} no_source={counts['no_source']} failed={counts['fail']} total={n}")
    if failures:
        print("failures:")
        for r in failures[:40]:
            print(f"  - {r['run_dir']} :: {r.get('reason')}")


if __name__ == "__main__":
    main()
