"""Render per-reaction trajectory.gif / trajectory.sdf for Zimmerman benchmark runs.

Reads the raw pyGSM outputs already written by ``benchmark_zimmerman.py``
(``grown_string_*.xyz`` / ``opt_converged_*.xyz``) in each reaction directory and
(re)writes ``trajectory.gif`` and ``trajectory.sdf`` there. This is a pure
post-processing / plotting step: it does NOT run SE-GSM and does NOT need the
MLIP or a GPU, so trajectories can be regenerated at any time without re-running
the (expensive) search jobs.

    python scripts/render_zimmerman_trajectories.py \
        --run-dir runs/zimmerman_benchmark           # all reactions
    python scripts/render_zimmerman_trajectories.py \
        --run-dir runs/zimmerman_benchmark --only Z075   # one/few
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from reactip.utils import (  # noqa: E402
    export_trajectory_artifacts,
    find_preferred_trajectory_source,
)


def _meta(case_dir: Path) -> dict:
    rec = case_dir / "benchmark_record.json"
    if rec.exists():
        try:
            return json.loads(rec.read_text())
        except Exception:
            return {}
    return {}


def render_one(case_dir: Path, run_id: int) -> dict:
    meta = _meta(case_dir)
    rid = meta.get("id", case_dir.name)
    try:
        source = find_preferred_trajectory_source(case_dir, run_id)
    except Exception as exc:
        return {"id": rid, "ok": False, "reason": f"no trajectory source: {exc}"}
    info = export_trajectory_artifacts(
        source,
        case_dir,
        case_name=rid,
        reaction_label=meta.get("reactant_name") or rid,
        formula=meta.get("formula") or "",
    )
    paths = info.get("artifact_paths", {})
    return {
        "id": rid,
        "ok": True,
        "frames": info.get("frame_count"),
        "gif": paths.get("trajectory_gif"),
        "sdf": paths.get("trajectory_sdf"),
        "warnings": info.get("warnings"),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="Benchmark output root (contains Z*/ case dirs).")
    ap.add_argument("--only", default=None, help="Comma-separated reaction ids/prefixes (default: all).")
    ap.add_argument("--run-id", type=int, default=0)
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir).resolve()
    only = {s.strip() for s in args.only.split(",")} if args.only else None

    case_dirs = sorted(d for d in run_dir.glob("Z*") if d.is_dir())
    if only is not None:
        case_dirs = [d for d in case_dirs if d.name in only or d.name.split("_")[0] in only]

    print(f"[render] {len(case_dirs)} reaction dirs under {run_dir}")
    n_ok = n_gif = 0
    for case_dir in case_dirs:
        res = render_one(case_dir, args.run_id)
        if res["ok"]:
            n_ok += 1
            if res.get("gif"):
                n_gif += 1
            print(f"  {res['id']:<32} frames={res.get('frames')} gif={'✓' if res.get('gif') else '—'}")
        else:
            print(f"  {res['id']:<32} SKIP ({res['reason']})")
    print(f"[render] done: {n_ok}/{len(case_dirs)} rendered, {n_gif} GIFs written")


if __name__ == "__main__":
    main()
