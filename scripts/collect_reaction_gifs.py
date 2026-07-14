#!/usr/bin/env python3
"""Collect the per-candidate ``reaction.gif`` files of a sampled search into a
single ``<case_dir>/figures/reactions/`` folder, with a self-describing filename
per gif so the reaction can be read off the name alone.

Each sampled-search case (a directory holding ``candidate_search_summary.json``,
e.g. ``runs/combustion_20260707/diphenylpentane``) produces one gif per candidate
scattered across ``iteration_XX/<parent>/<candidate>/reaction.gif``. This script
gathers them into one place and renames each to encode:

    rank{NN}__step{D}[__after-<parents>]__{candidate}__dE{cum}[__barr{B}]__{reaction}.gif

- ``rank{NN}``  global ranking by ΔE (the pipeline's ``ranking_score_delta_e`` /
                Boltzmann order — the same order as ``overall_top_candidates``);
                lower ΔE = more favorable = smaller rank. Zero-padded so the
                folder lists in rank order. Candidates that were excluded from
                ranking (failed / null / duplicate / out-of-domain) are prefixed
                ``unranked`` instead (only collected with ``--all``) and carry
                their ``status`` in the name.
- ``step{D}``   ``D`` = ``path_depth``: ``step1`` is a one-step reaction; ``step2``
                / ``step3`` mark a multi-step product (this gif is that step).
- ``after-..``  the preceding step(s) on the path (``path_candidate_ids[:-1]``);
                absent for one-step reactions. So a 2-step product reads e.g.
                ``rank04__step2__after-cand0050__cand0067__dE-45.6__form-C3-C5.gif``.
- ``{candidate}`` the candidate id (``cand_0067`` -> ``cand0067``).
- ``dE{cum}``   cumulative ΔE vs the root reactant (kcal/mol); comparable across
                steps. ``barr{B}`` is the SE-GSM barrier when one was located.
- ``{reaction}`` the driving-coordinate change (``form-C3-C5_break-C1-O2``).

An ``index.tsv`` (machine-readable) and ``index.md`` (a rank-sorted table) are
written next to the gifs with the full metadata behind each filename.

By default nothing is rendered — this reads ``candidate_search_summary.json`` and
copies/links gifs that already exist (pre-render them with
``scripts/make_reaction_gifs.py``). Pass ``--render`` to render any MISSING gif on
demand instead (CPU-heavy — for a large tree pre-render on Slurm first).

Usage:
    python scripts/collect_reaction_gifs.py DIR [DIR ...] \
        [--all] [--top N] [--symlink] [--render] [--no-clean] [--dry-run]

    DIR   a case dir (has candidate_search_summary.json) OR a parent tree to
          sweep for them, e.g. runs/combustion_20260707
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from reactip.visualize import read_xyz_frames  # noqa: E402  (numpy-only import)

SUMMARY_NAME = "candidate_search_summary.json"


# --------------------------------------------------------------------------
# Label / filename helpers
# --------------------------------------------------------------------------
# describe_reaction mirrors reactip.reporting.describe_reaction, reimplemented
# here so the collector needs no matplotlib/rdkit (it does no rendering).
_VERBS = {"ADD": "form", "BREAK": "break"}


def describe_reaction(driving_coords, symbols=None) -> str:
    parts: list[str] = []
    for line in driving_coords or []:
        toks = str(line).split()
        if len(toks) < 3:
            parts.append(str(line))
            continue
        op, a, b = toks[0].upper(), toks[1], toks[2]
        try:
            i, j = int(a), int(b)
        except ValueError:
            parts.append(str(line))
            continue

        def tag(idx: int) -> str:
            if symbols and 1 <= idx <= len(symbols):
                return f"{symbols[idx - 1]}{idx}"
            return str(idx)

        parts.append(f"{_VERBS.get(op, op.lower())} {tag(i)}-{tag(j)}")
    return ", ".join(parts)


def _safe(s) -> str:
    """Collapse anything not filename-safe to '-'."""
    return re.sub(r"[^A-Za-z0-9_+.-]+", "-", str(s)).strip("-")


def _cid(cid) -> str:
    return str(cid).replace("_", "")  # cand_0067 -> cand0067


def _rxn_tag(driving_coords, symbols) -> str:
    s = describe_reaction(driving_coords, symbols).replace("–", "-")
    parts = [p.strip().replace(" ", "-") for p in s.split(",") if p.strip()]
    return _safe("_".join(parts) or "nochange")


def _de(v) -> str:
    return f"dE{v:+.1f}" if isinstance(v, (int, float)) else "dEna"


def build_name(cand: dict, rank: int | None, width: int, symbols) -> str:
    depth = cand.get("path_depth") or 1
    fields = [f"rank{rank:0{width}d}" if rank is not None else "unranked",
              f"step{depth}"]
    preds = (cand.get("path_candidate_ids") or [])[:-1]
    if preds:
        fields.append("after-" + "-".join(_cid(p) for p in preds))
    fields.append(_cid(cand.get("candidate_id")))
    if rank is None:  # excluded: record why it wasn't ranked
        fields.append(_safe(cand.get("status") or "unknown"))
    fields.append(_de(cand.get("path_product_delta_e")))
    barrier = cand.get("local_ts_barrier_e")
    if isinstance(barrier, (int, float)):
        fields.append(f"barr{barrier:.0f}")
    fields.append(_rxn_tag(cand.get("driving_coords"), symbols))
    return "__".join(fields) + ".gif"


# --------------------------------------------------------------------------
# Search data
# --------------------------------------------------------------------------
def resolve_dir(run_directory, case_dir: Path) -> Path | None:
    """Candidate run dir, resolved to THIS local case tree.

    The recorded ``run_directory`` is an absolute path from the compute node
    (e.g. ``~/.claude-science/.../hpc/<case>_.../iteration_02/.../cand_0145``).
    That path can still exist on disk as a *separate* copy of the tree that lacks
    the locally rendered ``reaction.gif``; so we reconstruct the path relative to
    the local ``case_dir`` FIRST (matching reactip.reporting._resolve_local_path)
    and only fall back to the recorded absolute path when reconstruction fails."""
    if not run_directory:
        return None
    p = Path(run_directory)
    parts = p.parts
    for i, part in enumerate(parts):
        if part == case_dir.name or part.startswith(case_dir.name + "_"):
            local = case_dir.joinpath(*parts[i + 1:])
            if local.exists():
                return local
    if p.exists():
        return p
    return None


def root_symbols(summary: dict, case_dir: Path):
    """Root reactant element symbols (for readable reaction labels); atom order is
    preserved along a path, so the root symbols index every step's driving coords."""
    init = summary.get("initial_xyz_file")
    if init:
        p = Path(init)
        if not p.exists():
            parts = p.parts
            for i, part in enumerate(parts):
                if part == case_dir.name or part.startswith(case_dir.name + "_"):
                    q = case_dir.joinpath(*parts[i + 1:])
                    if q.exists():
                        p = q
                        break
        if p.exists():
            frames = read_xyz_frames(p)
            if frames:
                return frames[0].symbols
    for c in summary.get("candidates", []):
        if c.get("path_depth") == 1:
            d = resolve_dir(c.get("run_directory"), case_dir)
            if d and (d / "reactant.xyz").exists():
                frames = read_xyz_frames(d / "reactant.xyz")
                if frames:
                    return frames[0].symbols
    return None


def rank_map(summary: dict) -> tuple[dict, int]:
    """candidate_id -> global rank, over the ranking-included candidates sorted by
    the pipeline's ΔE ranking score (ascending = most favorable first). This
    reproduces the order of ``overall_top_candidates`` and extends it to every
    included candidate."""
    inc = [c for c in summary.get("candidates", [])
           if c.get("ranking_included")
           and isinstance(c.get("ranking_score_delta_e"), (int, float))]
    inc.sort(key=lambda c: (c["ranking_score_delta_e"], str(c.get("candidate_id"))))
    return {c["candidate_id"]: i + 1 for i, c in enumerate(inc)}, len(inc)


def _path_str(cand: dict) -> str:
    return ">".join(["root"] + [_cid(p) for p in (cand.get("path_candidate_ids") or [])])


def _render_missing_gif(run_dir: Path, duration: float):
    """Render ``<run_dir>/reaction.gif`` on demand (only used with --render).

    The renderer (matplotlib/imageio/rdkit) is imported lazily HERE so the default
    collect path stays numpy-only and light. Returns the gif Path when rendered,
    or None when no trajectory is resolvable in that run dir."""
    from reactip.run_figures import render_run_reaction_gif

    return render_run_reaction_gif(run_dir, overwrite=False, duration=duration)


# --------------------------------------------------------------------------
# Per-case collection
# --------------------------------------------------------------------------
def collect_case(case_dir: Path, *, include_all: bool, top: int, symlink: bool,
                 clean: bool, dry_run: bool, render: bool = False,
                 duration: float = 1.0) -> dict:
    summary = json.loads((case_dir / SUMMARY_NAME).read_text())
    ranks, n_inc = rank_map(summary)
    width = max(2, len(str(max(n_inc, 1))))
    symbols = root_symbols(summary, case_dir)
    out_dir = case_dir / "figures" / "reactions"

    picked: list[dict] = []
    n_no_gif = 0
    n_rendered = 0
    for c in summary.get("candidates", []):
        cid = c.get("candidate_id")
        rk = ranks.get(cid)
        included = rk is not None
        if not included and not include_all:
            continue
        if included and top and rk > top:
            continue
        rd = resolve_dir(c.get("run_directory"), case_dir)
        gif = (rd / "reaction.gif") if rd else None
        if not (gif and gif.exists()):
            # Missing gif: render it on demand with --render (rd must resolve to a
            # local run dir that still holds the SE-GSM trajectory); otherwise skip.
            if render and rd is not None:
                if dry_run:
                    n_rendered += 1  # would render
                    continue
                out = _render_missing_gif(rd, duration)
                if not (out and Path(out).exists()):
                    if included:
                        n_no_gif += 1
                    continue
                n_rendered += 1
                gif = Path(out)
            else:
                if included:
                    n_no_gif += 1
                continue
        picked.append({
            "cand": c, "rank": rk, "included": included, "gif": gif,
            "name": build_name(c, rk, width, symbols),
        })

    picked.sort(key=lambda r: (r["rank"] if r["included"] else 10 ** 9, r["name"]))

    if not dry_run:
        if clean and out_dir.exists():
            for f in out_dir.glob("*.gif"):
                f.unlink()
            for f in ("index.tsv", "index.md"):
                (out_dir / f).unlink(missing_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

    for item in picked:
        dst = out_dir / item["name"]
        item["dst"] = dst
        if dry_run:
            continue
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if symlink:
            os.symlink(os.path.relpath(item["gif"].resolve(), out_dir.resolve()), dst)
        else:
            shutil.copyfile(item["gif"], dst)

    if not dry_run and picked:
        _write_index(out_dir, summary, case_dir, picked, symbols)

    return {
        "case": summary.get("case", case_dir.name),
        "collected": len(picked),
        "ranked": sum(1 for p in picked if p["included"]),
        "unranked": sum(1 for p in picked if not p["included"]),
        "ranked_no_gif": n_no_gif,
        "rendered": n_rendered,
        "out_dir": out_dir,
    }


def _write_index(out_dir: Path, summary: dict, case_dir: Path, picked: list[dict], symbols) -> None:
    cols = ["rank", "included", "path_depth", "after_steps", "candidate_id",
            "path", "dE_cum_kcalmol", "dE_step_kcalmol", "barrier_kcalmol",
            "status", "reaction", "gif"]
    lines = ["\t".join(cols)]
    for item in picked:
        c = item["cand"]
        preds = (c.get("path_candidate_ids") or [])[:-1]
        row = [
            str(item["rank"]) if item["included"] else "",
            "yes" if item["included"] else "no",
            str(c.get("path_depth") or 1),
            ";".join(_cid(p) for p in preds) or "-",
            str(c.get("candidate_id")),
            _path_str(c),
            _num(c.get("path_product_delta_e")),
            _num(c.get("product_delta_e")),
            _num(c.get("local_ts_barrier_e")),
            str(c.get("status") or ""),
            describe_reaction(c.get("driving_coords"), symbols) or "-",
            item["name"],
        ]
        lines.append("\t".join(row))
    (out_dir / "index.tsv").write_text("\n".join(lines) + "\n")

    case = summary.get("case", case_dir.name)
    formula = summary.get("formula", "")
    md = [f"# Reactions — {case} ({formula})", "",
          f"Collected {len(picked)} reaction.gif from `{SUMMARY_NAME}`. "
          "Rank is the global ΔE / Boltzmann ranking (lower ΔE = more favorable). "
          "`step` = path depth (step1 = one-step). ΔE is cumulative vs the root reactant.",
          "",
          "| Rank | Step | Candidate | Path | ΔE cum | Barrier | Reaction | Status | File |",
          "|--:|:--|:--|:--|--:|--:|:--|:--|:--|"]
    for item in picked:
        c = item["cand"]
        md.append("| {r} | {s} | {cid} | {path} | {de} | {b} | {rxn} | {st} | `{f}` |".format(
            r=item["rank"] if item["included"] else "—",
            s=c.get("path_depth") or 1,
            cid=c.get("candidate_id"),
            path=_path_str(c),
            de=_num(c.get("path_product_delta_e")),
            b=_num(c.get("local_ts_barrier_e")) or "—",
            rxn=describe_reaction(c.get("driving_coords"), symbols) or "—",
            st=c.get("status") or "",
            f=item["name"],
        ))
    (out_dir / "index.md").write_text("\n".join(md) + "\n")


def _num(v) -> str:
    return f"{v:.1f}" if isinstance(v, (int, float)) else ""


# --------------------------------------------------------------------------
# Discovery + CLI
# --------------------------------------------------------------------------
def find_cases(root: Path) -> list[Path]:
    if (root / SUMMARY_NAME).exists():
        return [root]
    return sorted({p.parent for p in root.rglob(SUMMARY_NAME)})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("directories", nargs="+", help="case dir(s) or tree(s) to sweep")
    ap.add_argument("--all", action="store_true",
                    help="also collect excluded candidates (failed/null/duplicate), tagged 'unranked'")
    ap.add_argument("--top", type=int, default=0, help="only collect ranked candidates with rank <= N (0 = all)")
    ap.add_argument("--symlink", action="store_true", help="relative symlinks instead of copies")
    ap.add_argument("--render", action="store_true",
                    help="render any MISSING reaction.gif on demand (heavy: matplotlib/imageio/rdkit; "
                         "for a large tree pre-render on Slurm via scripts/make_reaction_gifs.py)")
    ap.add_argument("--duration", type=float, default=1.0,
                    help="seconds per gif frame when --render creates one (default 1.0)")
    ap.add_argument("--no-clean", dest="clean", action="store_false",
                    help="keep existing gifs in figures/reactions/ (default: clear stale *.gif first)")
    ap.add_argument("--dry-run", action="store_true", help="print what would be collected; write nothing")
    args = ap.parse_args()

    if args.render:
        try:
            import imageio  # noqa: F401  (preflight; renderer imports it lazily per-gif)
        except ModuleNotFoundError:
            sys.exit("--render needs imageio/matplotlib (use the `reactip` conda env), or drop "
                     "--render and pre-render with scripts/make_reaction_gifs.py")
        print("--render on: missing gifs are rendered inline (CPU-heavy; prefer "
              "scripts/make_reaction_gifs.py on Slurm for large trees)")

    cases: list[Path] = []
    for d in args.directories:
        root = Path(d)
        if not root.exists():
            print(f"[skip] no such directory: {root}")
            continue
        found = find_cases(root)
        if not found:
            print(f"[skip] no {SUMMARY_NAME} under {root}")
        cases.extend(found)

    cases = sorted(set(cases))
    if not cases:
        print("nothing to do.")
        return
    print(f"{len(cases)} case(s) with {SUMMARY_NAME}")

    mode = "symlink" if args.symlink else "copy"
    totals = {"collected": 0, "ranked": 0, "unranked": 0, "ranked_no_gif": 0,
              "rendered": 0, "cases": 0}
    for case_dir in cases:
        try:
            r = collect_case(case_dir, include_all=args.all, top=args.top,
                             symlink=args.symlink, clean=args.clean, dry_run=args.dry_run,
                             render=args.render, duration=args.duration)
        except Exception as exc:  # never let one bad case abort the sweep
            print(f"  [fail] {case_dir} :: {type(exc).__name__}: {exc}")
            continue
        for k in ("collected", "ranked", "unranked", "ranked_no_gif", "rendered"):
            totals[k] += r[k]
        totals["cases"] += 1
        rendered_note = f" rendered={r['rendered']}" if r["rendered"] else ""
        miss_note = (f" ({r['ranked_no_gif']} ranked lack a gif — pre-render them or pass --render)"
                     if r["ranked_no_gif"] else "")
        verb = "would collect" if args.dry_run else f"{mode} ->"
        print(f"  {r['case']}: {verb} {r['collected']} gif "
              f"(ranked={r['ranked']} unranked={r['unranked']}{rendered_note}){miss_note}  {r['out_dir']}")

    tag = "DRY RUN: " if args.dry_run else ""
    print(f"\n{tag}DONE. cases={totals['cases']} collected={totals['collected']} "
          f"(ranked={totals['ranked']} unranked={totals['unranked']}) "
          f"rendered={totals['rendered']} ranked_without_gif={totals['ranked_no_gif']}")
    if args.dry_run:
        print("(nothing written)")


if __name__ == "__main__":
    main()
