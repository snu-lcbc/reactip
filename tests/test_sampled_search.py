from __future__ import annotations

import shutil
import sys
from pathlib import Path

REACTIP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REACTIP_ROOT))

import run_se_gsm as research_runner
from reactip.sampling import generate_driving_coordinate_pool


def _make_candidate(**overrides):
    """A minimal eligible candidate dict for ranking-layer tests."""
    candidate = {
        "candidate_id": "cand_0001",
        "parent_id": "root",
        "driving_coords": ["BREAK 1 2", "ADD 2 4"],
        "status": "converged_ts",
        "exit_code": 0,
        "runtime_error": None,
        "product_xyz": "/tmp/p.xyz",
        "product_bond_added": 1,
        "product_bond_removed": 1,
        "product_bond_signature": ["C0-C1"],
        "has_ts": True,
        "path_all_steps_have_ts": True,
        "ranking_score_delta_e": 5.0,
        "local_product_delta_e": 5.0,
        "path_product_delta_e": 5.0,
    }
    candidate.update(overrides)
    return candidate


DIELS_ALDER_XYZ = (
    REACTIP_ROOT
    / "examples"
    / "benchmark_cases"
    / "butadiene_ethylene_diels_alder__C6H10"
    / "reactant.xyz"
)
DIELS_ALDER_TARGET = (("ADD", 1, 5), ("ADD", 4, 6))


def test_default_two_add_pool_includes_benchmark_diels_alder_candidate():
    pool = generate_driving_coordinate_pool(DIELS_ALDER_XYZ, modes="two_add")

    assert DIELS_ALDER_TARGET in pool
    for coord_set in pool:
        add_atoms = [atom for op, a, b in coord_set if op == "ADD" for atom in (a, b)]
        assert len(add_atoms) == len(set(add_atoms))


def test_ranked_population_view_filters_nonconverged_candidates():
    candidates = [
        {
            "candidate_id": "bad",
            "parent_id": "root",
            "driving_coords": ["ADD 1 2"],
            "ranking_score_delta_e": -10.0,
            "status": "ended_early_no_ts",
            "exit_code": 0,
            "runtime_error": None,
            "product_xyz": "/tmp/bad.xyz",
            "has_ts": False,
        },
        {
            "candidate_id": "good",
            "parent_id": "root",
            "driving_coords": ["ADD 1 3"],
            "ranking_score_delta_e": 2.0,
            "status": "converged_no_ts",
            "exit_code": 0,
            "runtime_error": None,
            "product_xyz": "/tmp/good.xyz",
            "has_ts": False,
        },
    ]

    ranked = research_runner._ranked_population_view(
        candidates,
        temperature=298.15,
        score_mode="thermodynamic",
        min_quality="converged",
    )

    assert [row["candidate_id"] for row in ranked] == ["good"]
    assert candidates[0]["ranking_exclusion_reason"] == (
        "status 'ended_early_no_ts' is below converged quality"
    )
    assert candidates[1]["ranking_included"] is True


def test_ranked_population_view_excludes_null_reactions():
    candidates = [
        {
            "candidate_id": "null_reaction",
            "parent_id": "root",
            "driving_coords": ["ADD 1 5"],
            "ranking_score_delta_e": -0.2,
            "status": "converged_ts",
            "exit_code": 0,
            "runtime_error": None,
            "product_xyz": "/tmp/null.xyz",
            "product_bond_added": 0,
            "product_bond_removed": 0,
            "has_ts": True,
        },
        {
            "candidate_id": "real_reaction",
            "parent_id": "root",
            "driving_coords": ["BREAK 1 2", "ADD 2 4"],
            "ranking_score_delta_e": 12.0,
            "status": "converged_ts",
            "exit_code": 0,
            "runtime_error": None,
            "product_xyz": "/tmp/real.xyz",
            "product_bond_added": 1,
            "product_bond_removed": 1,
            "has_ts": True,
        },
    ]

    ranked = research_runner._ranked_population_view(
        candidates,
        temperature=298.15,
        score_mode="thermodynamic",
        min_quality="converged",
        require_bond_change=True,
    )

    assert [row["candidate_id"] for row in ranked] == ["real_reaction"]
    assert candidates[0]["ranking_exclusion_reason"] == (
        "null reaction: product bond graph identical to reactant"
    )

    legacy = research_runner._ranked_population_view(
        candidates,
        temperature=298.15,
        score_mode="thermodynamic",
        min_quality="converged",
        require_bond_change=False,
    )
    assert [row["candidate_id"] for row in legacy] == ["null_reaction", "real_reaction"]


def test_ranking_excludes_out_of_domain_delta_e():
    candidates = [
        _make_candidate(
            candidate_id="ood",
            ranking_score_delta_e=-2594.0,
            local_product_delta_e=-2594.0,
            path_product_delta_e=-2594.0,
            product_bond_signature=["C0-C1", "C1-C2"],
        ),
        _make_candidate(
            candidate_id="ok",
            ranking_score_delta_e=-12.0,
            local_product_delta_e=-12.0,
            path_product_delta_e=-12.0,
            product_bond_signature=["C0-C3"],
        ),
    ]
    ranked = research_runner._ranked_population_view(
        candidates,
        temperature=298.15,
        score_mode="thermodynamic",
        min_quality="converged",
        max_abs_delta_e=500.0,
    )
    assert [row["candidate_id"] for row in ranked] == ["ok"]
    assert "implausible" in candidates[0]["ranking_exclusion_reason"]
    # Disabling the clamp lets the out-of-domain value back in.
    ranked_off = research_runner._ranked_population_view(
        candidates,
        temperature=298.15,
        score_mode="thermodynamic",
        min_quality="converged",
        max_abs_delta_e=0.0,
    )
    assert {row["candidate_id"] for row in ranked_off} == {"ood", "ok"}


def test_ranking_dedupes_identical_products():
    candidates = [
        _make_candidate(
            candidate_id="worse",
            ranking_score_delta_e=8.0,
            local_product_delta_e=8.0,
            path_product_delta_e=8.0,
            product_bond_signature=["C0-C1"],
        ),
        _make_candidate(
            candidate_id="better",
            ranking_score_delta_e=2.0,
            local_product_delta_e=2.0,
            path_product_delta_e=2.0,
            product_bond_signature=["C0-C1"],
        ),
    ]
    ranked = research_runner._ranked_population_view(
        candidates,
        temperature=298.15,
        score_mode="thermodynamic",
        min_quality="converged",
    )
    assert [row["candidate_id"] for row in ranked] == ["better"]
    assert candidates[0]["ranking_exclusion_reason"] == "duplicate product of better"
    assert candidates[0]["duplicate_of"] == "better"


def test_symmetry_invariant_dedupe_merges_mirror_products():
    """Two candidates that are the same product up to atom relabeling (different
    index-aware signatures, same canonical signature) must merge into one."""
    candidates = [
        _make_candidate(
            candidate_id="mirror_a",
            ranking_score_delta_e=2.5,
            local_product_delta_e=2.5,
            path_product_delta_e=2.5,
            status="converged_no_ts",
            has_ts=False,
            product_bond_signature=["C0-C1", "O2-C3"],   # index-aware: distinct
            product_canonical_signature="CANON_SAME",
        ),
        _make_candidate(
            candidate_id="mirror_b",
            ranking_score_delta_e=2.6,
            local_product_delta_e=2.6,
            path_product_delta_e=2.6,
            status="converged_no_ts",
            has_ts=False,
            product_bond_signature=["C1-C2", "O0-C3"],   # index-aware: distinct
            product_canonical_signature="CANON_SAME",     # canonical: identical
        ),
    ]
    ranked = research_runner._ranked_population_view(
        candidates,
        temperature=298.15,
        score_mode="thermodynamic",
        min_quality="converged",
    )
    # Only the better representative survives; population is not split 50/50.
    assert [row["candidate_id"] for row in ranked] == ["mirror_a"]
    assert ranked[0]["relative_population"] == 1.0
    assert candidates[1]["duplicate_of"] == "mirror_a"


def test_ranked_rows_carry_honest_semantic_fields():
    """Every ranked row must expose the defensible-ranking fields."""
    candidates = [
        _make_candidate(
            candidate_id="no_ts",
            status="converged_no_ts", has_ts=False,
            path_all_steps_have_ts=False, ts_is_first_order_saddle=None,
            ranking_score_delta_e=2.0, local_product_delta_e=2.0,
            path_product_delta_e=2.0,
            product_bond_added=1, product_bond_removed=2,  # fragmentation
        ),
        _make_candidate(
            candidate_id="verified_ts",
            status="converged_ts", has_ts=True,
            path_all_steps_have_ts=True, ts_is_first_order_saddle=True,
            ranking_score_delta_e=3.0, local_product_delta_e=3.0,
            path_product_delta_e=3.0,
            product_bond_added=1, product_bond_removed=1,
            product_bond_signature=["C0-C2"],
        ),
    ]
    ranked = research_runner._ranked_population_view(
        candidates, temperature=298.15,
        score_mode="thermodynamic", min_quality="converged",
    )
    by_id = {row["candidate_id"]: row for row in ranked}
    assert by_id["no_ts"]["kinetics_status"] == "no_ts_thermodynamic_only"
    assert by_id["no_ts"]["is_fragmentation"] is True
    assert by_id["verified_ts"]["kinetics_status"] == "ts_verified"
    assert by_id["verified_ts"]["is_fragmentation"] is False
    # relative_stability_score mirrors the population weight.
    for row in ranked:
        assert row["relative_stability_score"] == row["relative_population"]


def test_kinetic_score_uses_rate_limiting_barrier():
    parent = {
        "path_product_delta_e": 0.0,
        "path_kinetic_barrier_sum": 10.0,
        "path_rate_limiting_barrier_e": 10.0,
        "path_all_steps_have_ts": True,
        "path_candidate_ids": ["cand_0001"],
    }
    candidate = {"candidate_id": "cand_0002", "product_delta_e": 3.0, "ts_energy": 25.0}
    research_runner._annotate_candidate_path(candidate, parent, "kinetic")
    # max(10, 25) = 25, not the sum (35).
    assert candidate["path_rate_limiting_barrier_e"] == 25.0
    assert candidate["path_kinetic_barrier_sum"] == 35.0
    assert candidate["ranking_score_delta_e"] == 25.0
    assert candidate["ranking_score_source"] == "cumulative_rate_limiting_barrier"


def test_kinetic_requires_ts_at_every_step():
    # A step without a TS breaks the kinetic chain.
    parent = {
        "path_product_delta_e": 0.0,
        "path_rate_limiting_barrier_e": 20.0,
        "path_all_steps_have_ts": True,
        "path_candidate_ids": ["cand_0001"],
    }
    candidate = {
        "candidate_id": "cand_0002",
        "product_delta_e": 3.0,
        "ts_energy": None,  # no TS on this step
        "status": "converged_no_ts",
        "has_ts": False,
        "exit_code": 0,
        "runtime_error": None,
        "product_xyz": "/tmp/p.xyz",
        "product_bond_added": 1,
        "product_bond_removed": 0,
    }
    research_runner._annotate_candidate_path(candidate, parent, "kinetic")
    assert candidate["path_all_steps_have_ts"] is False
    reason = research_runner._ranking_exclusion_reason(
        candidate, score_mode="kinetic", min_quality="finite"
    )
    assert reason == "kinetic ranking requires a unique TS"


def test_absolute_referenced_thermodynamic_score():
    parent = {
        "path_product_delta_e": 999.0,  # stepwise reference is deliberately wrong
        "path_all_steps_have_ts": True,
        "path_candidate_ids": [],
    }
    candidate = {
        "candidate_id": "cand_0001",
        "product_delta_e": 7.0,
        "ts_energy": None,
        "product_abs_energy_ev": -100.0,
    }
    research_runner._annotate_candidate_path(
        candidate, parent, "thermodynamic", root_abs_energy_ev=-99.0
    )
    expected = (-100.0 - -99.0) * research_runner._EV_TO_KCAL_MOL
    assert abs(candidate["path_product_delta_e_abs"] - expected) < 1e-9
    assert abs(candidate["ranking_score_delta_e"] - expected) < 1e-9
    assert candidate["ranking_score_source"] == "absolute_product_delta_e_vs_root"


def test_sample_all_runs_the_full_enumerated_pool(monkeypatch, tmp_path: Path):
    from reactip.sampling import generate_driving_coordinate_pool

    pool = generate_driving_coordinate_pool(DIELS_ALDER_XYZ, modes="two_add")

    def fake_rwr(**kwargs):
        rd = Path(kwargs["run_dir"]); rd.mkdir(parents=True, exist_ok=True)
        summ = {
            "status": "converged_no_ts", "has_ts": False, "ts_node": None,
            "ts_energy": None, "delta_e": None, "product_node": 0,
            "product_energy": 1.0, "product_delta_e": 1.0, "score_delta_e": 1.0,
            "score_delta_e_source": "endpoint",
            "trajectory_source": str(kwargs["xyz_file"]), "warnings": [], "runtime_error": None,
        }
        (rd / "summary.json").write_text("{}\n")
        return summ, rd / "summary.json", 0

    def fake_wp(summary, output_path, *, comment):
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(summary["trajectory_source"], output_path)
        return str(output_path), None

    monkeypatch.setattr(research_runner, "run_with_reporting", fake_rwr)
    monkeypatch.setattr(research_runner, "_write_product_xyz_from_summary", fake_wp)

    summary, _, _ = research_runner.run_sampled_product_search(
        model_path=REACTIP_ROOT / "models" / "model_e1f9_l2_f32.nequip.zip",
        xyz_file=DIELS_ALDER_XYZ, run_dir=tmp_path / "all",
        sample_all=True, sample_iterations=1, resample_top_k=1, print_top=3,
        sample_pool_strategy="exhaustive",
        sample_modes="two_add", sample_reuse_calculator=False,
        sample_require_bond_change=False,
    )
    assert summary["candidate_count"] == len(pool)
    assert summary["search_parameters"]["sample_all_driving_coords"] is True
    assert summary["search_parameters"]["sample_pool_strategy"] == "exhaustive"


def test_sample_all_first_iteration_and_resume(monkeypatch, tmp_path: Path):
    import json as _json

    from reactip.sampling import generate_driving_coordinate_pool

    pool = generate_driving_coordinate_pool(DIELS_ALDER_XYZ, modes="two_add")
    calls = {"n": 0}

    def fake_rwr(**kwargs):
        calls["n"] += 1
        rd = Path(kwargs["run_dir"]); rd.mkdir(parents=True, exist_ok=True)
        summ = {
            "status": "converged_no_ts", "has_ts": False, "ts_node": None,
            "ts_energy": None, "delta_e": None, "product_node": 0,
            "product_energy": 1.0, "product_delta_e": 1.0, "score_delta_e": 1.0,
            "score_delta_e_source": "endpoint",
            "trajectory_source": str(kwargs["xyz_file"]), "warnings": [], "runtime_error": None,
        }
        (rd / "summary.json").write_text(_json.dumps(summ))
        return summ, rd / "summary.json", 0

    def fake_wp(summary, output_path, *, comment):
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(DIELS_ALDER_XYZ, output_path)
        return str(output_path), None

    monkeypatch.setattr(research_runner, "run_with_reporting", fake_rwr)
    monkeypatch.setattr(research_runner, "_write_product_xyz_from_summary", fake_wp)

    kwargs = dict(
        model_path=REACTIP_ROOT / "models" / "model_e1f9_l2_f32.nequip.zip",
        xyz_file=DIELS_ALDER_XYZ, run_dir=tmp_path / "allfirst",
        sample_all_first_iteration=True, sample_count=2, sample_iterations=2,
        resample_top_k=1, print_top=3,
        sample_pool_strategy="exhaustive", sample_modes="two_add",
        sample_reuse_calculator=False, sample_seed=0,
        sample_require_bond_change=False, sample_dedupe_products=False,
    )
    summary, _, _ = research_runner.run_sampled_product_search(**kwargs)
    # Iteration 1 exhaustive (full pool), iteration 2 sampled subset of 2.
    assert summary["iterations"][0]["candidate_count"] == len(pool)
    assert summary["iterations"][1]["candidate_count"] == 2
    assert summary["search_in_progress"] is False
    first_pass_calls = calls["n"]
    assert first_pass_calls == len(pool) + 2

    # Rerun into the same directory: resume loads every candidate from disk.
    calls["n"] = 0
    summary2, _, _ = research_runner.run_sampled_product_search(**kwargs)
    assert calls["n"] == 0
    assert summary2["candidate_count"] == summary["candidate_count"]


def test_partial_summary_written_during_search(monkeypatch, tmp_path: Path):
    import json as _json

    run_dir = tmp_path / "partial"
    seen_in_progress = {}

    def fake_rwr(**kwargs):
        rd = Path(kwargs["run_dir"]); rd.mkdir(parents=True, exist_ok=True)
        # After the first candidate completes, a partial summary must exist.
        partial = run_dir / "candidate_search_summary.json"
        if partial.exists():
            data = _json.loads(partial.read_text())
            seen_in_progress.setdefault("flag", data.get("search_in_progress"))
            seen_in_progress.setdefault("count", data.get("candidate_count"))
        summ = {
            "status": "converged_no_ts", "has_ts": False, "ts_node": None,
            "ts_energy": None, "delta_e": None, "product_node": 0,
            "product_energy": 1.0, "product_delta_e": 1.0, "score_delta_e": 1.0,
            "score_delta_e_source": "endpoint",
            "trajectory_source": str(kwargs["xyz_file"]), "warnings": [], "runtime_error": None,
        }
        (rd / "summary.json").write_text(_json.dumps(summ))
        return summ, rd / "summary.json", 0

    def fake_wp(summary, output_path, *, comment):
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(DIELS_ALDER_XYZ, output_path)
        return str(output_path), None

    monkeypatch.setattr(research_runner, "run_with_reporting", fake_rwr)
    monkeypatch.setattr(research_runner, "_write_product_xyz_from_summary", fake_wp)

    research_runner.run_sampled_product_search(
        model_path=REACTIP_ROOT / "models" / "model_e1f9_l2_f32.nequip.zip",
        xyz_file=DIELS_ALDER_XYZ, run_dir=run_dir,
        sample_count=3, sample_iterations=1, resample_top_k=1, print_top=3,
        sample_modes="two_add", sample_reuse_calculator=False, sample_seed=0,
        sample_require_bond_change=False, sample_dedupe_products=False,
        sample_resume=False,
    )
    assert seen_in_progress.get("flag") is True
    assert seen_in_progress.get("count", 0) >= 1


def test_run_with_reporting_records_system_exit(monkeypatch, tmp_path: Path):
    def fake_run_se_gsm_core(**kwargs):
        raise SystemExit(127)

    isomers_file = tmp_path / "isomers.txt"
    isomers_file.write_text("ADD 1 5\n")
    monkeypatch.setattr(research_runner, "run_se_gsm_core", fake_run_se_gsm_core)

    summary, summary_path, exit_code = research_runner.run_with_reporting(
        model_path=REACTIP_ROOT / "models" / "model_e1f9_l2_f32.nequip.zip",
        xyz_file=DIELS_ALDER_XYZ,
        isomers_file=isomers_file,
        run_dir=tmp_path / "system_exit_candidate",
        label="system_exit_candidate",
        export_artifacts=False,
    )

    assert exit_code == 1
    assert summary_path.exists()
    assert summary["status"] == "runtime_error_after_partial_output"
    assert summary["runtime_error"] == "SystemExit: 127"
    assert "SystemExit: 127" in summary["runtime_error_traceback"]


def test_sampled_search_uses_cumulative_path_product_scores(
    monkeypatch,
    tmp_path: Path,
):
    old_run_with_reporting = research_runner.run_with_reporting
    old_write_product = research_runner._write_product_xyz_from_summary
    scores = iter([5.0, 1.0, 10.0, 0.0])

    def fake_run_with_reporting(**kwargs):
        local_score = next(scores)
        run_dir = Path(kwargs["run_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "status": "converged_no_ts",
            "has_ts": False,
            "ts_node": None,
            "ts_energy": None,
            "delta_e": None,
            "product_node": 0,
            "product_energy": local_score,
            "product_delta_e": local_score,
            "score_delta_e": local_score,
            "score_delta_e_source": "endpoint",
            "trajectory_source": str(kwargs["xyz_file"]),
            "warnings": [],
            "runtime_error": None,
        }
        summary_path = run_dir / "summary.json"
        summary_path.write_text("{}\n")
        return summary, summary_path, 0

    def fake_write_product(summary, output_path, *, comment):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(summary["trajectory_source"], output_path)
        return str(output_path), None

    monkeypatch.setattr(research_runner, "run_with_reporting", fake_run_with_reporting)
    monkeypatch.setattr(research_runner, "_write_product_xyz_from_summary", fake_write_product)

    summary, _, exit_code = research_runner.run_sampled_product_search(
        model_path=REACTIP_ROOT / "models" / "model_e1f9_l2_f32.nequip.zip",
        xyz_file=DIELS_ALDER_XYZ,
        run_dir=tmp_path / "sampled",
        sample_count=2,
        sample_iterations=2,
        resample_top_k=1,
        print_top=2,
        sample_modes="two_add",
        sample_score_mode="thermodynamic",
        sample_min_quality="converged",
        sample_reuse_calculator=False,
        sample_seed=0,
        # The fake product is a verbatim copy of the reactant, so disable both
        # the null-reaction filter and product de-duplication (every fake shares
        # the reactant's bond signature) to isolate cumulative-score behavior.
        sample_require_bond_change=False,
        sample_dedupe_products=False,
    )

    assert exit_code == 0
    assert summary["candidate_count"] == 4
    assert [(it["parent_count"], it["candidate_count"]) for it in summary["iterations"]] == [
        (1, 2),
        (1, 2),
    ]
    assert summary["iterations"][0]["top_candidates"][0]["candidate_id"] == "cand_0002"
    assert summary["iterations"][1]["top_candidates"][0]["candidate_id"] == "cand_0004"
    assert summary["iterations"][1]["top_candidates"][0]["path_product_delta_e"] == 1.0
    assert summary["iterations"][1]["top_candidates"][0]["ranking_score_delta_e"] == 1.0
    # Both requested iterations ran (each produced a converged carried product).
    assert summary["iterations_requested"] == 2
    assert summary["iterations_completed"] == 2
    assert summary["stopped_early"] is False
    assert summary["max_path_depth"] == 2

    monkeypatch.setattr(research_runner, "run_with_reporting", old_run_with_reporting)
    monkeypatch.setattr(research_runner, "_write_product_xyz_from_summary", old_write_product)


def test_ran_out_statuses_count_as_completed():
    # A string that used up max_gsm_iters still has a product to rank.
    for status in ("ran_out_with_ts_candidate", "ran_out_no_ts"):
        candidate = _make_candidate(status=status)
        assert research_runner._ranking_exclusion_reason(
            candidate, score_mode="thermodynamic", min_quality="completed"
        ) is None


def test_round_trip_to_root_reactant_is_excluded():
    # A step-2 product that is the starting material again: its bonds differ
    # from its parent's, so the per-step null-reaction check lets it through.
    candidate = _make_candidate(product_is_root_reactant=True)
    assert research_runner._ranking_exclusion_reason(
        candidate, score_mode="thermodynamic", min_quality="finite"
    ) == "round trip: product bond graph identical to the original reactant"
    candidate = _make_candidate(product_is_root_reactant=False)
    assert research_runner._ranking_exclusion_reason(
        candidate, score_mode="thermodynamic", min_quality="finite"
    ) is None


def test_run_predict_matches_gui_contract(tmp_path, monkeypatch):
    seen = {}

    def fake_main(argv):
        seen["argv"] = list(argv)
        out = Path(argv[argv.index("--output-dir") + 1])
        out.mkdir(parents=True)
        (out / "candidate_search_summary.json").write_text('{"candidate_count": 0}')
        raise SystemExit(1)  # nothing ranked: the summary is still returned

    monkeypatch.setattr(research_runner, "main", fake_main)
    summary, run_dir = research_runner.run_predict(
        smiles="CC(=O)Cl.O",
        sample_count=5,
        sample_iterations=2,
        temperature=298.15,
        project_dir=str(tmp_path),
    )
    assert summary == {"candidate_count": 0}
    assert Path(run_dir).parent == tmp_path / "runs"
    assert run_dir.endswith("_sample_search")

    argv = seen["argv"]
    args = research_runner.build_parser().parse_args(argv)
    assert args.smiles == "CC(=O)Cl.O" and args.sample_products
    assert (args.sample_count, args.sample_iterations, args.temperature) == (5, 2, 298.15)
    assert args.sample_include_hydrogen and args.sample_verify_ts
    assert args.smiles_pose == "contact"
    assert args.relax_root_reference
    assert (args.sample_maxform, args.max_iters, args.resample_top_k) == (2, 140, 2)
    assert args.model.endswith("model_e1f9_l2_f32.nequip.zip")


def test_run_predict_raises_when_no_summary(tmp_path, monkeypatch):
    import pytest

    def fake_main(argv):
        raise SystemExit(2)  # e.g. the parser rejected the input

    monkeypatch.setattr(research_runner, "main", fake_main)
    with pytest.raises(RuntimeError, match="wrote no summary"):
        research_runner.run_predict(
            smiles="[Na+].[Cl-]",
            sample_count=1,
            sample_iterations=1,
            temperature=298.15,
            project_dir=str(tmp_path),
        )


def _spring_calculator(target):
    """ASE calculator with its minimum at ``target`` (a toy stand-in for the MLIP)."""
    import numpy as np
    from ase.calculators.calculator import Calculator, all_changes

    class Spring(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            d = atoms.get_positions() - np.asarray(target)
            self.results = {"energy": 0.5 * float((d ** 2).sum()), "forces": -d}

    return Spring()


def _write_xyz(path, symbols, coords):
    lines = [str(len(symbols)), "test"]
    lines += [f"{s} {x:.6f} {y:.6f} {z:.6f}" for s, (x, y, z) in zip(symbols, coords)]
    path.write_text("\n".join(lines) + "\n")


_WATER_DIMER = (
    ["O", "H", "H", "O", "H", "H"],
    [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0],
     [2.9, 0.0, 0.0], [3.3, 0.8, 0.3], [3.3, -0.8, 0.3]],
)


def test_relaxed_root_reference_lowers_the_reference(tmp_path):
    import numpy as np

    symbols, coords = _WATER_DIMER
    start = tmp_path / "start.xyz"
    _write_xyz(start, symbols, coords)
    offset = np.array([[0.0, 0.0, 0.0]] * 3 + [[0.25, 0.1, 0.0]] * 3)   # move the second water
    target = np.array(coords) + offset
    energy, info = research_runner._relaxed_root_reference(
        _spring_calculator(target), start, tmp_path / "relaxed.xyz", bond_scale=1.2
    )
    assert energy is not None and energy < 1e-3   # reached the minimum
    assert info["converged"] and (tmp_path / "relaxed.xyz").exists()
    assert "not_used" not in info


def test_relaxed_root_reference_refuses_a_changed_bond_graph(tmp_path):
    import numpy as np

    symbols, coords = _WATER_DIMER
    start = tmp_path / "start.xyz"
    _write_xyz(start, symbols, coords)
    target = np.array(coords, dtype=float)
    target[1] = [1.95, 0.0, 0.0]   # the H hops to the other water: a reaction
    energy, info = research_runner._relaxed_root_reference(
        _spring_calculator(target), start, tmp_path / "relaxed.xyz", bond_scale=1.2
    )
    assert energy is None
    assert info["not_used"] == "relaxation changed the bond graph"
