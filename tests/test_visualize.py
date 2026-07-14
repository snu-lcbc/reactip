from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REACTIP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REACTIP_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from reactip import visualize as viz  # noqa: E402


def _write_xyz(path: Path, symbols, coords) -> None:
    lines = [str(len(symbols)), "test"]
    for s, (x, y, z) in zip(symbols, coords):
        lines.append(f"{s} {x:.6f} {y:.6f} {z:.6f}")
    path.write_text("\n".join(lines) + "\n")


def test_read_xyz_frames_multi_frame(tmp_path: Path):
    path = tmp_path / "traj.xyz"
    block = "2\nframe\nH 0 0 0\nH 0 0 0.74\n"
    path.write_text(block * 3)
    frames = viz.read_xyz_frames(path)
    assert len(frames) == 3
    assert frames[0].symbols == ("H", "H")
    assert frames[0].coords.shape == (2, 3)


def test_infer_bonds_detects_bonded_pair():
    s = viz.Structure(("C", "O"), np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.2]]))
    assert (0, 1) in viz.infer_bonds(s)
    far = viz.Structure(("C", "O"), np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 5.0]]))
    assert (0, 1) not in viz.infer_bonds(far)


def test_world_extent_covers_all_structures():
    a = viz.Structure(("H",), np.array([[0.0, 0.0, 0.0]]))
    b = viz.Structure(("H",), np.array([[3.0, 0.0, 0.0]]))
    center, radius = viz.world_extent([a, b])
    assert np.allclose(center, [1.5, 0.0, 0.0])
    assert radius >= 1.5


def test_render_structure_runs(tmp_path: Path):
    s = viz.Structure(("C", "O", "H"), np.array([[0, 0, 0], [1.2, 0, 0], [-1.0, 0, 0]], dtype=float))
    fig, ax = plt.subplots()
    viz.render_structure(ax, s)
    out = tmp_path / "s.png"
    fig.savefig(out)
    plt.close(fig)
    assert out.exists() and out.stat().st_size > 0


def test_plot_energy_profile_writes_files(tmp_path: Path):
    written = viz.plot_energy_profile(
        [0.0, 1.0, 2.5, 1.0, -0.5], tmp_path / "energy",
        ts_node=2, reactant_node=0, product_node=4, formats=("png",),
    )
    assert written and written[0].exists()


def test_plot_population_distribution_writes_files(tmp_path: Path):
    rows = [
        {"candidate_id": "cand_0001", "driving_coords": ["ADD 1 5"],
         "relative_population": 0.7, "ranking_score_delta_e": -2.0},
        {"candidate_id": "cand_0002", "driving_coords": ["BREAK 1 2"],
         "relative_population": 0.3, "ranking_score_delta_e": 1.0},
    ]
    written = viz.plot_population_distribution(rows, tmp_path / "pop", formats=("png",))
    assert written and written[0].exists()


def test_render_success_pathway_removed():
    # The 3D ball-and-stick pathway figure was replaced by the 2D reaction
    # network (reactip.reaction_network) and the 2D pathway (reactip.pathway_2d);
    # guard against it being reintroduced.
    assert not hasattr(viz, "render_success_pathway")


def test_render_reaction_change_writes_file(tmp_path: Path):
    # Reactant with a C=C that becomes a C-C single bond in the product, plus a
    # new C-H — exercises both broken (red) and formed (green) highlighting and
    # the RDKit 2D / 3D-fallback path.
    reactant = viz.Structure(
        ("C", "C", "H", "H"),
        np.array([[0.0, 0, 0], [1.33, 0, 0], [-0.6, 0.9, 0], [1.93, 0.9, 0]], dtype=float),
    )
    product = viz.Structure(
        ("C", "C", "H", "H"),
        np.array([[0.0, 0, 0], [1.54, 0, 0], [-0.6, 0.9, 0], [1.93, 0.9, 0]], dtype=float),
    )
    written = viz.render_reaction_change(reactant, product, tmp_path / "reaction", formats=("png",))
    assert written and written[0].exists() and written[0].stat().st_size > 0
