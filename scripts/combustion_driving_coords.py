#!/usr/bin/env python3
"""Generate chemically-motivated *combustion* driving-coordinate sets.

Instead of enumerating the full graph pool (thousands of sets for large
molecules), this targets the well-defined initiation channels of gas-phase /
condensed-phase combustion and autoxidation, centred on molecular O2 and the
weakest C-H bonds:

  1. H-abstraction by O2     RH + O2 -> R. + HO2.     (BREAK C-H, ADD O-H)
       at benzylic / allylic C-H (lowest BDE -> dominant low-T initiation)
  2. O2 addition (peroxyl)   R  + O2 -> ROO.          (ADD C-O)
       at benzylic / allylic / vinylic carbons; di-addition across C=C
  3. Pyrolytic beta-scission (no O2 present)          (BREAK C-C, BREAK C-H)
       backbone C-C homolysis + benzylic C-H homolysis

Site perception is distance/graph based (robust for the O2 + radical systems
where RDKit valence perception fails): 6-membered all-carbon rings -> aromatic;
short non-aromatic C-C (<1.40 A) -> alkene C=C; benzylic = sp3 C-H carbon bonded
to a ring carbon; allylic = sp3 C-H carbon bonded to an alkene carbon.

Atom indices in the output are 1-based (pyGSM / isomers convention).
Writes <out>.json ({"reactant","sets","annotations"}) consumed by
run_se_gsm.py --sample-pool-file, plus prints a human-readable summary.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import networkx as nx

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import reactip.sampling as s

ALKENE_MAX = 1.40  # A; C-C shorter than this (and not aromatic) is treated as C=C


def perceive(path):
    syms, xyz = s.read_xyz_frame(path)
    n = len(syms)
    bonds0 = s.infer_bond_pairs(syms, xyz)  # 0-based (i<j) pairs
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(bonds0)

    def dist(i, j):
        return float(np.linalg.norm(xyz[i] - xyz[j]))

    ring_c = set()
    for cyc in nx.minimum_cycle_basis(G):
        if len(cyc) == 6 and all(syms[a] == "C" for a in cyc):
            ring_c.update(cyc)

    alkene = set()
    for (i, j) in bonds0:
        if (
            syms[i] == "C"
            and syms[j] == "C"
            and i not in ring_c
            and j not in ring_c
            and dist(i, j) < ALKENE_MAX
        ):
            alkene.add(i)
            alkene.add(j)

    o2 = [i for i in range(n) if syms[i] == "O" and any(syms[j] == "O" for j in G[i])]

    benzylic, allylic = [], []
    for c in range(n):
        if syms[c] != "C" or c in ring_c or c in alkene:
            continue
        if not any(syms[h] == "H" for h in G[c]):
            continue
        nbrs = set(G[c])
        if nbrs & ring_c:
            benzylic.append(c)
        elif nbrs & alkene:
            allylic.append(c)

    return dict(
        syms=syms, xyz=xyz, n=n, G=G, dist=dist,
        ring_c=ring_c, alkene=alkene, o2=o2,
        benzylic=benzylic, allylic=allylic,
    )


def _nearest_o(r, atom_idx):
    """O2 oxygen nearest to a given atom (0-based)."""
    return min(r["o2"], key=lambda o: r["dist"](o, atom_idx))


def build_sets(path):
    r = perceive(path)
    syms = r["syms"]
    G = r["G"]
    o1b = lambda i: i + 1  # 0-based -> 1-based
    sets, ann = [], []

    def add(coords, label):
        sets.append([[op, o1b(a), o1b(b)] for (op, a, b) in coords])
        ann.append(label)

    radical_reactive = [(c, "benzylic") for c in r["benzylic"]] + [
        (c, "allylic") for c in r["allylic"]
    ]

    # Fallback for substrates with no benzylic/allylic C-H (simple alkanes,
    # alcohols, ethers): H-abstraction by O2 still initiates combustion, at the
    # weakest available C-H. Heuristic ordering of decreasing C-H activation:
    #   alpha-to-heteroatom (sp3 C bonded to O/N/S, e.g. the alpha-C-H of ethanol,
    #   BDE ~96 kcal/mol) > any remaining sp3 C-H (e.g. methane, BDE ~105).
    # O2 *addition* is not added here: it needs a radical-stabilised (benzylic/
    # allylic/vinylic) carbon, so closed-shell alkanes only get H-abstraction.
    abstraction_reactive = radical_reactive
    if not abstraction_reactive:
        hetero, plain = [], []
        for c in range(r["n"]):
            if syms[c] != "C" or c in r["ring_c"] or c in r["alkene"]:
                continue
            if not any(syms[h] == "H" for h in G[c]):
                continue
            if any(syms[x] in ("O", "N", "S") for x in G[c]):
                hetero.append(c)
            else:
                plain.append(c)
        if hetero:
            abstraction_reactive = [(c, "alpha-to-heteroatom") for c in hetero]
        elif plain:
            abstraction_reactive = [(c, "aliphatic") for c in plain]

    if r["o2"]:
        # --- 1. H-abstraction by O2 (both O2 oxygens) ---
        for c, kind in abstraction_reactive:
            hs = [h for h in G[c] if syms[h] == "H"]
            if not hs:
                continue
            # representative H = nearest to either O2 oxygen
            h = min(hs, key=lambda h: min(r["dist"](h, o) for o in r["o2"]))
            for o in r["o2"]:
                add(
                    [("BREAK", c, h), ("ADD", o, h)],
                    f"H-abstraction by O2: break C{o1b(c)}-H{o1b(h)} ({kind}), form O{o1b(o)}-H{o1b(h)}",
                )
        # --- 2. O2 addition at activated carbons (nearer O) ---
        for c, kind in radical_reactive:
            o = _nearest_o(r, c)
            add([("ADD", c, o)], f"O2 addition: form C{o1b(c)}-O{o1b(o)} ({kind} peroxyl)")
        # --- 2b. O2 addition across C=C (single + concerted di-addition) ---
        alk = sorted(r["alkene"])
        for c in alk:
            o = _nearest_o(r, c)
            add([("ADD", c, o)], f"O2 addition to alkene: form C{o1b(c)}-O{o1b(o)}")
        if len(alk) >= 2 and len(r["o2"]) == 2:
            ca, cb = alk[0], alk[1]
            oa, ob = r["o2"]
            # orient O2 so oa->ca, ob->cb is the shorter pairing
            if r["dist"](oa, ca) + r["dist"](ob, cb) > r["dist"](ob, ca) + r["dist"](oa, cb):
                oa, ob = ob, oa
            add(
                [("ADD", ca, oa), ("ADD", cb, ob)],
                f"O2 cycloaddition across C{o1b(ca)}=C{o1b(cb)} (dioxetane/peroxide bridge)",
            )
    else:
        # --- 3. Pyrolytic initiation (no O2): beta-scission + benzylic C-H ---
        # backbone (non-aromatic) C-C homolysis
        for (i, j) in sorted(r["G"].edges()):
            if syms[i] == "C" and syms[j] == "C" and not ({i, j} <= r["ring_c"]):
                # skip bonds inside an aromatic ring; allow C(aromatic)-C(benzylic)
                if i in r["ring_c"] and j in r["ring_c"]:
                    continue
                tag = "C(aryl)-C" if (i in r["ring_c"] or j in r["ring_c"]) else "backbone C-C"
                add([("BREAK", i, j)], f"beta-scission: break C{o1b(i)}-C{o1b(j)} ({tag})")
        # benzylic C-H homolysis
        for c in r["benzylic"]:
            for h in [h for h in G[c] if syms[h] == "H"]:
                add([("BREAK", c, h)], f"benzylic C-H homolysis: break C{o1b(c)}-H{o1b(h)}")

    return r, sets, ann


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xyz")
    ap.add_argument("--out", required=True, help="output JSON pool path")
    args = ap.parse_args()

    r, sets, ann = build_sets(args.xyz)
    o1b = lambda i: i + 1
    payload = {
        "reactant": str(Path(args.xyz).resolve()),
        "channel": "combustion (H-abstraction by O2 / O2 addition / beta-scission)",
        "sets": sets,
        "annotations": ann,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")

    print(f"# {args.xyz}")
    print(f"#   atoms={r['n']}  O2={'yes ' + str([o1b(o) for o in r['o2']]) if r['o2'] else 'no'}")
    print(f"#   benzylic C={[o1b(c) for c in r['benzylic']]}  allylic C={[o1b(c) for c in r['allylic']]}  alkene C={[o1b(c) for c in sorted(r['alkene'])]}")
    print(f"#   {len(sets)} curated driving-coordinate sets -> {out}")
    for i, (st, lab) in enumerate(zip(sets, ann), 1):
        coords = "; ".join(f"{op} {a} {b}" for (op, a, b) in st)
        print(f"   [{i:2d}] {lab:60s} | {coords}")


if __name__ == "__main__":
    main()
