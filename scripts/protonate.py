"""Add hydrogen atoms to a protein structure from the RCSB Protein Data Bank.

Usage: protonate.py in.cif.gz out.npz [--assembly]

With --assembly we apply the symmetry operations of the first biological assembly in the file, which
gives for example all 24 chains of apoferritin. Some side chains have two conformations in the file.
All chains start with the first one, and a chain that overlaps with another chain takes the second.

This needs the packages biotite and hydride, which the optional dependency "protein" installs. We
protonate the residues for pH 7.
"""

import argparse
import gzip

import biotite.structure as bs
import biotite.structure.io.pdbx as pdbx
import hydride
import numpy as np
from scipy.spatial import cKDTree

ELEMENTS = {"H": 1, "C": 6, "N": 7, "O": 8, "S": 16}


def chain(f, conformation):
    """Atoms of the deposited chains with hydrogen atoms, for one of the conformations."""
    site = f.block["atom_site"]
    alt = site["label_alt_id"].as_array(str)
    keep = np.isin(alt, [".", "?", "", conformation])
    part = pdbx.CIFCategory({k: site[k].as_array(str)[keep] for k in site})
    g = pdbx.CIFFile({"part": pdbx.CIFBlock({**f.block, "atom_site": part})})
    a = pdbx.get_structure(g, model=1, altloc="first", extra_fields=["charge"], include_bonds=True)
    a = a[bs.filter_amino_acids(a)]
    a = a[a.element != "H"]
    a.charge = hydride.estimate_amino_acid_charges(a, 7.0)
    return hydride.add_hydrogen(a)[0]  # the MD potential relaxes the hydrogen atoms later


def operations(f):
    """Rotations (n, 3, 3) and shifts (n, 3) of the first biological assembly."""
    ops = f.block["pdbx_struct_oper_list"]
    R = np.array(
        [[ops[f"matrix[{i}][{j}]"].as_array(float) for j in (1, 2, 3)] for i in (1, 2, 3)]
    )
    t = np.array([ops[f"vector[{i}]"].as_array(float) for i in (1, 2, 3)])
    use = f.block["pdbx_struct_assembly_gen"]["oper_expression"].as_array(str)[0].split(",")
    k = [ops["id"].as_array(str).tolist().index(x) for x in use]
    return R.transpose(2, 0, 1)[k], t.T[k]


def overlaps(x, y, r=1.6):
    """Number of pairs of atoms of two chains that are closer than `r`, A."""
    return int(cKDTree(x).count_neighbors(cKDTree(y), r))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cif")
    ap.add_argument("out")
    ap.add_argument("--assembly", action="store_true", help="build all chains of the assembly")
    args = ap.parse_args()
    with gzip.open(args.cif, "rt") as fh:
        f = pdbx.CIFFile.read(fh)
    forms = [chain(f, "A"), chain(f, "B")]
    R, t = operations(f) if args.assembly else (np.eye(3)[None], np.zeros((1, 3)))
    x = [[a.coord @ r.T + s for r, s in zip(R, t)] for a in forms]
    n, which = len(R), [0] * len(R)
    for i in range(n):
        near = [j for j in range(i) if overlaps(x[which[i]][i], x[which[j]][j])]
        if near:
            which[i] = 1
    left = sum(overlaps(x[which[i]][i], x[which[j]][j]) for i in range(n) for j in range(i))
    print(f"{n} copies, {which.count(1)} with the second conformation, {left} overlaps left")
    parts = [forms[w] for w in which]
    pos = np.concatenate([x[w][i] for i, w in enumerate(which)])
    start = np.cumsum([0] + [len(a) for a in parts])
    bonds = np.concatenate([a.bonds.as_array()[:, :2] + s for a, s in zip(parts, start)])
    element = np.concatenate([a.element for a in parts])
    print(len(pos), "atoms", {k: int((element == k).sum()) for k in ELEMENTS})
    print("charge", sum(int(a.charge.sum()) for a in parts), "extent", np.ptp(pos, axis=0))
    d = np.linalg.norm(pos[bonds[:, 0]] - pos[bonds[:, 1]], axis=1)
    print("bond lengths", d.min(), d.max())
    np.savez(
        args.out,
        pos=pos,
        Z=np.array([ELEMENTS[e] for e in element]),
        name=np.concatenate([a.atom_name.astype("U4") for a in parts]),
        res=np.concatenate([a.res_name.astype("U3") for a in parts]),
        res_id=np.concatenate([a.res_id for a in parts]),
        chain=np.repeat(np.arange(n), np.diff(start)),
        charge=np.concatenate([a.charge for a in parts]),
        bonds=bonds,
    )


if __name__ == "__main__":
    main()
