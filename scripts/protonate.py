"""Add hydrogen atoms to a protein structure from the RCSB Protein Data Bank.

Usage: protonate.py in.cif.gz out.npz

This needs the packages biotite and hydride, which the optional dependency "protein" installs. We
protonate the residues for pH 7.
"""

import gzip
import sys

import biotite.structure as bs
import biotite.structure.io.pdbx as pdbx
import hydride
import numpy as np

with gzip.open(sys.argv[1], "rt") as fh:
    f = pdbx.CIFFile.read(fh)
a = pdbx.get_structure(f, model=1, extra_fields=["charge"], include_bonds=True)
a = a[bs.filter_amino_acids(a)]
a = a[a.element != "H"]
a.charge = hydride.estimate_amino_acid_charges(a, 7.0)
a, _ = hydride.add_hydrogen(a)
# hydride's own relaxation is skipped: the MD potential relaxes the hydrogens
z = {"H": 1, "C": 6, "N": 7, "O": 8, "S": 16}
Z = np.array([z[e] for e in a.element])
print(
    len(Z),
    "atoms",
    {k: int((a.element == k).sum()) for k in z},
    "charge",
    int(a.charge.sum()),
    "residues",
    len(np.unique(a.res_id)),
)
print("extent", np.ptp(a.coord, axis=0))
b = a.bonds.as_array()[:, :2]
d = np.linalg.norm(a.coord[b[:, 0]] - a.coord[b[:, 1]], axis=1)
print("bond lengths", d.min(), d.max())
np.savez(
    sys.argv[2],
    pos=a.coord,
    Z=Z,
    name=a.atom_name.astype("U4"),
    res=a.res_name.astype("U3"),
    res_id=a.res_id,
    charge=a.charge,
    bonds=b,
)
