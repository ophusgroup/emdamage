"""Measure the first diffraction ring of ice boxes.

Low-density amorphous ice has this ring at 3.7 A. We also print the share of water molecules with
four neighbors, for molecules farther than --away from a protein.
"""

import argparse

import numpy as np
from scipy.spatial import cKDTree

from emdamage.analysis import ring
from emdamage.units import data_root

ap = argparse.ArgumentParser()
ap.add_argument("boxes", nargs="+")
ap.add_argument("--away", type=float, default=6.0)
a = ap.parse_args()
for b in a.boxes:
    d = np.load(data_root() / "boxes" / f"{b}.npz")
    Z, L, n = (
        d["Z"].astype(int),
        d["box"].astype(float),
        int(d["n_protein"]) if "n_protein" in d.files else 0,
    )
    p = d["pos"].astype(float)
    r, h, _, _ = ring(p[n:], Z[n:], L)
    x = np.mod(p[n:][Z[n:] == 8], L)
    t = cKDTree(x, boxsize=L)
    four = np.array([len(i) - 1 for i in t.query_ball_point(x, 3.4)]) == 4
    if n:
        four = four[cKDTree(np.mod(p[:n], L), boxsize=L).query(x)[0] > a.away]
    print(
        f"{b}: {len(x)} water molecules, ring at {r:.2f} A, height {h:.2f}, {100 * four.mean():.0f}% of molecules with four neighbors within 3.4 A"
    )
