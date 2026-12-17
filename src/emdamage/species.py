"""Find molecules from interatomic distances and name them."""

from __future__ import annotations

from collections import Counter

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

# bond cutoffs (A): H-H, X-H, heavy-heavy
CUT = {"HH": 1.0, "XH": 1.30, "SH": 1.65, "XX": 1.75, "SX": 2.2}
SYM = {1: "H", 6: "C", 7: "N", 8: "O", 16: "S"}


def bonds(pos: NDArray, Z: NDArray, box: NDArray) -> NDArray:
    """Bonded pairs of atoms in a periodic box.

    Each H atom keeps one heavy neighbor, the nearest one, and may also bond to one other H atom.
    An H atom that sits between two oxygens therefore belongs to the closer one.

    Parameters
    ----------
    pos : NDArray
        Positions, (N, 3), A.
    Z : NDArray
        Atomic numbers, (N,).
    box : NDArray
        Box lengths, (3,), A.

    Returns
    -------
    NDArray
        Indices of the bonded atoms, (M, 2).
    """
    p = np.mod(pos, box)
    p = np.where(p >= box, 0.0, p)
    pr = cKDTree(p, boxsize=box).query_pairs(2.3, output_type="ndarray")
    d = pos[pr[:, 1]] - pos[pr[:, 0]]
    d -= box * np.round(d / box)
    r = np.linalg.norm(d, axis=1)
    hi, hj = Z[pr[:, 0]] == 1, Z[pr[:, 1]] == 1
    heavy = ~hi & ~hj
    s = (Z[pr[:, 0]] == 16) | (Z[pr[:, 1]] == 16)
    keep = (heavy & (r < np.where(s, CUT["SX"], CUT["XX"]))) | (hi & hj & (r < CUT["HH"]))
    out = [pr[keep]]
    x = hi ^ hj
    q, rq = pr[x], r[x]
    h = np.where(Z[q[:, 0]] == 1, q[:, 0], q[:, 1])
    o = np.where(Z[q[:, 0]] == 1, q[:, 1], q[:, 0])
    k = rq < np.where(Z[o] == 16, CUT["SH"], CUT["XH"])
    h, o, rq = h[k], o[k], rq[k]
    order = np.lexsort((rq, h))
    h, o = h[order], o[order]
    first = np.unique(h, return_index=True)[1]
    out.append(np.stack([h[first], o[first]], 1))
    return np.concatenate(out)


def molecules(pos: NDArray, Z: NDArray, box: NDArray) -> tuple[NDArray, list[str]]:
    """Group atoms into molecules.

    Parameters
    ----------
    pos, Z, box : NDArray
        Positions, atomic numbers, and box lengths, as in `bonds`.

    Returns
    -------
    labels : NDArray
        Index of the molecule that each atom belongs to, (N,).
    names : list of str
        Formula of each molecule, heavy atoms first, for example "O1H2".
    """
    n = len(Z)
    b = bonds(pos, Z, box)
    k, lab = connected_components(
        coo_matrix((np.ones(len(b)), (b[:, 0], b[:, 1])), shape=(n, n)), directed=False
    )
    order = (6, 7, 16, 8, 1)
    cnt = np.stack([np.bincount(lab[Z == z], minlength=k) for z in order], 1)
    kinds, which = np.unique(cnt, axis=0, return_inverse=True)
    names = ["".join(f"{SYM[z]}{c}" for z, c in zip(order, row) if c) for row in kinds]
    return lab, [names[i] for i in which.ravel()]


NICE = {
    "O1H2": "H2O",
    "O1H1": "OH",
    "H1": "H",
    "O1H3": "H3O",
    "H2": "H2",
    "O2H2": "H2O2",
    "O2H1": "HO2",
    "O2": "O2",
    "O1": "O",
    "O2H3": "H3O2",
    "O2H5": "H5O2",
    "O2H4": "H4O2",
}


def census(pos: NDArray, Z: NDArray, box: NDArray) -> dict[str, int]:
    """Number of molecules of each kind, without intact water."""
    _, nm = molecules(pos, Z, box)
    c = Counter(NICE.get(x, x) for x in nm)
    c.pop("H2O", None)
    return dict(c)
