"""Starting structures for water.

We provide two starting points: molecules at random positions with a minimum distance, to be melted
and quenched, and a network of oxygen atoms that each bond to four others.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .units import ICE_DENSITY, water_per_A3

OH, HOH = 0.9572, np.deg2rad(104.52)


def water_block(
    box: NDArray,
    density: float = ICE_DENSITY,
    seed: int = 0,
    r_min: float = 2.55,
    iters: int = 40,
) -> NDArray:
    """Water molecules at random positions and orientations, pushed apart to a minimum distance.

    Parameters
    ----------
    box : array_like
        Box lengths, (3,), A.
    density : float, default 0.94
        Density, g/cm^3.
    seed : int, default 0
        Seed of the random numbers.
    r_min : float, default 2.55
        Smallest distance between oxygen atoms, A.
    iters : int, default 40
        Largest number of passes that push close pairs apart.

    Returns
    -------
    NDArray
        Positions, (3 N, 3), ordered O, H, H per molecule.
    """
    rng, box = np.random.default_rng(seed), np.asarray(box, float)
    n = int(round(water_per_A3(density) * box.prod()))
    o = rng.random((n, 3)) * box
    for _ in range(iters):
        pairs = cKDTree(o, boxsize=box).query_pairs(r_min, output_type="ndarray")
        if len(pairs) == 0:
            break
        d = o[pairs[:, 1]] - o[pairs[:, 0]]
        d -= box * np.round(d / box)
        r = np.linalg.norm(d, axis=1, keepdims=True)
        push, disp = 0.5 * (r_min - r + 0.02) * d / np.maximum(r, 1e-6), np.zeros_like(o)
        np.add.at(disp, pairs[:, 1], push)
        np.add.at(disp, pairs[:, 0], -push)
        o = np.mod(o + disp, box)
        o = np.where(o >= box, 0.0, o)
    R = Rotation.random(n, random_state=np.random.RandomState(seed)).as_matrix()
    h = np.array(
        [
            [OH * np.sin(HOH / 2), 0, OH * np.cos(HOH / 2)],
            [-OH * np.sin(HOH / 2), 0, OH * np.cos(HOH / 2)],
        ]
    )
    return np.stack([o, o + R @ h[0], o + R @ h[1]], 1).reshape(-1, 3)


def protons_on_network(o: NDArray, neighbors: NDArray, box: NDArray, seed: int = 0) -> NDArray:
    """Add hydrogen atoms to a four-fold network of oxygens by the ice rules.

    Every bond of the network receives one H atom and every O atom keeps two, with a random choice
    between all other properties of the arrangement. We walk along closed paths that use each bond
    once and give each H atom to the O atom that the path leaves, which satisfies both rules.

    Parameters
    ----------
    o : NDArray
        Positions of the oxygen atoms, (N, 3), A.
    neighbors : NDArray
        Indices of the four neighbors of each oxygen, (N, 4).
    box : array_like
        Box lengths, (3,), A.
    seed : int, default 0
        Seed of the random numbers.

    Returns
    -------
    NDArray
        Positions, (3 N, 3), ordered O, H, H per molecule.

    Raises
    ------
    ValueError
        If an oxygen atom does not have four bonds.
    """
    rng, box = np.random.default_rng(seed), np.asarray(box, float)
    n = len(o)
    left = [list(rng.permutation(x)) for x in np.asarray(neighbors)]
    gives = [[] for _ in range(n)]
    for a in rng.permutation(n):
        while left[a]:
            i = int(a)
            while True:  # every O has an even number of free bonds, so the path closes at a
                j = int(left[i].pop())
                left[j].remove(i)
                gives[i].append(j)
                i = j
                if i == a:
                    break
    if any(len(g) != 2 for g in gives):
        raise ValueError("the network is not four-fold")
    d = o[np.array(gives)] - o[:, None]
    d -= box * np.round(d / box)
    return np.concatenate(
        [o[:, None], o[:, None] + OH * d / np.linalg.norm(d, axis=2, keepdims=True)], 1
    ).reshape(-1, 3)
