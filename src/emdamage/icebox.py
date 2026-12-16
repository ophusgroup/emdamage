"""Starting structures for water: random molecules at a minimum distance, or a network of four-fold bonded oxygens."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .units import ICE_DENSITY, water_per_A3

OH, HOH = 0.9572, np.deg2rad(104.52)


def water_block(box, density=ICE_DENSITY, seed=0, r_min=2.55, iters=40):
    """Positions (3N, 3) ordered O, H, H per molecule."""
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
    h = np.array([[OH * np.sin(HOH / 2), 0, OH * np.cos(HOH / 2)], [-OH * np.sin(HOH / 2), 0, OH * np.cos(HOH / 2)]])
    return np.stack([o, o + R @ h[0], o + R @ h[1]], 1).reshape(-1, 3)


def protons_on_network(o, neighbors, box, seed=0):
    """Water from oxygens (N, 3) that each bond to four others (neighbors: (N, 4) indices). Every bond gets one H and every
    O keeps two, at random otherwise. Walking along closed paths that use each bond once, and giving each H to
    the O that the path leaves, does exactly that. Returns positions (3N, 3) ordered O, H, H per molecule."""
    rng, box = np.random.default_rng(seed), np.asarray(box, float)
    n = len(o)
    left = [list(rng.permutation(x)) for x in np.asarray(neighbors)]
    gives = [[] for _ in range(n)]
    for a in rng.permutation(n):
        while left[a]:
            i = int(a)
            while True:                              # every O has an even number of free bonds, so the path closes at a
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
    return np.concatenate([o[:, None], o[:, None] + OH * d / np.linalg.norm(d, axis=2, keepdims=True)], 1).reshape(-1, 3)
