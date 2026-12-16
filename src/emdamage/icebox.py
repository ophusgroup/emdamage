"""Starting structure for water: random oxygens pushed apart to a minimum distance, with H at random angles."""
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
