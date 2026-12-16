"""The atoms of a simulation box, and a recorder for its frames."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .potentials import engine
from .units import ACC, data_root


class Scene:
    """Atoms in a periodic box, with the engine that moves them.

    box: name of a file in boxes/, a path, or a dict with pos, Z, box and, if known, vel, n_protein (the
    protein comes first) and per protein atom res, res_id, name and chain."""

    def __init__(self, box, potential="so3lr-tauri-m", T=90.0, seed=0, gamma=0.02):
        if not isinstance(box, dict):
            p = Path(box)
            box = dict(np.load(p if p.suffix == ".npz" else data_root() / "boxes" / f"{box}.npz"))
        self.Z, self.box = box["Z"].astype(int), np.asarray(box["box"], float)
        self.n_protein = int(box.get("n_protein", 0))
        self.pos0 = np.asarray(box["pos"], float)
        self.meta = {k: box[k] for k in ("res", "res_id", "name", "chain") if k in box}
        self.md = engine(potential, self.Z, self.pos0, box.get("vel", np.zeros_like(self.pos0)), self.box, T=T, gamma=gamma, seed=seed)
        self.mass, self.potential = np.asarray(self.md.mass, float), potential

    def pos(self):
        return np.array(self.md.pos, float)

    def vel(self):
        return np.array(self.md.vel, float)

    def mic(self, d):
        """Shortest periodic image of difference vectors."""
        return d - self.box * np.round(d / self.box)

    def dist(self, p, sites):
        """Distance of every position from the nearest of the sites."""
        t = cKDTree(self.wrap(np.atleast_2d(sites)), boxsize=self.box)
        return t.query(self.wrap(p))[0]

    def wrap(self, p):
        q = np.mod(p, self.box)
        return np.where(q >= self.box, 0.0, q)

    def kick(self, v, atoms, E, rng):
        """Give atoms the kinetic energy E (eV) in random directions, with no net momentum."""
        m = self.mass[atoms]
        u = rng.normal(size=(len(atoms), 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        dv = u / np.sqrt(m)
        dv -= (m * dv).sum(0) / m.sum()
        v[atoms] += dv * np.sqrt(E / (0.5 * (m * dv ** 2).sum() / ACC))


class Recorder:
    """Frames in memory, saved to one file now and then. Facts about each frame go into `rows` as JSON.
    `cold` holds relaxed positions at the end of a round, without thermal motion, and `cold_row` their rows."""

    def __init__(self, path, **fixed):
        self.path, self.fixed, self.frames, self.rows, self.cold, self.cold_row = Path(path), fixed, [], [], [], []

    def add(self, pos, cold=None, **row):
        if cold is not None:
            self.cold.append(np.asarray(cold, np.float32))
            self.cold_row.append(len(self.rows))
        self.frames.append(np.asarray(pos, np.float32))
        self.rows.append(row)

    def save(self, **more):
        tmp = self.path.with_suffix(".tmp.npz")
        np.savez(tmp, frames=np.array(self.frames), rows=json.dumps(self.rows), cold=np.array(self.cold), cold_row=self.cold_row,
                 **self.fixed, **more)
        tmp.replace(self.path)
