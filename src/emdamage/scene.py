"""Atoms of a simulation box, and a recorder for the frames of a run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from .potentials import engine
from .units import ACC, data_root


class Scene:
    """Atoms in a periodic box, together with the engine that moves them.

    Parameters
    ----------
    box : str, Path, or dict
        Name of a file in the folder boxes, a path to an npz file, or a dictionary. It holds `pos`,
        `Z`, and `box`, and optionally `vel`, `n_protein` (the atoms of the protein come first),
        and the arrays `res`, `res_id`, `name`, and `chain` for each atom of the protein.
    potential : str, default "so3lr-tauri-m"
        Key of `potentials.ENGINES`.
    T : float, default 90.0
        Temperature of the bath, K.
    seed : int, default 0
        Seed for the thermal noise.
    gamma : float, default 0.02
        Friction of the bath, 1/fs.

    Attributes
    ----------
    md : Engine
        The molecular dynamics engine.
    Z, box, mass : NDArray
        Atomic numbers (N,), box lengths (3,), and masses (N, 1).
    pos0 : NDArray
        Starting positions, (N, 3), A.
    """

    def __init__(
        self,
        box: str | Path | dict,
        potential: str = "so3lr-tauri-m",
        T: float = 90.0,
        seed: int = 0,
        gamma: float = 0.02,
    ):
        if not isinstance(box, dict):
            p = Path(box)
            box = dict(np.load(p if p.suffix == ".npz" else data_root() / "boxes" / f"{box}.npz"))
        self.Z, self.box = box["Z"].astype(int), np.asarray(box["box"], float)
        self.n_protein = int(box.get("n_protein", 0))
        self.pos0 = np.asarray(box["pos"], float)
        self.meta = {k: box[k] for k in ("res", "res_id", "name", "chain") if k in box}
        self.md = engine(
            potential,
            self.Z,
            self.pos0,
            box.get("vel", np.zeros_like(self.pos0)),
            self.box,
            T=T,
            gamma=gamma,
            seed=seed,
        )
        self.mass, self.potential = np.asarray(self.md.mass, float), potential

    def pos(self) -> NDArray:
        """Current positions, (N, 3), A. They are never wrapped into the box."""
        return np.array(self.md.pos, float)

    def vel(self) -> NDArray:
        """Current velocities, (N, 3), A/fs."""
        return np.array(self.md.vel, float)

    def mic(self, d: NDArray) -> NDArray:
        """Shortest periodic image of difference vectors."""
        return d - self.box * np.round(d / self.box)

    def dist(self, p: NDArray, sites: NDArray) -> NDArray:
        """Distance from every position to the nearest of the sites, A."""
        t = cKDTree(self.wrap(np.atleast_2d(sites)), boxsize=self.box)
        return t.query(self.wrap(p))[0]

    def wrap(self, p: NDArray) -> NDArray:
        """Positions moved into the box."""
        q = np.mod(p, self.box)
        return np.where(q >= self.box, 0.0, q)

    def kick(self, v: NDArray, atoms: NDArray, E: float, rng: np.random.Generator) -> None:
        """Add kinetic energy to a group of atoms in random directions, without net momentum.

        Parameters
        ----------
        v : NDArray
            Velocities, (N, 3), changed in place.
        atoms : NDArray
            Indices of the atoms.
        E : float
            Energy of the added motion, eV.
        rng : np.random.Generator
            Source of the random directions.
        """
        m = self.mass[atoms]
        u = rng.normal(size=(len(atoms), 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        dv = u / np.sqrt(m)
        dv -= (m * dv).sum(0) / m.sum()
        v[atoms] += dv * np.sqrt(E / (0.5 * (m * dv**2).sum() / ACC))


class Recorder:
    """Frames of a run, kept in memory and written to one npz file.

    The file holds `frames` (K, N, 3) and `rows`, a JSON list with one dictionary per frame. Rounds
    can also store positions after a relaxation at 0 K in `cold`, with the index of their frame in
    `cold_row`.

    Parameters
    ----------
    path : str or Path
        The npz file to write.
    **fixed
        Arrays that do not change during the run.
    """

    def __init__(self, path, **fixed):
        self.path, self.fixed, self.frames, self.rows, self.cold, self.cold_row = (
            Path(path),
            fixed,
            [],
            [],
            [],
            [],
        )

    def add(self, pos: NDArray, cold: NDArray | None = None, **row) -> None:
        """Append one frame, with the facts about it in `row`."""
        if cold is not None:
            self.cold.append(np.asarray(cold, np.float32))
            self.cold_row.append(len(self.rows))
        self.frames.append(np.asarray(pos, np.float32))
        self.rows.append(row)

    def save(self, **more) -> None:
        """Write the file. The old one is replaced only after the new one is complete."""
        tmp = self.path.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            frames=np.array(self.frames),
            rows=json.dumps(self.rows),
            cold=np.array(self.cold),
            cold_row=self.cold_row,
            **self.fixed,
            **more,
        )
        tmp.replace(self.path)
