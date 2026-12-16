"""
The interface that the simulation needs from a potential, and a plain implementation for any force
function.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from ..units import ACC, KB, MASS


class Engine(Protocol):
    """Molecular dynamics of a fixed list of atoms in a periodic box.

    Positions are never wrapped into the box, so that displacements can be read off directly.
    Arrays may live on a GPU and should be read with `np.array`.
    """

    pos: np.ndarray  # (N, 3) A
    vel: np.ndarray  # (N, 3) A/fs
    mass: np.ndarray  # (N, 1) amu
    e: float  # potential energy, eV
    time: float  # fs
    steps: int
    T: float  # bath temperature, K
    gamma: float  # friction, 1/fs

    def set_labels(self, labels: list[tuple[str, list[int]]]) -> None:
        """Declare the ions and radicals.

        Parameters
        ----------
        labels : list of tuple
            Name of each fragment and the indices of its atoms. All other atoms are neutral with
            closed shells. Labels take effect with the next call of `set_state`. Simple potentials
            may ignore them.
        """

    def set_state(self, pos: NDArray, vel: NDArray) -> None:
        """Set positions and velocities."""

    def set_velocity(self, vel: NDArray) -> None:
        """Set velocities only."""

    def set_bath(self, mask: NDArray | None = None) -> None:
        """Couple some atoms to the bath, or all if `mask` is None."""

    def set_free(self, mask: NDArray | None = None) -> None:
        """Let some atoms move, or all if `mask` is None."""

    def run(self, t_stop: float) -> None:
        """Advance to the time `t_stop`, fs."""

    def temperature(self) -> float:
        """Temperature of the atoms that may move, K."""

    def kinetic(self) -> float:
        """Kinetic energy, eV."""


class Verlet:
    """Engine in numpy around a function that returns energy and forces.

    We use the velocity Verlet method with an adaptive time step, such that no atom moves more than
    `dx_max` in one step, and a Langevin bath on chosen atoms.

    Parameters
    ----------
    force : callable
        Function of the positions (N, 3) in A that returns the energy in eV and the forces in eV/A.
    Z, pos, vel, box : NDArray
        Atomic numbers, positions, velocities, and box lengths.
    T : float, default 90.0
        Temperature of the bath, K.
    gamma : float, default 0.02
        Friction of the bath, 1/fs.
    seed : int, default 0
        Seed of the thermal noise.
    dt_max, dt_min : float
        Limits of the time step, fs.
    dx_max : float, default 0.05
        Largest motion of one atom in one step, A.
    """

    def __init__(
        self,
        force,
        Z,
        pos,
        vel,
        box,
        T=90.0,
        gamma=0.02,
        seed=0,
        dt_max=0.5,
        dt_min=0.02,
        dx_max=0.05,
    ):
        self.force, self.Z, self.box = force, np.asarray(Z), np.asarray(box, float)
        self.mass = np.array([MASS[int(z)] for z in Z])[:, None]
        self.T, self.gamma, self.lim = T, gamma, (dt_max, dt_min, dx_max)
        self.rng, self.time, self.steps, self.labels = np.random.default_rng(seed), 0.0, 0, []
        self.set_bath()
        self.free = np.ones((len(Z), 1))
        self.set_state(pos, vel)

    def set_labels(self, labels):
        self.labels = labels

    def set_state(self, pos, vel):
        self.pos, self.vel = np.array(pos, float), np.array(vel, float)
        self.e, self.f = self.force(self.pos)

    def set_velocity(self, vel):
        self.vel = np.array(vel, float)

    def set_bath(self, mask=None):
        self.bath = (np.ones(len(self.Z)) if mask is None else np.asarray(mask, float))[:, None]

    def set_free(self, mask=None):
        self.free = (np.ones(len(self.Z)) if mask is None else np.asarray(mask, float))[:, None]
        self.vel = self.vel * self.free

    def run(self, t_stop):
        m, (hi, lo, dx) = self.mass, self.lim
        while self.time < t_stop - 1e-6:
            v = np.linalg.norm(self.vel, axis=1)
            a = np.linalg.norm(self.f, axis=1) / m[:, 0] * ACC * self.free[:, 0]
            dt = min(
                np.clip((2 * dx / (v + np.sqrt(v * v + 2 * a * dx) + 1e-12)).min(), lo, hi),
                t_stop - self.time,
            )
            self.vel = self.vel + 0.5 * dt * ACC * self.f / m * self.free
            self.pos = self.pos + dt * self.vel
            self.e, self.f = self.force(self.pos)
            self.vel = self.vel + 0.5 * dt * ACC * self.f / m * self.free
            c = np.exp(-self.gamma * self.bath * dt)
            noise = np.sqrt((1 - c * c) * KB * self.T * ACC / m) * self.rng.normal(
                size=self.vel.shape
            )
            self.vel = (c * self.vel + noise) * self.free
            self.time += dt
            self.steps += 1

    def kinetic(self):
        return float((0.5 * self.mass * self.vel**2).sum() / ACC)

    def temperature(self):
        return 2 * self.kinetic() / (3 * self.free.sum() * KB)
