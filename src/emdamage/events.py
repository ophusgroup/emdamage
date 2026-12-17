"""Inelastic events of the beam: how often each kind happens, how much energy it leaves, and where.

A LossType draws its energy losses for a whole run (`draw`) and turns each loss into sites
(`track`). A site is a position, a channel, and an energy. The module `chemistry` holds one handler
per channel, which changes the atoms. A new kind of damage therefore needs a LossType here, a
handler there, or both.
"""

from __future__ import annotations

from bisect import insort
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from .tracks import LossTables, simulate_event
from .units import A0, ALPHA, AMU, MASS, MC2, R_E, RY, SYMBOL

if TYPE_CHECKING:
    from .scene import Scene

MV2 = 1.54e5  # m v^2 / 2 of a 300 keV electron with its true speed, eV


@dataclass
class Track:
    """What one energy loss leaves in the specimen.

    Attributes
    ----------
    sites : list
        One entry [position (3,), channel name, energy in eV] per ionized, excited, or heated site.
    stops : list
        Positions where the freed electrons come to rest.
    """

    sites: list  # [position (3,), channel name, energy in eV]
    stops: list = field(default_factory=list)  # where freed electrons come to rest


class LossType:
    """Base class for one kind of energy loss."""

    name = "loss"

    def draw(
        self, scene: Scene, dose: float, rng: np.random.Generator
    ) -> tuple[NDArray, NDArray, NDArray, NDArray]:
        """Draw all losses of a run.

        Parameters
        ----------
        scene : Scene
            The atoms.
        dose : float
            Total dose, e/A^2.
        rng : np.random.Generator
            Source of random numbers.

        Returns
        -------
        dose, position, energy, kind : NDArray
            Dose at which each loss happens (n,), its position (n, 3), its energy in eV (n,), and
            its kind as text (n,), for example "ice" or "protein".
        """
        raise NotImplementedError

    def track(self, scene: Scene, x: NDArray, energy: float, rng: np.random.Generator) -> Track:
        """Sites left by one loss of `energy` eV at position `x`."""
        raise NotImplementedError


class Valence(LossType):
    """Losses to the valence electrons, and to the O K shell of ice.

    The spectrum and the mean free path come from the dielectric model in `tracks`. Protein uses
    the spectrum of ice with a higher rate per volume, from the measurements of Leapman and Sun
    (1995).

    Parameters
    ----------
    tables : LossTables, optional
        Tables to share between loss types.
    """

    name = "valence"
    protein_rate = 1.61  # losses per volume in protein over ice (Leapman and Sun 1995)

    def __init__(self, tables=None):
        self.tab = tables or LossTables()

    def draw(self, scene: Scene, dose: float, rng: np.random.Generator):
        """Draw all losses of a run. See `LossType.draw`."""
        n = rng.poisson(dose * scene.box.prod() / self.tab.mfp * self.protein_rate)
        x = rng.random((n, 3)) * scene.box
        prot = np.zeros(n, bool)
        if scene.n_protein:
            from scipy.spatial import cKDTree

            prot = cKDTree(scene.wrap(scene.pos0), boxsize=scene.box).query(x)[1] < scene.n_protein
        keep = prot | (rng.random(n) < 1 / self.protein_rate)
        x, prot = x[keep], prot[keep]
        return (
            rng.random(len(x)) * dose,
            x,
            self.tab.sample_primary(rng, len(x)),
            np.where(prot, "protein", "ice"),
        )

    def track(self, scene: Scene, x: NDArray, energy: float, rng: np.random.Generator) -> Track:
        """Follow the secondary electrons of one loss. See `LossType.track`."""
        ev = simulate_event(self.tab, rng, loss=float(energy))
        return Track(
            [[scene.wrap(x + np.array(s[:3])), s[3], float(s[4])] for s in ev.sites],
            [scene.wrap(x + np.array(e)) for e in ev.electrons],
        )


class CoreK(Valence):
    """K-shell losses of one element, placed at its atoms.

    The cross section follows the Bethe formula with assumed parameters b and c. The spectrum above
    the edge falls as E^-3.5, which is also assumed.

    Parameters
    ----------
    Z : int
        Atomic number.
    edge : float
        Binding energy of the K shell, eV.
    tables : LossTables, optional
        Tables to share between loss types.
    """

    b, c = 0.9, 0.65  # Bethe parameters (assumed)

    def __init__(self, Z, edge, tables=None):
        super().__init__(tables)
        self.Z, self.edge, self.name = Z, edge, {6: "CK", 7: "NK"}.get(Z, f"K{Z}")

    def cross_section(self) -> float:
        """Cross section for ionization of the K shell, A^2 per atom."""
        return (
            4
            * np.pi
            * A0**2
            * RY**2
            / (MV2 * self.edge)
            * 2
            * self.b
            * np.log(self.c * 4 * MV2 / self.edge)
        )

    def draw(self, scene: Scene, dose: float, rng: np.random.Generator):
        """Draw all losses of a run. See `LossType.draw`."""
        at = np.flatnonzero(scene.Z == self.Z)
        n = rng.poisson(self.cross_section() * dose * len(at))
        x = scene.wrap(scene.pos0[rng.choice(at, n)]) if n else np.zeros((0, 3))
        return (
            rng.random(n) * dose,
            x,
            self.edge * (1 - rng.random(n)) ** (-1 / 2.5),
            np.full(n, self.name),
        )


class KnockOn(LossType):
    """Elastic collisions that give energy directly to the nucleus of one element.

    We use the McKinley-Feshbach cross section without screening. Momentum
    conservation fixes the angle of the recoil: an atom that receives the energy T moves at an
    angle with cos^2 = T / T_max to the beam, which travels along +z. Most recoils have a small
    energy and are therefore nearly perpendicular to the beam.

    Parameters
    ----------
    Z : int
        Atomic number.
    E_min : float, default 1.0
        Smallest energy transfer to simulate, eV.
    beam : float, default 300e3
        Energy of the beam, eV.
    """

    kind = "knock-on"

    def __init__(self, Z: int, E_min: float = 1.0, beam: float = 300e3):
        self.Z, self.E_min, self.name = Z, E_min, f"knock-on {SYMBOL[Z]}"
        self.b2 = 1 - 1 / (1 + beam / MC2) ** 2
        self.E_max = 2 * beam * (beam + 2 * MC2) / (MASS[Z] * AMU)

    def cross_section(self, E: float | None = None) -> float:
        """Cross section for an energy transfer above `E` eV (default E_min), A^2 per atom."""
        x = self.E_max / (E or self.E_min)
        if x <= 1:
            return 0.0
        s = x - 1 - self.b2 * np.log(x)
        s += np.pi * self.Z * ALPHA * np.sqrt(self.b2) * (2 * np.sqrt(x) - 2 - np.log(x))
        return np.pi * (self.Z * R_E) ** 2 * (1 - self.b2) / self.b2**2 * s

    def sample(self, n: int, rng: np.random.Generator) -> NDArray:
        """Draw `n` energy transfers between E_min and the maximum, eV."""
        out, c = np.zeros(0), np.pi * self.Z * ALPHA * np.sqrt(self.b2)
        while len(out) < n:
            # 1 / T^2 from the Rutherford formula, then accept by the factor of McKinley and Feshbach
            T = 1 / (1 / self.E_min - rng.random(2 * n + 8) * (1 / self.E_min - 1 / self.E_max))
            t = T / self.E_max
            w = 1 - self.b2 * t + c * (np.sqrt(t) - t)
            out = np.concatenate([out, T[rng.random(len(T)) * (1 + c / 4) < w]])
        return out[:n]

    def draw(self, scene: Scene, dose: float, rng: np.random.Generator):
        """Draw all collisions of a run. See `LossType.draw`."""
        at = np.flatnonzero(scene.Z == self.Z)
        n = rng.poisson(self.cross_section() * dose * len(at)) if self.E_max > self.E_min else 0
        x = scene.wrap(scene.pos0[rng.choice(at, n)]) if n else np.zeros((0, 3))
        return rng.random(n) * dose, x, self.sample(n, rng), np.full(n, self.kind)

    def track(self, scene: Scene, x: NDArray, energy: float, rng: np.random.Generator) -> Track:
        """One site at the atom that was hit."""
        return Track([[x, self.name, float(energy)]])


class HeatOnly(LossType):
    """Baseline without chemistry: each loss becomes heat in one place.

    Comparing this baseline with the full event model shows how much of the damage comes from
    broken bonds, charges, and radicals.

    Parameters
    ----------
    of : LossType
        Loss type that provides the number and the positions of the losses.
    energy : float, default 30.0
        Heat per loss, eV. Zero gives a control run.
    """

    def __init__(self, of: LossType, energy=30.0):
        self.of, self.energy, self.name = of, energy, f"heat from {of.name}"

    def draw(self, scene: Scene, dose: float, rng: np.random.Generator):
        """Draw all losses of a run. See `LossType.draw`."""
        return self.of.draw(scene, dose, rng)

    def track(self, scene: Scene, x: NDArray, energy: float, rng: np.random.Generator) -> Track:
        """One site that receives all the heat."""
        return Track([[x, "heat" if self.energy > 0 else "none", self.energy]])


def losses(model: str = "events", energy: float = 30.0, knock_on: bool = True) -> list[LossType]:
    """Loss types of one damage model.

    Parameters
    ----------
    model : {"events", "heat", "control"}
        "events" includes ionization, excitation, secondary electrons, and knock-on collisions.
        "heat" turns every loss into heat. "control" runs the same steps without energy, which measures the thermal
        background.
    energy : float, default 30.0
        Heat per loss for the model "heat", eV.
    knock_on : bool, default True
        Include knock-on collisions in the model "events".

    Returns
    -------
    list of LossType
    """
    t = LossTables()
    out = [Valence(t), CoreK(6, 284.0, t), CoreK(7, 401.0, t)]
    if model == "events":
        return out + [KnockOn(Z) for Z in (1, 6, 7, 8, 16) if knock_on]
    return [HeatOnly(x, energy if model == "heat" else 0.0) for x in out]


class Queue:
    """Work that waits to be simulated, in order of dose.

    One unit of work is a small cluster of sites that relax together. Losses far apart do not
    influence each other, therefore one round of molecular dynamics can relax many units at once.
    Swapping two independent losses gives an equally likely run.

    Parameters
    ----------
    box : array_like
        Box lengths, (3,), A.
    dsep : float
        Smallest distance between two units of one round, A.
    ahead : float, default 2.0
        A round may take units up to this dose after the first one that waits, e/A^2.
    """

    def __init__(self, box, dsep, ahead=2.0):
        self.box, self.dsep, self.ahead, self.units = np.asarray(box, float), dsep, ahead, []

    def add(self, dose: float, sites: NDArray, data: dict) -> None:
        """Add a unit with its dose, its positions (n, 3), and any data for the simulation."""
        insort(
            self.units, (dose, np.atleast_2d(np.asarray(sites, float)), data), key=lambda u: u[0]
        )

    def take(self, nmax: int | None = None) -> list:
        """Remove and return the units of the next round, at most `nmax`."""
        out, rest, taken = [], [], np.zeros((0, 3))
        end = self.units[0][0] + self.ahead
        for u in self.units:
            near = u[0] > end or (nmax is not None and len(out) >= nmax)
            if not near and len(taken):
                d = u[1][:, None] - taken[None]
                d -= self.box * np.round(d / self.box)
                near = (d * d).sum(-1).min() < self.dsep**2
            if near:
                rest.append(u)
            else:
                out.append(u)
                taken = np.concatenate([taken, u[1]])
        self.units = rest
        return out
