"""Inelastic events of the beam: how often each kind happens, how much energy it leaves, and where.

A LossType draws its losses for a whole run (`draw`), and turns each loss into sites (`track`). A site is
(position, channel, energy). What a channel does to the atoms is a handler in chemistry.py. So a new kind
of damage needs a LossType here, a handler there, or both. LOSSES lists the default types.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .tracks import LossTables, simulate_event
from .units import A0, COUL

MV2 = 1.54e5           # m v^2 / 2 of a 300 keV electron with its true speed, eV


@dataclass
class Track:
    sites: list                                     # [position (3,), channel name, energy in eV]
    stops: list = field(default_factory=list)       # where freed electrons come to rest


class LossType:
    name = "loss"

    def draw(self, scene, dose, rng):
        """All losses up to `dose` (e/A^2): arrays dose (n,), position (n, 3), energy (n,), and kind (n,) as text."""
        raise NotImplementedError

    def track(self, scene, x, energy, rng) -> Track:
        raise NotImplementedError


class Valence(LossType):
    """Losses to the valence electrons and to the O K shell of ice, from the dielectric model in tracks.py. Protein
    gets the same spectrum at a higher rate."""
    name = "valence"
    protein_rate = 1.61          # losses per volume in protein over ice (Leapman and Sun 1995)

    def __init__(self, tables=None):
        self.tab = tables or LossTables()

    def draw(self, scene, dose, rng):
        n = rng.poisson(dose * scene.box.prod() / self.tab.mfp * self.protein_rate)
        x = rng.random((n, 3)) * scene.box
        prot = np.zeros(n, bool)
        if scene.n_protein:
            from scipy.spatial import cKDTree
            prot = cKDTree(scene.wrap(scene.pos0), boxsize=scene.box).query(x)[1] < scene.n_protein
        keep = prot | (rng.random(n) < 1 / self.protein_rate)
        x, prot = x[keep], prot[keep]
        return rng.random(len(x)) * dose, x, self.tab.sample_primary(rng, len(x)), np.where(prot, "protein", "ice")

    def track(self, scene, x, energy, rng):
        ev = simulate_event(self.tab, rng, loss=float(energy))
        return Track([[scene.wrap(x + np.array(s[:3])), s[3], float(s[4])] for s in ev.sites],
                     [scene.wrap(x + np.array(e)) for e in ev.electrons])


class CoreK(Valence):
    """K losses of one element, at its atoms, with a Bethe cross section. The tail falls as E^-3.5 (assumed)."""
    b, c = 0.9, 0.65              # Bethe parameters (assumed)

    def __init__(self, Z, edge, tables=None):
        super().__init__(tables)
        self.Z, self.edge, self.name = Z, edge, {6: "CK", 7: "NK"}.get(Z, f"K{Z}")

    def cross_section(self):
        """A^2 per atom."""
        ry = COUL / (2 * A0)
        return 4 * np.pi * A0 ** 2 * ry ** 2 / (MV2 * self.edge) * 2 * self.b * np.log(self.c * 4 * MV2 / self.edge)

    def draw(self, scene, dose, rng):
        at = np.flatnonzero(scene.Z == self.Z)
        n = rng.poisson(self.cross_section() * dose * len(at))
        x = scene.wrap(scene.pos0[rng.choice(at, n)]) if n else np.zeros((0, 3))
        return rng.random(n) * dose, x, self.edge * (1 - rng.random(n)) ** (-1 / 2.5), np.full(n, self.name)


class HeatOnly(LossType):
    """Heat-only baseline: the losses of another type, each as `energy` eV of heat in one place."""

    def __init__(self, of: LossType, energy=30.0):
        self.of, self.energy, self.name = of, energy, f"heat from {of.name}"

    def draw(self, scene, dose, rng):
        return self.of.draw(scene, dose, rng)

    def track(self, scene, x, energy, rng):
        return Track([[x, "heat" if self.energy > 0 else "none", self.energy]])


def losses(model="events", energy=30.0):
    """List of loss types. model: "events", "heat" (energy eV per loss) or "control" (no energy)."""
    t = LossTables()
    out = [Valence(t), CoreK(6, 284.0, t), CoreK(7, 401.0, t)]
    if model == "events":
        return out
    return [HeatOnly(x, energy if model == "heat" else 0.0) for x in out]


class Queue:
    """Units of work, each a small cluster of sites. A round takes units at least dsep apart from the
    next `ahead` e/A^2. Losses are independent, so swapping two of them gives an equally likely run."""

    def __init__(self, box, dsep, ahead=2.0):
        self.box, self.dsep, self.ahead, self.units = np.asarray(box, float), dsep, ahead, []

    def add(self, dose, sites, data):
        self.units.append((dose, np.atleast_2d(np.asarray(sites, float)), data))
        self.units.sort(key=lambda u: u[0])

    def take(self, nmax=64):
        out, rest, taken = [], [], np.zeros((0, 3))
        end = self.units[0][0] + self.ahead
        for u in self.units:
            near = u[0] > end or len(out) >= nmax
            if not near and len(taken):
                d = u[1][:, None] - taken[None]
                d -= self.box * np.round(d / self.box)
                near = (d * d).sum(-1).min() < self.dsep ** 2
            if near:
                rest.append(u)
            else:
                out.append(u)
                taken = np.concatenate([taken, u[1]])
        self.units = rest
        return out
