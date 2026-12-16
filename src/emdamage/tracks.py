"""Energy losses of beam electrons in ice, and the secondary electrons that they release.

The dielectric model of amorphous ice uses the Drude parameters of Emfietzoglou et al. (2007), as
tabulated by Yoffe et al. (arXiv:2604.01927, Table 2). From this model we calculate:

- the loss spectrum of a 300 keV electron, with a dipole part up to the Bethe ridge (Egerton) and
  close collisions with nearly free electrons (Moller), and
- the inelastic mean free path of secondary electrons, in the optical approximation of Ashley
  (1988) with exchange.

An electron below 7 eV can no longer excite water. It stops at a distance drawn from the fit of
Meesungnoen et al. (2002) for amorphous ice, as coded in the Geant4 class
G4DNAOneStepThermalizationModel. Elastic scattering changes the direction of secondary electrons
over an assumed distance, see `transport_mfp`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .units import A0, MC2, RY, water_per_A3

N_WATER = water_per_A3()  # molecules per A^3
EP2 = (
    4 * np.pi * (10 * N_WATER) * A0**3 * (2 * RY) ** 2
)  # plasma energy squared, 10 electrons per H2O

# name, E0, Gamma, f, threshold (eV), kind
CHANNELS = [
    ("A1B1", 8.65, 1.6, 0.0090, 7.0, "exc"),
    ("B1A1", 10.50, 2.5, 0.0096, 7.0, "exc"),
    ("RydA", 12.60, 3.5, 0.0210, 7.0, "exc"),
    ("RydC", 14.10, 3.0, 0.0040, 7.0, "exc"),
    ("Diff", 14.50, 2.5, 0.0030, 7.0, "exc"),
    ("1b1", 15.40, 5.7, 0.1250, 10.0, "ion"),
    ("3a1", 18.60, 7.1, 0.1300, 13.0, "ion"),
    ("1b2", 24.50, 15.0, 0.1100, 17.0, "ion"),
    ("2a1", 38.00, 30.0, 0.4110, 32.0, "ion"),
    ("K", 450.0, 360.0, 0.3143, 540.0, "ion"),
]
NAMES = [c[0] for c in CHANNELS]
BIND = np.array([c[4] for c in CHANNELS])
IS_ION = np.array([c[5] == "ion" for c in CHANNELS])


def dielectric(E: NDArray) -> NDArray:
    """Optical energy-loss function of amorphous ice, split into channels.

    Parameters
    ----------
    E : NDArray
        Energy loss, eV, (n,).

    Returns
    -------
    NDArray
        Share of each channel in Im(-1 / eps), (len(CHANNELS), n). The sum over channels is the
        loss function.
    """
    E = np.asarray(E, float)
    e1, e2 = np.ones_like(E), []
    for _, E0, G, f, thr, kind in CHANNELS:
        den = (E0**2 - E**2) ** 2 + (G * E) ** 2
        if kind == "ion":
            im, re = f * G * E / den, f * (E0**2 - E**2) / den
        else:
            im = 2 * f * (G * E) ** 3 / den**2
            re = f * (E0**2 - E**2) * ((E0**2 - E**2) ** 2 + 3 * (G * E) ** 2) / den**2
        e2.append(EP2 * im * (E > thr))
        e1 = e1 + EP2 * re
    e2 = np.array(e2)
    tot = e2.sum(0)
    return e2 / (e1**2 + tot**2)


class LossTables:
    """Loss spectrum of the beam, and scattering tables for secondary electrons.

    Parameters
    ----------
    T0 : float, default 300e3
        Energy of the beam, eV.
    Emax : float, default 2.0e4
        Largest energy loss in the tables, eV.

    Attributes
    ----------
    E, spec : NDArray
        Energy losses in eV, and their probability per path length and energy, 1/(A eV).
    mfp : float
        Inelastic mean free path of the beam, A.
    stop : float
        Average energy loss per path length, eV/A.
    """

    def __init__(self, T0: float = 300e3, Emax: float = 2.0e4):
        self.E = np.concatenate([np.arange(6, 100, 0.1), np.geomspace(100, Emax, 3000)])
        self.elf = dielectric(self.E)
        E = self.E
        g = 1 + T0 / MC2
        b2 = 1 - 1 / g**2
        mv2 = MC2 * b2
        # dipole losses up to the Bethe ridge (Egerton): P = ELF / (pi a0 m v^2) ln(1 + (thc/thE)^2)
        thE, thc = E / (g * mv2), np.sqrt(2 * E / (g**2 * mv2))
        self.dip = self.elf / (np.pi * A0 * mv2) * np.log1p((thc / thE) ** 2)
        # close collisions with electrons bound by less than E (Moller, with the leading terms), per A per eV
        r0 = 2.8179403e-5
        n_e = np.where(E > 540, 10, 8) * N_WATER
        x = E / T0
        self.hard = 2 * np.pi * r0**2 * MC2 / b2 * n_e / E**2 * (1 - x * (1 - b2)) * (E > 60)
        self.spec = self.dip.sum(0) + self.hard
        dE = np.gradient(E)
        self.dE = dE
        self.mfp = 1 / (self.spec * dE).sum()
        self.stop = (self.spec * E * dE).sum()
        self.cdf = np.cumsum(self.spec * dE)
        self.cdf /= self.cdf[-1]
        self._low()

    def _low(self):
        """
        Inelastic mean free path and loss distribution for electrons of 7 eV to 20 keV (Ashley
        1988).
        """
        self.T = np.geomspace(7.2, 2.0e4, 260)
        self.linv, self.lcdf = np.zeros(len(self.T)), []
        for k, T in enumerate(self.T):
            a = self.E / T
            ok = (a < 1) & (self.E <= max(0.5 * (T + 10.0), min(T, 15.0)))
            aa = np.clip(a, 1e-9, 1)
            L = np.where(ok, (1 - aa) * np.log(4 / aa) - 1.75 * aa + aa**1.5 - 33 / 32 * aa**2, 0)
            p = self.elf.sum(0) / (2 * np.pi * A0 * T) * np.clip(L, 0, None) * self.dE
            self.linv[k] = p.sum()
            c = np.cumsum(p)
            self.lcdf.append(c / c[-1] if c[-1] > 0 else np.ones_like(c))

    def sample_primary(self, rng: np.random.Generator, n: int) -> NDArray:
        """Draw `n` energy losses of the beam, eV."""
        return np.interp(rng.random(n), self.cdf, self.E)

    def channel(self, rng: np.random.Generator, E: float) -> int:
        """Draw the channel that takes an energy loss.

        Each channel is weighted by its share of the loss function at this energy.

        Returns
        -------
        int
            Index into CHANNELS.
        """
        w = np.array([np.interp(E, self.E, e) for e in self.elf]) * (BIND < E)
        if w.sum() <= 0:
            return 5
        return int(rng.choice(len(w), p=w / w.sum()))

    def step(self, rng: np.random.Generator, T: float) -> tuple[float, float]:
        """Draw the next loss of a secondary electron.

        Parameters
        ----------
        rng : np.random.Generator
            Source of random numbers.
        T : float
            Energy of the electron, eV.

        Returns
        -------
        distance, loss : float
            Path length to the next loss in A, and the energy lost there in eV.
        """
        k = int(np.clip(np.searchsorted(self.T, T), 0, len(self.T) - 1))
        if self.linv[k] <= 0:
            return np.inf, 0.0
        return rng.exponential(1 / self.linv[k]), min(
            float(np.interp(rng.random(), self.lcdf[k], self.E)), T
        )


# an electron whose next loss would be more than this path away (A) is taken as below excitation:
# losses to molecular vibrations, not modeled, slow it first (assumed)
MAX_PATH = 1000.0


def thermal_distance(rng: np.random.Generator, k: float) -> NDArray:
    """Vector from where an electron of `k` eV stops exciting water to where it comes to rest, A."""
    g = [7.3144e-05, -2.2474e-03, 3.4555e-02, -4.3574e-01, 2.8954, -1.0381, 1.4300]
    r = max(np.polyval(g, min(max(k, 0.1), 8.0)), 0.5) * 10
    return rng.normal(size=3) * 0.62666 * r


def transport_mfp(T: float) -> float:
    """Distance over which an electron of `T` eV loses its direction, A.

    We assume 10 A below 150 eV, and growth as T^1.5 above. This gives about 170 A at 1 keV, close
    to the transport cross sections of water above 1 keV.
    """
    return 10.0 * max(1.0, (T / 150.0)) ** 1.5


def scatter(rng: np.random.Generator, u: NDArray, d: float, ltr: float) -> NDArray:
    """Direction after a path `d`, with exponential loss of memory over the distance `ltr`."""
    c = np.exp(-d / ltr)
    v = c * u + np.sqrt(max(1 - c * c, 0)) * rng.normal(size=3) / np.sqrt(3)
    return v / np.linalg.norm(v)


@dataclass
class Event:
    """
    Everything that one energy loss of one beam electron does. Positions are relative to the loss,
    in A.

    Attributes
    ----------
    loss : float
        Energy loss, eV.
    sites : list of tuple
        (x, y, z, channel name, energy in eV that stays as a hole or excitation).
    electrons : list of tuple
        (x, y, z) where each freed electron comes to rest.
    heat : list of tuple
        (x, y, z, eV) of electrons too slow to excite water.
    auger : int
        Number of Auger electrons.
    """

    loss: float
    sites: list = field(
        default_factory=list
    )  # (x, y, z, channel name, energy left as a hole or excitation)
    electrons: list = field(default_factory=list)  # (x, y, z): where each freed electron stops
    heat: list = field(
        default_factory=list
    )  # (x, y, z, eV): energy below 7 eV given to the lattice
    auger: int = 0


def simulate_event(tab: LossTables, rng: np.random.Generator, loss: float | None = None) -> Event:
    """Follow one energy loss and all secondary electrons that it releases.

    Parameters
    ----------
    tab : LossTables
        Tables of the specimen.
    rng : np.random.Generator
        Source of random numbers.
    loss : float, optional
        Energy loss, eV. It is drawn from the loss spectrum if not given.

    Returns
    -------
    Event
    """
    E = float(tab.sample_primary(rng, 1)[0]) if loss is None else loss
    ev = Event(E)
    stack = []

    def hit(p, E, u):
        ch = tab.channel(rng, E)
        B = BIND[ch]
        if not IS_ION[ch]:
            ev.sites.append((*p, NAMES[ch], E))
            return
        ev.sites.append((*p, NAMES[ch], min(B, E)))
        if E - B > 0:
            # the ejected electron leaves roughly sideways to the incoming one
            v = rng.normal(size=3)
            stack.append((np.array(p), v / np.linalg.norm(v), E - B))
        if NAMES[ch] == "K":  # oxygen K hole: one Auger electron of about 500 eV
            ev.auger += 1
            v = rng.normal(size=3)
            stack.append((np.array(p), v / np.linalg.norm(v), 500.0))

    hit((0.0, 0.0, 0.0), E, np.array([0, 0, 1.0]))
    while stack:
        p, u, T = stack.pop()
        while T > 7.2:
            d, w = tab.step(rng, T)
            if not np.isfinite(d) or w <= 0:
                break
            ltr = transport_mfp(T)
            if d > MAX_PATH:  # too slow to excite again: thermalizes from here
                break
            if d > 4 * ltr:  # many changes of direction: diffusion limit
                p = p + rng.normal(size=3) * np.sqrt(2 * d * ltr / 3)
                v = rng.normal(size=3)
                u = v / np.linalg.norm(v)
            else:
                left = d
                while left > 0:  # walk in pieces so that the path can curl up
                    s = min(left, 0.5 * ltr)
                    p = p + u * s
                    u = scatter(rng, u, s, ltr)
                    left -= s
            hit(tuple(p), w, u)
            T -= w
        ev.heat.append((*p, T))
        ev.electrons.append(tuple(p + thermal_distance(rng, T)))
    return ev


def sites_per_loss(tab: LossTables, n: int = 300, seed: int = 0) -> float:
    """Average number of damaged sites per beam loss in ice.

    About half of all losses make one site, and a few in a thousand make hundreds. A plain average
    converges slowly for this distribution. We therefore simulate `n` losses in each of ten energy
    ranges and weight the results by the probability of each range.
    """
    rng = np.random.default_rng(seed)
    E = tab.sample_primary(rng, 2_000_000)
    k = np.digitize(E, [15, 25, 50, 100, 200, 500, 1000, 2000, 5000])
    return sum(
        (k == j).mean()
        * np.mean(
            [len(simulate_event(tab, rng, loss=float(e)).sites) for e in rng.choice(E[k == j], n)]
        )
        for j in np.unique(k)
    )
