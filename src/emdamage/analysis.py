"""Read run files and measure motion, fading, and chemistry."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
from numpy.typing import NDArray

from .species import NICE, molecules
from .units import data_root


class Run:
    """One run file.

    Positions are those at the end of each round, relaxed at 0 K if the file has them.

    Parameters
    ----------
    name : str
        Name of the file in the folder runs, without its ending.

    Attributes
    ----------
    pos : NDArray
        Positions, (K, N, 3), A. The first entry is the structure before the beam.
    dose : NDArray
        Dose of each entry, (K,), e/A^2.
    row : list of dict
        Facts about each entry, such as events, charges, and labels.
    still : bool
        True if the positions were relaxed at 0 K and hold no thermal motion.
    """

    def __init__(self, name: str):
        r = np.load(data_root() / "runs" / f"{name}.npz", allow_pickle=True)
        self.file, self.name = r, name
        self.rows = json.loads(str(r["rows"]))
        self.Z, self.box, self.n_protein = r["Z"], r["box"], int(r["n_protein"])
        self.still = "cold" in r.files and len(r["cold"]) > 0
        settled = [i for i, x in enumerate(self.rows) if x.get("settled")]
        if settled:  # one relaxed frame per step of dose
            self.k = [0] + settled
            self.pos = r["frames"][self.k]
            if self.still:
                self.pos[0] = r["cold"][0]
        elif self.still:
            self.k, self.pos = list(r["cold_row"]), r["cold"]
        else:
            n = len(self.rows)
            self.k = [0] + [
                i for i in range(1, n) if i + 1 == n or self.rows[i + 1]["t"] < self.rows[i]["t"]
            ]
            self.pos = r["frames"][self.k]
        self.row = [self.rows[i] for i in self.k]
        self.dose = np.array([x["dose"] for x in self.row])
        i = np.arange(len(self.Z))
        self.water_O = np.flatnonzero((self.Z == 8) & (i >= self.n_protein))
        self.heavy = np.flatnonzero((self.Z > 1) & (i < self.n_protein))

    def mic(self, d: NDArray) -> NDArray:
        """Shortest periodic image of difference vectors."""
        return d - self.box * np.round(d / self.box)

    @property
    def one_site(self) -> bool:
        """True for heat-only and control runs, where every loss is one site."""
        return {c[0] for x in self.rows for c in x.get("channel", [])} <= {"heat", "none"}

    def losses(self) -> dict[str, float]:
        """Number of beam losses behind the events of the run, per medium.

        In heat-only and control runs this is a plain count. An event run takes clusters of sites
        out of order, and distant clusters may come much later than the loss that they belong to.
        For an unfinished event run we therefore return the share of the work done times all losses
        of the run.
        """
        f = self.file
        kind = np.asarray(f["loss_kind"])
        real = kind != "knock-on"  # an elastic collision is not an energy loss of this count
        kind = np.where(kind == "ice", "ice", "protein")
        done = np.array(sorted({i for x in self.rows for i in x["done"]}), int)
        if self.one_site or len(done) == len(kind):
            return dict(Counter(kind[done][real[done]].tolist()))
        total = float(f["dose_total"]) if "dose_total" in f.files else float(f["loss_dose"].max())
        return {
            k: round(float(v * self.dose[-1] / total), 1)
            for k, v in Counter(kind[real].tolist()).items()
        }

    def moved(self) -> NDArray:
        """
        Displacement of the water oxygens since the start, (K, atom, 3), A, without common drift.
        """
        u = self.pos[:, self.water_O].astype(float) - self.pos[0, self.water_O]
        return u - u.mean(1, keepdims=True)

    def species(self, k: int) -> Counter:
        """Number of molecules of each kind in entry `k`, without intact water."""
        _, nm = molecules(self.pos[k].astype(float), self.Z, self.box)
        c = Counter(NICE.get(x, x) for x in nm)
        c.pop("H2O", None)
        return c


def directions(n: int = 1500, seed: int = 0) -> NDArray:
    """Random unit vectors, (n, 3)."""
    d = np.random.default_rng(seed).normal(size=(n, 3))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def correlation(u: NDArray, d: float, n: int = 600) -> NDArray:
    """Share of the scattered field that independent atoms keep after they move.

    Parameters
    ----------
    u : NDArray
        Displacements, (..., atom, 3), A.
    d : float
        Resolution, A.
    n : int, default 600
        Number of directions in the average.

    Returns
    -------
    NDArray
        Average of cos(2 pi q . u) over atoms and directions with |q| = 1 / d.
    """
    k = 2 * np.pi / d * directions(n)
    return np.array([np.cos(x @ k.T).mean() for x in u.reshape(-1, *u.shape[-2:])]).reshape(
        u.shape[:-2]
    )


def fade_rate(dose: NDArray, kept: NDArray, floor: float = 0.2) -> float:
    """Rate of an exponential decay with dose, per e/A^2.

    The start value is a free parameter of the fit, so that thermal motion does not count as
    damage. We fit only up to the dose where less than `floor` is left, since the rest is noise.
    """
    low = np.flatnonzero(kept[1:] < floor)
    n = max(low[0] if len(low) else len(kept), 3) + 1
    return -np.polyfit(dose[1:n], np.log(np.clip(kept[1:n], 0.02, None)), 1)[0]


def superpose(x: NDArray, ref: NDArray) -> NDArray:
    """Rotate and shift the positions `x` onto `ref` with the smallest rms distance (Kabsch)."""
    a, b = x - x.mean(0), ref - ref.mean(0)
    U, _, V = np.linalg.svd(a.T @ b)
    return a @ U @ np.diag([1, 1, np.sign(np.linalg.det(U @ V))]) @ V + ref.mean(0)


def structure_factor_kept(x: NDArray, ref: NDArray, w: NDArray, d: float) -> float:
    """Correlation of the Fourier coefficients of two structures on one shell.

    Parameters
    ----------
    x, ref : NDArray
        Positions of the same atoms after and before damage, (N, 3), A.
    w : NDArray
        Weight of each atom, (N,). The atomic number is a reasonable choice.
    d : float
        Resolution of the shell, A.

    Returns
    -------
    float
        One for identical structures and zero for unrelated ones.
    """
    q = 2j * np.pi / d * directions()
    A, B = np.exp(q @ ref.T) @ w, np.exp(q @ x.T) @ w
    return float((A.conj() * B).real.sum() / (abs(A) ** 2).sum())


def ring(
    pos: NDArray,
    Z: NDArray,
    box: NDArray,
    lo: float = 0.2,
    hi: float = 0.42,
    dq: float = 0.005,
    per_shell: int = 1500,
    seed: int = 0,
) -> tuple[float, float, NDArray, NDArray]:
    """Position of the first diffraction ring of ice.

    We average the electron scattering over shells of reciprocal space, divide it by the scattering
    of the same atoms without any order, smooth the curve, and take its maximum. Low-density
    amorphous ice has this ring at 3.7 A.

    Parameters
    ----------
    pos, Z, box : NDArray
        Positions (N, 3) in A, atomic numbers (N,), and box lengths (3,) in A.
    lo, hi : float
        Range of spatial frequencies, 1/A.
    dq : float, default 0.005
        Width of one shell, 1/A.
    per_shell : int, default 1500
        Largest number of reciprocal lattice points per shell.
    seed : int, default 0
        Seed for the choice of these points.

    Returns
    -------
    spacing : float
        Spacing of the maximum, A.
    height : float
        Relative intensity of the maximum.
    spacings, intensity : NDArray
        The whole curve.
    """
    from .imaging import atom_potential_ft

    L, rng = np.asarray(box, float), np.random.default_rng(seed)
    n = np.ceil(hi * L).astype(int) + 1
    g = np.stack(np.meshgrid(*[np.arange(-k, k + 1) for k in n], indexing="ij"), -1).reshape(-1, 3)
    q = np.linalg.norm(g / L, axis=1)
    half = (g[:, 2] > 0) | ((g[:, 2] == 0) & ((g[:, 1] > 0) | ((g[:, 1] == 0) & (g[:, 0] > 0))))
    k = np.where(half & (q > lo) & (q < hi), ((q - lo) / dq).astype(int), -1)
    Q, S = [], []
    kinds = np.unique(Z)
    for j in range(int(round((hi - lo) / dq))):
        i = rng.permutation(np.flatnonzero(k == j))[:per_shell]
        if len(i) == 0:
            continue
        f = {z: atom_potential_ft(int(z), q[i]) for z in kinds}
        amp = sum(
            f[z] * np.array([np.exp(2j * np.pi * (pos[Z == z] / L @ a)).sum() for a in g[i]])
            for z in kinds
        )
        Q.append(q[i].mean())
        S.append((abs(amp) ** 2 / sum((Z == z).sum() * f[z] ** 2 for z in kinds)).mean())
    Q, S = np.array(Q), np.array(S)
    x = np.arange(len(S))
    w = np.exp(
        -0.5 * ((x[:, None] - x) / 2.5) ** 2
    )  # the ring is broad and one small box is noisy
    S = w @ S / w.sum(1)
    top = int(S.argmax())
    return float(1 / Q[top]), float(S[top]), 1 / Q, S
