"""Read run files, and measure motion and fading."""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

from .species import NICE, molecules
from .units import data_root


class Run:
    """One run file. `pos[k]` are the positions at the end of round k (k = 0: before the beam), relaxed at 0 K if the
    file has them (`still`), otherwise with thermal motion. `row[k]` and `dose[k]` belong to them."""

    def __init__(self, name):
        r = np.load(data_root() / "runs" / f"{name}.npz", allow_pickle=True)
        self.file, self.name = r, name
        self.rows = json.loads(str(r["rows"]))
        self.Z, self.box, self.n_protein = r["Z"], r["box"], int(r["n_protein"])
        self.still = "cold" in r.files and len(r["cold"]) > 0
        if self.still:
            self.k, self.pos = list(r["cold_row"]), r["cold"]
        else:
            n = len(self.rows)
            self.k = [0] + [i for i in range(1, n) if i + 1 == n or self.rows[i + 1]["t"] < self.rows[i]["t"]]
            self.pos = r["frames"][self.k]
        self.row = [self.rows[i] for i in self.k]
        self.dose = np.array([x["dose"] for x in self.row])
        i = np.arange(len(self.Z))
        self.water_O = np.flatnonzero((self.Z == 8) & (i >= self.n_protein))
        self.heavy = np.flatnonzero((self.Z > 1) & (i < self.n_protein))

    def mic(self, d):
        return d - self.box * np.round(d / self.box)

    @property
    def one_site(self):
        """True for heat-only and control runs, where every loss is one site."""
        return {c[0] for x in self.rows for c in x.get("channel", [])} <= {"heat", "none"}

    def losses(self):
        """Beam losses behind the events of the run, {medium: number}. In heat-only and control runs this is a plain count.
        An event run takes clusters of sites out of order, and distant ones may come much later than the loss they belong
        to. If it is unfinished, the number is therefore the share of the work done times all losses of the run."""
        f = self.file
        kind = np.where(np.asarray(f["loss_kind"]) == "ice", "ice", "protein")
        done = sorted({i for x in self.rows for i in x["done"]})
        if self.one_site or len(done) == len(kind):
            return dict(Counter(kind[done].tolist()))
        total = float(f["dose_total"]) if "dose_total" in f.files else float(f["loss_dose"].max())
        return {k: round(float(v * self.dose[-1] / total), 1) for k, v in Counter(kind.tolist()).items()}

    def moved(self):
        """Displacement of the water O atoms since the start, (round, atom, 3), without common drift."""
        u = self.pos[:, self.water_O].astype(float) - self.pos[0, self.water_O]
        return u - u.mean(1, keepdims=True)

    def species(self, k):
        _, nm = molecules(self.pos[k].astype(float), self.Z, self.box)
        c = Counter(NICE.get(x, x) for x in nm)
        c.pop("H2O", None)
        return c


def directions(n=1500, seed=0):
    d = np.random.default_rng(seed).normal(size=(n, 3))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def correlation(u, d, n=600):
    """Share of the field at resolution d (A) that single atoms keep after displacements u (..., atom, 3)."""
    k = 2 * np.pi / d * directions(n)
    return np.array([np.cos(x @ k.T).mean() for x in u.reshape(-1, *u.shape[-2:])]).reshape(u.shape[:-2])


def fade_rate(dose, kept):
    """Rate (per e/A^2) of exp(-rate * dose), with a free start value that takes up thermal motion."""
    return -np.polyfit(dose[1:], np.log(np.clip(kept[1:], 0.02, None)), 1)[0]


def superpose(x, ref):
    """x rotated and shifted onto ref."""
    a, b = x - x.mean(0), ref - ref.mean(0)
    U, _, V = np.linalg.svd(a.T @ b)
    return a @ U @ np.diag([1, 1, np.sign(np.linalg.det(U @ V))]) @ V + ref.mean(0)


def structure_factor_kept(x, ref, w, d):
    """Real part of the correlation of two structures' Fourier coefficients on the shell at resolution d (A)."""
    q = 2j * np.pi / d * directions()
    A, B = np.exp(q @ ref.T) @ w, np.exp(q @ x.T) @ w
    return float((A.conj() * B).real.sum() / (abs(A) ** 2).sum())
