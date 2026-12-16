"""Fit a pair correction for a free H atom among water molecules.

Usage: fit_h_atom.py so3lr-tauri-m 400

SO3LR attracts an H atom with its own label to water by up to 0.9 eV per contact, while the
interaction is known to be almost purely repulsive. The correction is the difference between a
target and SO3LR, written as a sum over pairs. The target is assumed: a repulsion A exp(-(r - r0) /
0.35 A) with 0.08 eV at 2.4 A from O and at 2.0 A from H of water, capped at 3 eV, without
attraction.
"""

import sys

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
from ase import Atoms

from emdamage.potentials.so3lr_labels import patch, set_labels
from emdamage.units import data_root

patch()
from so3lr import So3lrCalculator

model, n_cfg = sys.argv[1], int(sys.argv[2])
root = data_root()
b = np.load(root / "boxes" / "ice_50_s0.npz")
L, P = b["box"], b["pos"].reshape(-1, 3, 3)
rng = np.random.default_rng(0)
CEN, WID, RC = np.arange(0.9, 4.6, 0.4), 0.45, 5.0


def basis(r):
    r = np.asarray(r)[..., None]
    return np.exp(-0.5 * ((r - CEN) / WID) ** 2) * np.where(r < RC, (1 - (r / RC) ** 2) ** 2, 0)


def target(rO, rH):
    return (
        np.minimum(0.08 * np.exp(-(rO - 2.4) / 0.35), 3).sum()
        + np.minimum(0.08 * np.exp(-(rH - 2.0) / 0.35), 3).sum()
    )


calcs = {}


def energy(pos, with_h):
    n = len(pos)
    if n not in calcs:
        set_labels(*(([0] * (n - 1) + [1], [0, 0], [0, 1]) if with_h else ([0] * n, [0], [0])))
        calcs[n] = So3lrCalculator(model=model, lr_cutoff=100.0)
    a = Atoms(
        numbers=[8, 1, 1] * (n // 3) + [1] * (n % 3),
        positions=pos,
        info=dict(charge=0, multiplicity=2 if with_h else 1),
    )
    a.calc = calcs[n]
    return float(a.get_potential_energy())


M = 14
A, y, rows = [], [], []
e_far = None
k = 0
while k < n_cfg:
    m = P[rng.integers(len(P))]
    d = P - m[0]
    d -= L * np.round(d[:, :1] / L)
    c = d[np.argsort(np.linalg.norm(d[:, 0], axis=1))[:M]].reshape(-1, 3)
    x = rng.normal(size=3) * 1.6
    r = np.linalg.norm(c - x, axis=1)
    dmin = rng.uniform(0.85, 2.4)
    if abs(r.min() - dmin) > 0.1:
        continue
    if e_far is None or k % 1 == 0:
        e0 = energy(c, False)
        eH = energy(np.vstack([c, [60.0, 0, 0]]), True) - e0
    E = energy(np.vstack([c, x]), True) - e0 - eH
    if E > 12:
        continue
    rO, rH = r[::3], np.delete(r, np.arange(0, len(r), 3))
    A.append(np.concatenate([basis(rO).sum(0), basis(rH).sum(0)]))
    y.append(target(rO, rH) - E)
    rows.append((r.min(), E, target(rO, rH)))
    k += 1
A, y, rows = np.array(A), np.array(y), np.array(rows)
tr = np.arange(len(y)) % 5 > 0
lam = 0.3
c = np.linalg.solve(A[tr].T @ A[tr] + lam * np.eye(A.shape[1]), A[tr].T @ y[tr])
res = A @ c - y
for lo, hi in ((0.8, 1.2), (1.2, 1.6), (1.6, 2.0), (2.0, 2.5)):
    s = (rows[:, 0] >= lo) & (rows[:, 0] < hi)
    print(
        f"nearest atom {lo}-{hi} A: SO3LR {rows[s, 1].mean():+.2f}, target {rows[s, 2].mean():+.2f}, corrected error rms "
        f"train {np.sqrt((res[s & tr] ** 2).mean()):.2f} test {np.sqrt((res[s & ~tr] ** 2).mean()):.2f} eV ({s.sum()})"
    )
print("O", np.round(c[: len(CEN)], 4).tolist())
print("H", np.round(c[len(CEN) :], 4).tolist())
np.savez(
    root / "models" / f"h_atom_{model[-1]}.npz",
    cO=c[: len(CEN)],
    cH=c[len(CEN) :],
    centers=CEN,
    width=WID,
    rc=RC,
)
