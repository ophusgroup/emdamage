"""Flexible SPC/Fw water in PyTorch (Wu, Tepper, and Voth, J. Chem. Phys. 124, 024503 (2006)).

We only use it to prepare amorphous ice and starting structures, since it cannot break bonds. The
electrostatic interaction is the damped shifted force of Fennell and Gezelter (2006).
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import torch
from numpy.typing import NDArray

from ..units import ACC, COUL, KB

KCAL = 0.0433641153  # eV


def pairs_bruteforce(
    pos: torch.Tensor, box: torch.Tensor, cutoff: float, chunk: int = 2048
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """All directed pairs of atoms closer than a cutoff.

    The cost grows with the square of the number of atoms, which is acceptable on a GPU below about
    20,000 atoms.

    Returns
    -------
    i, j, S : torch.Tensor
        Indices of the atoms, and integer shifts such that r_ij = pos[j] - pos[i] + S * box.
    """
    n = pos.shape[0]
    c2 = cutoff * cutoff
    ii, jj, ss = [], [], []
    for a in range(0, n, chunk):
        d = pos[None, :, :] - pos[a : a + chunk, None, :]
        s = -torch.round(d / box)
        d = d + s * box
        m = (d * d).sum(-1) < c2
        i, j = torch.nonzero(m, as_tuple=True)
        keep = (i + a) != j
        i, j = i[keep], j[keep]
        ii.append(i + a)
        jj.append(j)
        ss.append(s[i, j])
    return torch.cat(ii), torch.cat(jj), torch.cat(ss)


def pairs_cells(
    pos: torch.Tensor, box: torch.Tensor, cutoff: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The same pairs as `pairs_bruteforce`, found with a grid of cells at least `cutoff` wide.

    The cost grows with the number of atoms. Boxes with less than three cells along an axis use the
    other function.
    """
    m = torch.floor(box / cutoff).long()
    if int(m.min()) < 3:
        return pairs_bruteforce(pos, box, cutoff)
    n = pos.shape[0]
    x = torch.remainder(pos / box, 1.0)
    c = torch.minimum((x * m).long(), m - 1)
    flat = (c[:, 0] * m[1] + c[:, 1]) * m[2] + c[:, 2]
    count = torch.bincount(flat, minlength=int(m.prod()))
    order = torch.argsort(flat)
    start = torch.cumsum(count, 0) - count
    slot = torch.arange(n, device=pos.device) - start[flat[order]]
    table = torch.full((len(count), int(count.max())), -1, device=pos.device)
    table[flat[order], slot] = order  # atoms of each cell, filled up with -1
    cell = torch.arange(len(count), device=pos.device)
    grid = torch.stack([cell // (m[1] * m[2]), cell // m[2] % m[1], cell % m[2]], 1)
    out = []
    for shift in itertools.product((-1, 0, 1), repeat=3):
        q = torch.remainder(grid + torch.tensor(shift, device=pos.device), m)
        a = table[:, :, None]
        b = table[(q[:, 0] * m[1] + q[:, 1]) * m[2] + q[:, 2]][:, None, :]
        d = pos[b] - pos[a]
        d = d - box * torch.round(d / box)
        near = ((d * d).sum(-1) < cutoff**2) & (a >= 0) & (b >= 0) & (a != b)
        k, u, v = torch.nonzero(near, as_tuple=True)
        out.append(torch.stack([a[k, u, 0], b[k, 0, v]]))
    i, j = torch.cat(out, 1)
    return i, j, -torch.round((pos[j] - pos[i]) / box)


class SPCFw:
    """Energy and forces of SPC/Fw water, for atoms ordered O, H, H per molecule.

    Parameters
    ----------
    n_mol : int
        Number of molecules.
    box : array_like
        Box lengths, (3,), A.
    device : str, default "mps"
        PyTorch device.
    cutoff : float, default 9.0
        Cutoff of the pair forces, A.
    alpha : float, default 0.2
        Damping of the electrostatic force, 1/A.
    skin : float, default 1.0
        Extra distance of the neighbor list, A.
    """

    def __init__(self, n_mol, box, device="mps", cutoff=9.0, alpha=0.2, skin=1.0):
        self.dev, self.n = device, 3 * n_mol
        self.box = torch.as_tensor(np.asarray(box), dtype=torch.float32, device=device)
        self.cut, self.alpha, self.skin = min(cutoff, 0.5 * float(min(box)) - 0.01), alpha, skin
        self.q = torch.tensor([-0.82, 0.41, 0.41], device=device).repeat(n_mol)
        self.ref = None

    def _pairs(self, pos):
        """Update the neighbor list if an atom moved more than half of the skin."""
        if self.ref is None or ((pos - self.ref).norm(dim=1).max() > 0.5 * self.skin):
            i, j, S = pairs_cells(
                pos, self.box, min(self.cut + self.skin, 0.5 * float(self.box.min()))
            )
            k = (i < j) & (i // 3 != j // 3)
            self.i, self.j, self.S, self.ref = i[k], j[k], S[k] * self.box, pos.clone()

    def energy_forces(self, pos: NDArray) -> tuple[float, NDArray]:
        """Energy in eV and forces in eV/A, with numpy arrays in and out."""
        F, e = self.forces(torch.as_tensor(np.asarray(pos), dtype=self.box.dtype, device=self.dev))
        return float(e), F.double().cpu().numpy()

    def forces(self, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forces in eV/A and energy in eV."""
        self._pairs(pos)
        F = torch.zeros_like(pos)
        d = pos[self.j] - pos[self.i] + self.S
        r2 = (d * d).sum(1)
        k = r2 < self.cut**2
        i, j, d, r2 = self.i[k], self.j[k], d[k], r2[k]
        r = r2.sqrt()
        a, rc = self.alpha, self.cut
        qq = COUL * self.q[i] * self.q[j]
        g = lambda x: (
            torch.erfc(a * x) / x**2 + 2 * a / math.sqrt(math.pi) * torch.exp(-((a * x) ** 2)) / x
        )  # noqa: E731
        gc = (
            math.erfc(a * rc) / rc**2
            + 2 * a / math.sqrt(math.pi) * math.exp(-((a * rc) ** 2)) / rc
        )
        f = qq * (g(r) - gc) / r
        e = qq * (torch.erfc(a * r) / r - math.erfc(a * rc) / rc + gc * (r - rc))
        oo = (i % 3 == 0) & (j % 3 == 0)
        s6 = (3.165492**2 / r2.clamp_min(1.0)) ** 3
        eps = 0.1554253 * KCAL
        f = f + oo * 24 * eps * (2 * s6 * s6 - s6) / r2
        e = e.sum() + (oo * 4 * eps * (s6 * s6 - s6)).sum()
        fv = f[:, None] * d
        F.index_add_(0, j, fv)
        F.index_add_(0, i, -fv)
        m = pos.view(-1, 3, 3)
        b1, b2 = m[:, 1] - m[:, 0], m[:, 2] - m[:, 0]
        r1, r2_ = b1.norm(dim=1, keepdim=True), b2.norm(dim=1, keepdim=True)
        kb, r0, ka, t0 = 1059.162 * KCAL, 1.012, 75.90 * KCAL, math.radians(113.24)
        f1 = -kb * (r1 - r0) * b1 / r1
        f2 = -kb * (r2_ - r0) * b2 / r2_
        c = ((b1 * b2).sum(1, keepdim=True) / (r1 * r2_)).clamp(-0.99999, 0.99999)
        th = torch.arccos(c)
        pref = ka * (th - t0) / torch.sqrt(1 - c * c)
        f1 = f1 + pref * (b2 / (r1 * r2_) - c * b1 / r1**2)
        f2 = f2 + pref * (b1 / (r1 * r2_) - c * b2 / r2_**2)
        Fm = F.view(-1, 3, 3)
        Fm[:, 1] += f1
        Fm[:, 2] += f2
        Fm[:, 0] -= f1 + f2
        e = (
            e
            + 0.5 * kb * ((r1 - r0) ** 2 + (r2_ - r0) ** 2).sum()
            + 0.5 * ka * ((th - t0) ** 2).sum()
        )
        return F, e


def run_langevin(
    pot: SPCFw,
    pos: torch.Tensor,
    temps: NDArray,
    dt: float = 1.0,
    gamma: float = 0.01,
    vel: torch.Tensor | None = None,
    seed: int = 0,
    every: int = 0,
    log: int | None = None,
    fmax: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor, list[NDArray]]:
    """Langevin dynamics with the BAOAB splitting and one target temperature per step.

    Parameters
    ----------
    pot : SPCFw
        The potential.
    pos : torch.Tensor
        Starting positions, (N, 3), A.
    temps : NDArray
        Temperature of the bath at each step, K.
    dt : float, default 1.0
        Time step, fs.
    gamma : float, default 0.01
        Friction, 1/fs.
    vel : torch.Tensor, optional
        Starting velocities, A/fs. They are zero if not given.
    seed : int, default 0
        Seed of the thermal noise.
    every : int, default 0
        Steps between stored frames. Zero stores none.
    log : int, optional
        Steps between printed lines.
    fmax : float, default 10.0
        Largest force component, eV/A. It removes clashes gently.

    Returns
    -------
    pos, vel, frames
        Final positions and velocities, and the stored frames.
    """
    dev = pos.device
    torch.manual_seed(seed)
    mass = torch.tensor([15.999, 1.008, 1.008], device=dev).repeat(len(pos) // 3)[:, None]
    vel = torch.zeros_like(pos) if vel is None else vel
    F, e = pot.forces(pos)
    c1 = math.exp(-gamma * dt)
    frames = []
    for s, T in enumerate(temps):
        F = F.clamp(-fmax, fmax)
        vel = vel + 0.5 * dt * ACC * F / mass
        pos = pos + 0.5 * dt * vel
        vel = c1 * vel + torch.sqrt((1 - c1 * c1) * KB * float(T) * ACC / mass) * torch.randn_like(
            vel
        )
        pos = pos + 0.5 * dt * vel
        F, e = pot.forces(pos)
        vel = vel + 0.5 * dt * ACC * F.clamp(-fmax, fmax) / mass
        if every and s % every == 0:
            frames.append(pos.cpu().numpy().copy())
        if log and s % log == 0:
            Tk = float((mass * vel**2).sum() / ACC / (3 * len(pos) * KB))
            print(
                f"step {s} target {T:.0f} K, T {Tk:.0f} K, E/mol {float(e) / (len(pos) // 3):.3f} eV",
                flush=True,
            )
    return pos, vel, frames
