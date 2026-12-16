"""Flexible SPC/Fw water (Wu, Tepper and Voth, J. Chem. Phys. 124, 024503 (2006)) in torch.

Used only to prepare amorphous ice and starting structures. It cannot break bonds.
Electrostatics: damped shifted force (Fennell and Gezelter 2006), cutoff 9 A, alpha 0.2 /A.
Units: Angstrom, eV, fs, atomic mass units.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from ..units import ACC, COUL, KB

KCAL = 0.0433641153           # eV


def pairs_bruteforce(pos: torch.Tensor, box: torch.Tensor, cutoff: float, chunk: int = 2048):
    """Directed pairs (i, j) closer than cutoff, with integer shifts S so that
    r_ij = pos[j] - pos[i] + S * box. Cost N^2, fine on a GPU below about 20,000 atoms."""
    n = pos.shape[0]
    c2 = cutoff * cutoff
    ii, jj, ss = [], [], []
    for a in range(0, n, chunk):
        d = pos[None, :, :] - pos[a:a + chunk, None, :]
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


class SPCFw:
    """Atoms ordered O, H, H per molecule. boxes: one orthorhombic box."""

    def __init__(self, n_mol, box, device="mps", cutoff=9.0, alpha=0.2, skin=1.0):
        self.dev, self.n = device, 3 * n_mol
        self.box = torch.as_tensor(np.asarray(box), dtype=torch.float32, device=device)
        self.cut, self.alpha, self.skin = min(cutoff, 0.5 * float(min(box)) - 0.01), alpha, skin
        self.q = torch.tensor([-0.82, 0.41, 0.41], device=device).repeat(n_mol)
        self.ref = None

    def _pairs(self, pos):
        if self.ref is None or ((pos - self.ref).norm(dim=1).max() > 0.5 * self.skin):
            i, j, S = pairs_bruteforce(pos, self.box, min(self.cut + self.skin, 0.5 * float(self.box.min())))
            k = (i < j) & (i // 3 != j // 3)
            self.i, self.j, self.S, self.ref = i[k], j[k], S[k] * self.box, pos.clone()

    def energy_forces(self, pos):
        """numpy in and out, for potentials.base.Verlet."""
        F, e = self.forces(torch.as_tensor(np.asarray(pos), dtype=self.box.dtype, device=self.dev))
        return float(e), F.double().cpu().numpy()

    def forces(self, pos):
        self._pairs(pos)
        F = torch.zeros_like(pos)
        d = pos[self.j] - pos[self.i] + self.S
        r2 = (d * d).sum(1)
        k = r2 < self.cut ** 2
        i, j, d, r2 = self.i[k], self.j[k], d[k], r2[k]
        r = r2.sqrt()
        a, rc = self.alpha, self.cut
        qq = COUL * self.q[i] * self.q[j]
        g = lambda x: torch.erfc(a * x) / x ** 2 + 2 * a / math.sqrt(math.pi) * torch.exp(-(a * x) ** 2) / x  # noqa: E731
        gc = math.erfc(a * rc) / rc ** 2 + 2 * a / math.sqrt(math.pi) * math.exp(-(a * rc) ** 2) / rc
        f = qq * (g(r) - gc) / r
        e = qq * (torch.erfc(a * r) / r - math.erfc(a * rc) / rc + gc * (r - rc))
        oo = (i % 3 == 0) & (j % 3 == 0)
        s6 = (3.165492 ** 2 / r2.clamp_min(1.0)) ** 3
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
        f1 = f1 + pref * (b2 / (r1 * r2_) - c * b1 / r1 ** 2)
        f2 = f2 + pref * (b1 / (r1 * r2_) - c * b2 / r2_ ** 2)
        Fm = F.view(-1, 3, 3)
        Fm[:, 1] += f1
        Fm[:, 2] += f2
        Fm[:, 0] -= f1 + f2
        e = e + 0.5 * kb * ((r1 - r0) ** 2 + (r2_ - r0) ** 2).sum() + 0.5 * ka * ((th - t0) ** 2).sum()
        return F, e


def run_langevin(pot, pos, temps, dt=1.0, gamma=0.01, vel=None, seed=0, every=0, log=None, fmax=10.0):
    """BAOAB Langevin with one target temperature per step (array temps). Returns pos, vel, frames."""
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
        vel = c1 * vel + torch.sqrt((1 - c1 * c1) * KB * float(T) * ACC / mass) * torch.randn_like(vel)
        pos = pos + 0.5 * dt * vel
        F, e = pot.forces(pos)
        vel = vel + 0.5 * dt * ACC * F.clamp(-fmax, fmax) / mass
        if every and s % every == 0:
            frames.append(pos.cpu().numpy().copy())
        if log and s % log == 0:
            Tk = float((mass * vel ** 2).sum() / ACC / (3 * len(pos) * KB))
            print(f"step {s} target {T:.0f} K, T {Tk:.0f} K, E/mol {float(e) / (len(pos) // 3):.3f} eV", flush=True)
    return pos, vel, frames
