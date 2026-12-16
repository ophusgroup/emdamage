"""Images of simulation boxes: projected potential, multislice, lens aberrations and shot noise.

The box is periodic along x and y, and so is the wave. Detail of size d is spread sideways by about
wavelength * defocus / d, and wraps around when that is larger than the box.

Signs: free space over a distance D multiplies the wave by exp(-i pi lambda q^2 D). The lens multiplies
it by A(q) exp(-i chi(q)), with the aberration function chi of `Optics.chi`. Defocus > 0 is underfocus,
so atoms look dark at low resolution, as usual in cryo-EM. Defocus is counted from the middle of the box.

Solvent: `exit_wave(..., solvent="atoms")` uses every atom. With "none" only the solute's atoms are
there, in vacuum. With "smooth" the solute sits in a solvent of constant mean potential without
structure: every solute atom then also removes the solvent that it displaces.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from .kirkland import scattering_factor
from .units import A0, COUL, ICE_DENSITY, MASS, water_per_A3

MC2, HC = 510998.95, 12398.419843      # eV, eV A
# Bonds move valence electrons and lower the potential at low q. (delta, q_b) in f(q) (1 - delta exp(-(q/q_b)^2)).
# delta brings isolated atoms to the measured mean inner potential of liquid water, 4.48 V. q_b is a model. Protein
# atoms get the same factor (assumed).
BONDING = {z: (0.079, 0.42) for z in (1, 6, 7, 8, 15, 16)}
VOLUME_PER_DALTON = 0.73 / 0.602214    # A^3, from 0.73 cm^3/g, a standard value for protein
DISPLACED_RMS = 1.2                    # A, width of the solvent volume that one atom displaces (assumed)


def wavelength(energy_ev):
    return HC / math.sqrt(energy_ev * (2 * MC2 + energy_ev))


def interaction_parameter(energy_ev):
    """sigma in rad / (V A): phase = sigma * projected potential."""
    return 2 * math.pi / (wavelength(energy_ev) * energy_ev) * (MC2 + energy_ev) / (2 * MC2 + energy_ev)


def atom_potential_ft(Z, q, bonding=BONDING):
    """2D Fourier transform of the projected potential of one atom, V A^3."""
    d, qb = bonding.get(int(Z), (0.0, 1.0))
    return 2 * math.pi * A0 * COUL * scattering_factor(Z, q) * (1 - d * np.exp(-(np.asarray(q, float) / qb) ** 2))


def mean_water_potential(density=ICE_DENSITY, bonding=BONDING):
    """Mean inner potential of ice or water (V)."""
    z = np.zeros(1)
    return float((atom_potential_ft(8, z, bonding) + 2 * atom_potential_ft(1, z, bonding))[0] * water_per_A3(density))


@dataclass
class Optics:
    """Lens and detector side of the microscope.

    aberrations: coefficients C[n, m] in A, with angles in rad for m > 0, in the form {"C12": 50.0, "phi12": 0.3}.
    Known: C10 (= minus defocus), C12, C21, C23, C30 (= Cs), C32, C34, C50. They are added to defocus_A and Cs_A.
    """
    energy_ev: float = 300e3
    defocus_A: float = 20000.0
    Cs_A: float = 2.7e7
    aperture_mrad: float = 10.0
    focal_spread_A: float = 0.0            # rms
    illumination_mrad: float = 0.0         # 1/e semi-angle
    aberrations: dict = field(default_factory=dict)

    ORDERS = {"C10": (1, 0), "C12": (1, 2), "C21": (2, 1), "C23": (2, 3), "C30": (3, 0), "C32": (3, 2), "C34": (3, 4), "C50": (5, 0)}

    def chi(self, qx, qy):
        """Aberration function in rad: 2 pi / lambda * sum C_nm alpha^(n+1) / (n+1) cos(m (phi - phi_nm))."""
        lam = wavelength(self.energy_ev)
        al, ph = lam * np.hypot(qx, qy), np.arctan2(qy, qx)
        c = dict(self.aberrations)
        c["C10"] = c.get("C10", 0.0) - self.defocus_A
        c["C30"] = c.get("C30", 0.0) + self.Cs_A
        out = np.zeros(np.broadcast(qx, qy).shape)
        for k, v in c.items():
            if k.startswith("phi"):
                continue
            n, m = self.ORDERS[k]
            out += v * al ** (n + 1) / (n + 1) * (np.cos(m * (ph - c.get("phi" + k[1:], 0.0))) if m else 1.0)
        return 2 * math.pi / lam * out

    def envelope(self, q):
        """Damping by focal spread and by the angular spread of the illumination (round lens terms only)."""
        lam = wavelength(self.energy_ev)
        e = np.exp(-0.5 * (math.pi * lam * self.focal_spread_A) ** 2 * q ** 4)
        slope = 2 * math.pi * lam * q * (self.Cs_A * lam ** 2 * q ** 2 - self.defocus_A)
        return e * np.exp(-(self.illumination_mrad * 1e-3 / (2 * lam)) ** 2 * slope ** 2)

    def aperture(self, q, soft):
        return np.clip(0.5 - (q - self.aperture_mrad * 1e-3 / wavelength(self.energy_ev)) / max(soft, 1e-12), 0, 1)

    def transfer(self, qx, qy, soft=0.0):
        """Complex factor of the wave at each spatial frequency."""
        q = np.hypot(qx, qy)
        return self.aperture(q, soft) * self.envelope(q) * np.exp(-1j * self.chi(qx, qy))

    def ctf(self, q):
        """Contrast transfer of a weak phase object, sin(chi) times the envelope, along the x direction."""
        q = np.asarray(q, float)
        return self.aperture(q, 0.0) * self.envelope(q) * np.sin(self.chi(q, np.zeros_like(q)))


def propagator(q, distance, energy_ev):
    return np.exp(-1j * math.pi * wavelength(energy_ev) * q ** 2 * distance)


def _bspline(u):
    """Cubic B-spline weights at the nodes -1, 0, 1, 2 for a fraction u."""
    return torch.stack([(1 - u) ** 3 / 6, (3 * u ** 3 - 6 * u ** 2 + 4) / 6, (-3 * u ** 3 + 3 * u ** 2 + 3 * u + 1) / 6, u ** 3 / 6], -1)


class Imager:
    """box: (Lx, Ly, Lz) in A. n: pixels along x, or (nx, ny). slice_A: thickness of one multislice step."""

    def __init__(self, box, n=256, slice_A=3.0, optics=None, device="cpu", species=(1, 6, 7, 8, 16), bonding=BONDING, eps=3.1):
        self.box = np.asarray(box, float)
        nx, ny = (n, 2 * round(n * self.box[1] / self.box[0] / 2)) if np.isscalar(n) else n
        self.shape, self.device, self.eps = (int(nx), int(ny)), device, eps
        self.dx = self.box[:2] / self.shape
        self.opt = optics or Optics()
        self.ns = max(1, int(round(self.box[2] / slice_A)))
        self.dz = self.box[2] / self.ns
        self.sigma = interaction_parameter(self.opt.energy_ev)
        qx, qy = np.fft.fftfreq(nx, self.dx[0]), np.fft.fftfreq(ny, self.dx[1])
        self.qx, self.qy = np.meshgrid(qx, qy, indexing="ij")
        self.q = np.hypot(self.qx, self.qy)
        half = np.s_[:, :ny // 2 + 1]
        self.qh, self.qxh, self.qyh = self.q[half], self.qx[half], np.abs(self.qy[half])
        # keep 2/3 of the band, so that products of two band-limited functions do not fold back
        cut, t = 1 / (3 * self.dx.max()), 0.01 / self.dx.max()
        aa = np.where(self.q > cut, 0, np.where(self.q > cut - t, 0.5 * (1 + np.cos(np.pi * (self.q - cut + t) / t)), 1.0))
        self.aa = self._t(aa, torch.float32)
        self.prop = self._t(propagator(self.q, self.dz, self.opt.energy_ev) * aa, torch.complex64)
        # atoms are spread onto the grid with a cubic B-spline, whose transform is divided out here
        W = (np.sinc(self.qxh * self.dx[0]) * np.sinc(self.qyh * self.dx[1])) ** 4
        self.species = np.array(sorted(species))
        norm = aa[half] / (W * self.dx.prod())
        V0 = mean_water_potential(bonding=bonding)
        hole = np.exp(-2 * (np.pi * DISPLACED_RMS * self.qh) ** 2) * V0 * VOLUME_PER_DALTON
        ker = np.stack([atom_potential_ft(z, self.qh, bonding) for z in self.species])
        self.kernel = self._t(ker * norm, torch.float32)
        self.kernel_smooth = self._t((ker - np.array([MASS.get(int(z), 0.0) for z in self.species])[:, None, None] * hole) * norm, torch.float32)

    def _t(self, a, dtype):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=self.device)

    def potential_ft(self, xy, Z, smooth=False):
        """Half-plane transform of the projected potential (V A) of some atoms."""
        nx, ny = self.shape
        if len(Z) == 0:
            return torch.zeros((nx, ny // 2 + 1), dtype=torch.complex64, device=self.device)
        k = np.searchsorted(self.species, Z)
        if (k >= len(self.species)).any() or (self.species[k] != Z).any():
            raise ValueError(f"elements {sorted(set(np.asarray(Z).tolist()) - set(self.species.tolist()))} are not in species")
        u = self._t(np.mod(np.asarray(xy, float), self.box[:2]) / self.dx, torch.float32)
        i = torch.floor(u)
        w = _bspline(u - i)
        off = torch.arange(-1, 3, device=self.device)
        ix = torch.remainder(i[:, 0:1].long() + off, nx)
        iy = torch.remainder(i[:, 1:2].long() + off, ny)
        flat = self._t(k, torch.int64)[:, None, None] * (nx * ny) + ix[:, :, None] * ny + iy[:, None, :]
        g = torch.zeros(len(self.species) * nx * ny, dtype=torch.float32, device=self.device)
        g.index_add_(0, flat.reshape(-1), (w[:, 0, :, None] * w[:, 1, None, :]).reshape(-1))
        return (torch.fft.rfft2(g.view(-1, nx, ny)) * (self.kernel_smooth if smooth else self.kernel)).sum(0)

    def charge_potential_ft(self, charges):
        """Projected Coulomb potential (V A) of point charges [x, y, z, q] in a dielectric, smoothed over 1 A,
        without its mean: the box is taken as neutral on average."""
        c = np.asarray(charges, float).reshape(-1, 4)
        with np.errstate(divide="ignore"):
            v = 4 * np.pi * COUL / self.eps / (2 * np.pi * self.qh) ** 2 * np.exp(-2 * (np.pi * self.qh) ** 2)
        v[0, 0] = 0
        qy = self.qy[:, :self.qh.shape[1]].copy()
        qy[:, -1] = np.abs(qy[:, -1])
        s = sum(q * np.exp(-2j * np.pi * (self.qxh * x + qy * y)) for x, y, _, q in c)
        return self._t(v * s / self.dx.prod(), torch.complex64)

    def projected(self, pos, Z, blur=0.0, smooth=False):
        """Projected potential (V A) of some atoms, blurred by `blur` A rms, as an array [x, y]."""
        f = self.potential_ft(pos[:, :2], Z, smooth) * self._t(np.exp(-2 * (np.pi * blur * self.qh) ** 2), torch.float32)
        return torch.fft.irfft2(f, s=self.shape).cpu().numpy()

    def exit_wave(self, pos, Z, charges=None, solvent="atoms", solute=None):
        """Multislice through the whole box. solute: mask of the atoms kept when solvent is "none" or "smooth"."""
        pos, Z = np.asarray(pos, float), np.asarray(Z)
        if solvent not in ("atoms", "none", "smooth"):
            raise ValueError(solvent)
        if solvent != "atoms":
            if solute is None:
                raise ValueError("solute mask needed")
            pos, Z = pos[solute], Z[solute]
        s = np.minimum((np.mod(pos[:, 2], self.box[2]) / self.dz).astype(int), self.ns - 1)
        extra = self.charge_potential_ft(charges) / self.ns if charges is not None and len(charges) else 0.0
        psi = torch.ones(self.shape, dtype=torch.complex64, device=self.device)
        for k in range(self.ns):
            m = s == k
            ph = torch.fft.irfft2(self.potential_ft(pos[m, :2], Z[m], solvent == "smooth") + extra, s=self.shape) * self.sigma
            t = torch.fft.ifft2(torch.fft.fft2(torch.polar(torch.ones_like(ph), ph)) * self.aa)
            psi = torch.fft.ifft2(torch.fft.fft2(psi * t) * self.prop)
        return psi

    def image(self, psi, optics=None):
        """Intensity [x, y] in units of the incident beam."""
        o = optics or self.opt
        H = o.transfer(self.qx, self.qy, 1 / self.box[:2].min()) * propagator(self.q, -self.box[2] / 2, o.energy_ev)
        return (torch.fft.ifft2(torch.fft.fft2(psi) * self._t(H, torch.complex64)).abs() ** 2).cpu().numpy()


class WideField:
    """Images of one cell inside a field `times` as wide, filled with ice around it. At 2 um defocus, 3 A detail moves sideways
    by more than 100 A. In a small periodic cell it wraps around and draws a false grid. Here it leaves the cell, and the
    ice around sends in its own. ice: dict with pos (O, H, H per molecule), box. It stands still."""

    def __init__(self, box, ice, pixel_A=0.33, times=3, slice_A=3.0, optics=None, device="cpu"):
        self.cell = np.asarray(box, float)
        self.big = self.cell * [times, times, 1]
        n = int(round(self.cell[0] / pixel_A / 2)) * 2
        self.n, self.times, self.at = n, times, times // 2
        self.crop = np.s_[self.at * n:(self.at + 1) * n, self.at * n:(self.at + 1) * n]
        self.im = Imager(self.big, n=times * n, slice_A=slice_A, optics=optics, device=device)
        self.q = self.im.q
        B = np.asarray(ice["box"], float)
        m = np.asarray(ice["pos"], float).reshape(-1, 3, 3)
        m = m - B * np.floor(m[:, :1] / B)
        k = np.ceil(self.big / B).astype(int)
        m = np.concatenate([m + B * [a, b, c] for a in range(k[0]) for b in range(k[1]) for c in range(k[2])])
        lo, hi = self.cell[:2] * self.at, self.cell[:2] * (self.at + 1)
        m = m[(m[:, 0] < self.big).all(1) & ~((m[:, 0, :2] > lo) & (m[:, 0, :2] < hi)).all(1)]
        self.pos, self.Z = m.reshape(-1, 3), np.tile([8, 1, 1], len(m))

    def image(self, pos, Z, charges=None):
        """Noise-free image of the whole field. pos inside the cell."""
        shift = np.append(self.cell[:2] * self.at, 0.0)
        p = np.mod(np.asarray(pos, float), self.cell) + shift
        q = None
        if charges is not None and len(charges):
            q = np.array(charges, float)
            q[:, :3] = np.mod(q[:, :3], self.cell) + shift
        return self.im.image(self.im.exit_wave(np.concatenate([p, self.pos]), np.concatenate([Z, self.Z]), q)).astype(np.float32)

    def low_pass(self, a, res):
        """Gaussian filter with half amplitude at the resolution `res` (A)."""
        return np.fft.ifft2(np.fft.fft2(a) * np.exp(-np.log(2) * (self.q * res) ** 2)).real

    def correct(self, image, eps=0.1):
        """Projected potential (V A) from an image relative to its mean, by a Wiener filter with the known CTF."""
        x = np.sin(self.im.opt.chi(self.im.qx, self.im.qy)) * self.im.opt.envelope(self.q)
        return np.fft.ifft2(np.fft.fft2(image / image.mean() - 1) * 2 * x / (4 * x * x + eps)).real / self.im.sigma


def bin_image(a, k):
    n = a.shape[0] // k, a.shape[1] // k
    return a[:n[0] * k, :n[1] * k].reshape(n[0], k, n[1], k).mean((1, 3))


def shot_noise(rng, image, dose, pixel_area):
    """Counted electrons per pixel for `dose` e/A^2 and pixels of `pixel_area` A^2."""
    return rng.poisson(np.clip(image, 0, None) * dose * pixel_area)
