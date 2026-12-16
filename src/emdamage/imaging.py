"""
HRTEM images of a simulation box: projected potential, multislice, lens aberrations, and shot
noise.

The box is periodic along x and y, and therefore so is the wave. Detail of size d moves sideways by
about wavelength * defocus / d, and wraps around if this distance is larger than the box. Use
`WideField` for small boxes at large defocus.

Sign convention: free space over a distance D multiplies the wave by exp(-i pi lambda q^2 D). The
lens multiplies it by A(q) exp(-i chi(q)), with the aberration function `Optics.chi`. Positive
defocus is underfocus, for which atoms look dark at low resolution, as is usual in cryo-EM. Defocus
is measured from the middle of the box.

The solvent can be drawn in different ways. With "atoms" every atom scatters. With "none" only the
atoms of the solute are present, in vacuum. With "smooth" the solute sits in a solvent of constant
mean potential, and each of its atoms also removes the solvent that it displaces.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import torch
from numpy.typing import NDArray

from .kirkland import scattering_factor
from .units import A0, COUL, ICE_DENSITY, MASS, MC2, water_per_A3

HC = 12398.419843  # eV A
# Bonds move valence electrons and lower the potential at low q. (delta, q_b) in f(q) (1 - delta exp(-(q/q_b)^2)).
# delta brings isolated atoms to the measured mean inner potential of liquid water, 4.48 V. q_b is a model. Protein
# atoms get the same factor (assumed).
BONDING = {z: (0.079, 0.42) for z in (1, 6, 7, 8, 15, 16)}
VOLUME_PER_DALTON = 0.73 / 0.602214  # A^3, from 0.73 cm^3/g, a standard value for protein
DISPLACED_RMS = 1.2  # A, width of the solvent volume that one atom displaces (assumed)


def wavelength(energy_ev: float) -> float:
    """Relativistic electron wavelength, A."""
    return HC / math.sqrt(energy_ev * (2 * MC2 + energy_ev))


def interaction_parameter(energy_ev: float) -> float:
    """
    Interaction parameter sigma, rad / (V A). The phase shift is sigma times the projected
    potential.
    """
    return (
        2
        * math.pi
        / (wavelength(energy_ev) * energy_ev)
        * (MC2 + energy_ev)
        / (2 * MC2 + energy_ev)
    )


def atom_potential_ft(
    Z: int, q: NDArray, bonding: dict[int, tuple[float, float]] = BONDING
) -> NDArray:
    """Two-dimensional Fourier transform of the projected potential of one atom, V A^3.

    Parameters
    ----------
    Z : int
        Atomic number.
    q : NDArray
        Spatial frequency, 1/A.
    bonding : dict
        Reduction of the potential at low spatial frequency by chemical bonds, as {Z: (delta, q_b)}
        in the factor 1 - delta exp(-(q / q_b)^2). The default matches the measured mean inner
        potential of water.
    """
    d, qb = bonding.get(int(Z), (0.0, 1.0))
    return (
        2
        * math.pi
        * A0
        * COUL
        * scattering_factor(Z, q)
        * (1 - d * np.exp(-((np.asarray(q, float) / qb) ** 2)))
    )


def mean_water_potential(
    density: float = ICE_DENSITY, bonding: dict[int, tuple[float, float]] = BONDING
) -> float:
    """Mean inner potential of ice or water at a density in g/cm^3, V."""
    z = np.zeros(1)
    return float(
        (atom_potential_ft(8, z, bonding) + 2 * atom_potential_ft(1, z, bonding))[0]
        * water_per_A3(density)
    )


@dataclass
class Optics:
    """Lens and illumination of the microscope.

    Parameters
    ----------
    energy_ev : float, default 300e3
        Beam energy, eV.
    defocus_A : float, default 20000.0
        Defocus, A. Positive values are underfocus.
    Cs_A : float, default 2.7e7
        Spherical aberration, A.
    aperture_mrad : float, default 10.0
        Semi-angle of the objective aperture, mrad.
    focal_spread_A : float, default 0.0
        Rms focal spread, A.
    illumination_mrad : float, default 0.0
        Semi-angle of the illumination at 1/e, mrad.
    aberrations : dict
        Further coefficients in A, with angles in rad, for example {"C12": 50.0, "phi12": 0.3}. The
        known names are C10, C12, C21, C23, C30, C32, C34, and C50. C10 and C30 add to the defocus
        and to Cs.
    """

    energy_ev: float = 300e3
    defocus_A: float = 20000.0
    Cs_A: float = 2.7e7
    aperture_mrad: float = 10.0
    focal_spread_A: float = 0.0  # rms
    illumination_mrad: float = 0.0  # 1/e semi-angle
    aberrations: dict = field(default_factory=dict)

    ORDERS = {
        "C10": (1, 0),
        "C12": (1, 2),
        "C21": (2, 1),
        "C23": (2, 3),
        "C30": (3, 0),
        "C32": (3, 2),
        "C34": (3, 4),
        "C50": (5, 0),
    }

    def chi(self, qx: NDArray, qy: NDArray) -> NDArray:
        """Aberration function, rad.

        This is 2 pi / lambda times the sum of C_nm alpha^(n+1) / (n+1) cos(m (phi - phi_nm)),
        where alpha is the scattering angle and phi is the azimuth.
        """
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
            out += (
                v
                * al ** (n + 1)
                / (n + 1)
                * (np.cos(m * (ph - c.get("phi" + k[1:], 0.0))) if m else 1.0)
            )
        return 2 * math.pi / lam * out

    def envelope(self, q: NDArray) -> NDArray:
        """
        Damping by focal spread and illumination angle, calculated for the round aberrations only.
        """
        lam = wavelength(self.energy_ev)
        e = np.exp(-0.5 * (math.pi * lam * self.focal_spread_A) ** 2 * q**4)
        slope = 2 * math.pi * lam * q * (self.Cs_A * lam**2 * q**2 - self.defocus_A)
        return e * np.exp(-((self.illumination_mrad * 1e-3 / (2 * lam)) ** 2) * slope**2)

    def aperture(self, q: NDArray, soft: float) -> NDArray:
        """Transmission of the aperture, with an edge of width `soft` in 1/A."""
        return np.clip(
            0.5 - (q - self.aperture_mrad * 1e-3 / wavelength(self.energy_ev)) / max(soft, 1e-12),
            0,
            1,
        )

    def transfer(self, qx: NDArray, qy: NDArray, soft: float = 0.0) -> NDArray:
        """Complex factor that the lens applies to the wave at each spatial frequency."""
        q = np.hypot(qx, qy)
        return self.aperture(q, soft) * self.envelope(q) * np.exp(-1j * self.chi(qx, qy))

    def ctf(self, q: NDArray) -> NDArray:
        """Contrast transfer function of a weak phase object along x: sin(chi) times the envelope."""
        q = np.asarray(q, float)
        return self.aperture(q, 0.0) * self.envelope(q) * np.sin(self.chi(q, np.zeros_like(q)))


def propagator(q: NDArray, distance: float, energy_ev: float) -> NDArray:
    """Fresnel propagator over a distance in A."""
    return np.exp(-1j * math.pi * wavelength(energy_ev) * q**2 * distance)


def _bspline(u: torch.Tensor) -> torch.Tensor:
    """Cubic B-spline weights at the nodes -1, 0, 1, and 2 for a fraction `u`."""
    return torch.stack(
        [
            (1 - u) ** 3 / 6,
            (3 * u**3 - 6 * u**2 + 4) / 6,
            (-3 * u**3 + 3 * u**2 + 3 * u + 1) / 6,
            u**3 / 6,
        ],
        -1,
    )


class Imager:
    """Multislice simulation of plane-wave images of a periodic box.

    Atoms are spread onto the pixel grid with cubic B-splines, and the transform of the spline is
    divided out in Fourier space. The cost therefore grows linearly with the number of atoms.

    Parameters
    ----------
    box : array_like
        Box lengths (Lx, Ly, Lz), A.
    n : int or tuple of int, default 256
        Number of pixels along x, or along x and y.
    slice_A : float, default 3.0
        Thickness of one slice, A.
    optics : Optics, optional
        Lens and illumination.
    device : str, default "cpu"
        PyTorch device.
    species : tuple of int
        Atomic numbers that may occur.
    bonding : dict
        Effect of chemical bonds on the potential, see `atom_potential_ft`.
    eps : float, default 3.1
        Dielectric constant that screens the fields of ions and trapped electrons.
    """

    def __init__(
        self,
        box: NDArray,
        n: int | tuple[int, int] = 256,
        slice_A: float = 3.0,
        optics: Optics | None = None,
        device: str = "cpu",
        species: tuple[int, ...] = (1, 6, 7, 8, 16),
        bonding: dict[int, tuple[float, float]] = BONDING,
        eps: float = 3.1,
    ):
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
        half = np.s_[:, : ny // 2 + 1]
        self.qh, self.qxh, self.qyh = self.q[half], self.qx[half], np.abs(self.qy[half])
        # keep 2/3 of the band, so that products of two band-limited functions do not fold back
        cut, t = 1 / (3 * self.dx.max()), 0.01 / self.dx.max()
        aa = np.where(
            self.q > cut,
            0,
            np.where(self.q > cut - t, 0.5 * (1 + np.cos(np.pi * (self.q - cut + t) / t)), 1.0),
        )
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
        self.kernel_smooth = self._t(
            (ker - np.array([MASS.get(int(z), 0.0) for z in self.species])[:, None, None] * hole)
            * norm,
            torch.float32,
        )

    def _t(self, a, dtype):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=self.device)

    def potential_ft(self, xy: NDArray, Z: NDArray, smooth: bool = False) -> torch.Tensor:
        """Half-plane Fourier transform of the projected potential of some atoms, V A."""
        nx, ny = self.shape
        if len(Z) == 0:
            return torch.zeros((nx, ny // 2 + 1), dtype=torch.complex64, device=self.device)
        k = np.searchsorted(self.species, Z)
        if (k >= len(self.species)).any() or (self.species[k] != Z).any():
            raise ValueError(
                f"elements {sorted(set(np.asarray(Z).tolist()) - set(self.species.tolist()))} are not in species"
            )
        u = self._t(np.mod(np.asarray(xy, float), self.box[:2]) / self.dx, torch.float32)
        i = torch.floor(u)
        w = _bspline(u - i)
        off = torch.arange(-1, 3, device=self.device)
        ix = torch.remainder(i[:, 0:1].long() + off, nx)
        iy = torch.remainder(i[:, 1:2].long() + off, ny)
        flat = (
            self._t(k, torch.int64)[:, None, None] * (nx * ny)
            + ix[:, :, None] * ny
            + iy[:, None, :]
        )
        g = torch.zeros(len(self.species) * nx * ny, dtype=torch.float32, device=self.device)
        g.index_add_(0, flat.reshape(-1), (w[:, 0, :, None] * w[:, 1, None, :]).reshape(-1))
        return (
            torch.fft.rfft2(g.view(-1, nx, ny)) * (self.kernel_smooth if smooth else self.kernel)
        ).sum(0)

    def charge_potential_ft(self, charges: NDArray) -> torch.Tensor:
        """
        Projected Coulomb potential of point charges in a dielectric, V A, as a half-plane
        transform.

        The charges are smoothed over 1 A. The mean potential is left out, since we take the box to
        be neutral on average.

        Parameters
        ----------
        charges : array_like
            Rows of x, y, z in A and the charge in elementary charges.
        """
        c = np.asarray(charges, float).reshape(-1, 4)
        with np.errstate(divide="ignore"):
            v = (
                4
                * np.pi
                * COUL
                / self.eps
                / (2 * np.pi * self.qh) ** 2
                * np.exp(-2 * (np.pi * self.qh) ** 2)
            )
        v[0, 0] = 0
        qy = self.qy[:, : self.qh.shape[1]].copy()
        qy[:, -1] = np.abs(qy[:, -1])
        s = sum(q * np.exp(-2j * np.pi * (self.qxh * x + qy * y)) for x, y, _, q in c)
        return self._t(v * s / self.dx.prod(), torch.complex64)

    def projected(
        self, pos: NDArray, Z: NDArray, blur: float = 0.0, smooth: bool = False
    ) -> NDArray:
        """Projected potential, V A, as an array indexed [x, y].

        Parameters
        ----------
        pos, Z : NDArray
            Positions (N, 3) in A, and atomic numbers (N,).
        blur : float, default 0.0
            Rms width of a Gaussian blur, A.
        smooth : bool, default False
            Subtract the solvent that each atom displaces.
        """
        f = self.potential_ft(pos[:, :2], Z, smooth) * self._t(
            np.exp(-2 * (np.pi * blur * self.qh) ** 2), torch.float32
        )
        return torch.fft.irfft2(f, s=self.shape).cpu().numpy()

    def exit_wave(
        self,
        pos: NDArray,
        Z: NDArray,
        charges: NDArray | None = None,
        solvent: str = "atoms",
        solute: NDArray | None = None,
    ) -> torch.Tensor:
        """Electron wave after the specimen.

        Parameters
        ----------
        pos, Z : NDArray
            Positions (N, 3) in A, and atomic numbers (N,).
        charges : array_like, optional
            Point charges, see `charge_potential_ft`. Their potential is shared equally between the
            slices.
        solvent : {"atoms", "none", "smooth"}
            How to draw the solvent.
        solute : NDArray of bool, optional
            Atoms to keep if `solvent` is "none" or "smooth".

        Returns
        -------
        torch.Tensor
            Complex wave, indexed [x, y], for an incident wave of one.
        """
        pos, Z = np.asarray(pos, float), np.asarray(Z)
        if solvent not in ("atoms", "none", "smooth"):
            raise ValueError(solvent)
        if solvent != "atoms":
            if solute is None:
                raise ValueError("solute mask needed")
            pos, Z = pos[solute], Z[solute]
        s = np.minimum((np.mod(pos[:, 2], self.box[2]) / self.dz).astype(int), self.ns - 1)
        extra = (
            self.charge_potential_ft(charges) / self.ns
            if charges is not None and len(charges)
            else 0.0
        )
        psi = torch.ones(self.shape, dtype=torch.complex64, device=self.device)
        for k in range(self.ns):
            m = s == k
            ph = (
                torch.fft.irfft2(
                    self.potential_ft(pos[m, :2], Z[m], solvent == "smooth") + extra, s=self.shape
                )
                * self.sigma
            )
            t = torch.fft.ifft2(torch.fft.fft2(torch.polar(torch.ones_like(ph), ph)) * self.aa)
            psi = torch.fft.ifft2(torch.fft.fft2(psi * t) * self.prop)
        return psi

    def image(self, psi: torch.Tensor, optics: Optics | None = None) -> NDArray:
        """Image intensity behind the lens, relative to the incident beam."""
        o = optics or self.opt
        H = o.transfer(self.qx, self.qy, 1 / self.box[:2].min()) * propagator(
            self.q, -self.box[2] / 2, o.energy_ev
        )
        return (
            (torch.fft.ifft2(torch.fft.fft2(psi) * self._t(H, torch.complex64)).abs() ** 2)
            .cpu()
            .numpy()
        )


class WideField:
    """Images of one cell inside a wider field that is filled with ice.

    At a defocus of 2 um, detail at 3 A moves sideways by more than 100 A. In a small periodic cell
    it wraps around and draws a false grid. Here it leaves the cell, and the surrounding ice
    contributes its own. The surrounding ice does not move or change.

    Parameters
    ----------
    box : array_like
        Box lengths of the cell, (3,), A.
    ice : mapping
        Box of pure ice with `pos`, ordered O, H, H per molecule, and `box`.
    pixel_A : float, default 0.33
        Pixel size, A.
    times : int, default 3
        Width of the field in units of the cell. An odd number puts the cell in the middle.
    slice_A : float, default 3.0
        Thickness of one slice, A.
    optics : Optics, optional
        Lens and illumination.
    device : str, default "cpu"
        PyTorch device.

    Attributes
    ----------
    crop : tuple of slice
        Part of the field that shows the cell.
    im : Imager
        Multislice simulation of the whole field.
    """

    def __init__(
        self,
        box: NDArray,
        ice: Mapping[str, NDArray],
        pixel_A: float = 0.33,
        times: int = 3,
        slice_A: float = 3.0,
        optics: Optics | None = None,
        device: str = "cpu",
    ):
        self.cell = np.asarray(box, float)
        self.big = self.cell * [times, times, 1]
        n = int(round(self.cell[0] / pixel_A / 2)) * 2
        self.n, self.times, self.at = n, times, times // 2
        self.crop = np.s_[self.at * n : (self.at + 1) * n, self.at * n : (self.at + 1) * n]
        self.im = Imager(self.big, n=times * n, slice_A=slice_A, optics=optics, device=device)
        self.q = self.im.q
        B = np.asarray(ice["box"], float)
        m = np.asarray(ice["pos"], float).reshape(-1, 3, 3)
        m = m - B * np.floor(m[:, :1] / B)
        k = np.ceil(self.big / B).astype(int)
        m = np.concatenate(
            [m + B * [a, b, c] for a in range(k[0]) for b in range(k[1]) for c in range(k[2])]
        )
        lo, hi = self.cell[:2] * self.at, self.cell[:2] * (self.at + 1)
        m = m[(m[:, 0] < self.big).all(1) & ~((m[:, 0, :2] > lo) & (m[:, 0, :2] < hi)).all(1)]
        self.pos, self.Z = m.reshape(-1, 3), np.tile([8, 1, 1], len(m))

    def image(self, pos: NDArray, Z: NDArray, charges: NDArray | None = None) -> NDArray:
        """
        Noise-free image of the whole field, for atoms and charges given in the coordinates of the
        cell.
        """
        shift = np.append(self.cell[:2] * self.at, 0.0)
        p = np.mod(np.asarray(pos, float), self.cell) + shift
        q = None
        if charges is not None and len(charges):
            q = np.array(charges, float)
            q[:, :3] = np.mod(q[:, :3], self.cell) + shift
        return self.im.image(
            self.im.exit_wave(np.concatenate([p, self.pos]), np.concatenate([Z, self.Z]), q)
        ).astype(np.float32)

    def low_pass(self, a: NDArray, res: float) -> NDArray:
        """Gaussian filter with half amplitude at the resolution `res` in A."""
        return np.fft.ifft2(np.fft.fft2(a) * np.exp(-np.log(2) * (self.q * res) ** 2)).real

    def correct(self, image: NDArray, eps: float = 0.1) -> NDArray:
        """Estimate the projected potential from an image by a Wiener filter with the known CTF.

        Parameters
        ----------
        image : NDArray
            Image of the whole field, in any units.
        eps : float, default 0.1
            Regularization, which keeps the filter finite at the zeros of the CTF.

        Returns
        -------
        NDArray
            Projected potential without its mean, V A, in the weak-phase approximation.
        """
        x = np.sin(self.im.opt.chi(self.im.qx, self.im.qy)) * self.im.opt.envelope(self.q)
        return (
            np.fft.ifft2(np.fft.fft2(image / image.mean() - 1) * 2 * x / (4 * x * x + eps)).real
            / self.im.sigma
        )


def bin_image(a: NDArray, k: int) -> NDArray:
    """Average over blocks of k x k pixels."""
    n = a.shape[0] // k, a.shape[1] // k
    return a[: n[0] * k, : n[1] * k].reshape(n[0], k, n[1], k).mean((1, 3))


def shot_noise(
    rng: np.random.Generator, image: NDArray, dose: float, pixel_area: float
) -> NDArray:
    """Counted electrons per pixel for a dose in e/A^2 and a pixel area in A^2."""
    return rng.poisson(np.clip(image, 0, None) * dose * pixel_area)
