import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from emdamage.icebox import water_block
from emdamage.imaging import (
    Imager,
    Optics,
    WideField,
    interaction_parameter,
    mean_water_potential,
    shot_noise,
    wavelength,
)


def cloud(n=400, L=40.0, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((n, 3)) * L, rng.choice([1, 6, 7, 8, 16], n), np.array([L, L, L])


def test_constants():
    assert abs(wavelength(300e3) - 0.0196875) < 1e-6
    assert abs(interaction_parameter(300e3) - 6.526e-4) < 1e-6
    assert 4.1 < mean_water_potential() < 4.3


def test_weak_phase_object():
    """The image of a weak object is 1 + 2 sigma V sin(chi) in Fourier space."""
    pos, Z, box = cloud(1)
    Z[:] = 1
    box[2] = 2.0
    pos[:, 2] = 1.0
    o = Optics(defocus_A=5000.0, aperture_mrad=15.0)
    im = Imager(box, n=256, slice_A=2.0, optics=o)
    I = np.fft.fft2(im.image(im.exit_wave(pos, Z)) - 1)
    V = np.fft.fft2(im.projected(pos, Z))
    want = (
        2
        * im.sigma
        * V
        * np.sin(o.chi(im.qx, im.qy) + np.pi * wavelength(300e3) * im.q**2 * 0)
        * o.aperture(im.q, 1 / 40)
    )
    m = (im.q > 0.05) & (im.q < 0.6)
    assert np.abs(I - want)[m].max() < 0.02 * np.abs(want)[m].max()


def test_electrons_are_conserved():
    pos, Z, box = cloud()
    im = Imager(box, n=256, optics=Optics(aperture_mrad=1e3))
    assert abs(im.image(im.exit_wave(pos, Z)).mean() - 1) < 0.01


def test_rectangular_box_matches_square():
    """Two copies of a square field side by side give the same image twice."""
    pos, Z, box = cloud()
    a = Imager(box, n=128)
    b = Imager([80.0, 40.0, 40.0], n=(256, 128))
    two = np.concatenate([pos, pos + [40.0, 0, 0]])
    A, B = a.image(a.exit_wave(pos, Z)), b.image(b.exit_wave(two, np.concatenate([Z, Z])))
    # the edge of the aperture is one pixel of the smaller side wide in both
    assert np.abs(B[:128] - A).max() < 1e-3 and np.abs(B[128:] - A).max() < 1e-3


def test_astigmatism_and_noise():
    o = Optics(defocus_A=0, Cs_A=0, aberrations={"C12": 100.0, "phi12": 0.0})
    assert np.isclose(o.chi(0.2, 0.0), -o.chi(0.0, 0.2))
    n = shot_noise(np.random.default_rng(0), np.ones((300, 300)), 2.0, 1.5)
    assert abs(n.mean() - 3) < 0.02 and abs(n.var() - 3) < 0.05


def test_smooth_solvent_removes_mean():
    """
    Atoms packed with the density of protein and the composition of water give a mean potential
    that differs from the solvent only by the density.
    """
    pos, Z, box = cloud(3000)
    Z = np.tile([8, 1, 1], 1000)
    im = Imager(box, n=128)
    full, sub = im.projected(pos, Z).mean(), im.projected(pos, Z, smooth=True).mean()
    removed = 1000 * 18.015 * 0.73 / 0.602214 * mean_water_potential() / 1600
    assert np.isclose(full - sub, removed, rtol=1e-3)


def test_against_icefwd():
    """
    Same atoms, same numbers as the separate icecore code, if a checkout is at hand (ICEFWD_PATH).
    """
    root = Path(os.environ.get("ICEFWD_PATH", "~/repos/icecore/forward")).expanduser()
    if not (root / "icefwd").is_dir():
        pytest.skip("no icefwd")
    sys.path.insert(0, str(root))
    pot, opt = (
        importlib.import_module("icefwd.potential"),
        importlib.import_module("icefwd.optics"),
    )
    import torch

    pos, Z, box = cloud()
    n, o = 256, Optics(defocus_A=20000.0)
    im = Imager(box, n=n, slice_A=4.0, optics=o)
    g = pot.Grid(n, 40.0, device="cpu")
    sb = pot.SliceBuilder(
        g,
        300e3,
        species=(1, 6, 7, 8, 16),
        bandlimit_absorption=False,
        bonding={z: (0.079, 0.42) for z in (1, 6, 7, 8, 16)},
    )
    P = torch.as_tensor(
        opt.propagator(g.q_full, 4.0, 300e3) * g.antialias(g.q_full), dtype=torch.complex64
    )
    psi = torch.ones((n, n), dtype=torch.complex64)
    for s in range(10):
        m = (pos[:, 2] // 4.0).astype(int) == s
        psi = torch.fft.ifft2(
            torch.fft.fft2(psi * sb.transmission(sb.spectra(pos[m, :2].astype(np.float32), Z[m])))
            * P
        )
    H = opt.Optics(defocus_A=20000.0).transfer(g.q_full, 1 / 40.0) * opt.propagator(
        g.q_full, -20.0, 300e3
    )
    want = (
        torch.fft.ifft2(torch.fft.fft2(psi) * torch.as_tensor(H, dtype=torch.complex64)).abs() ** 2
    ).numpy()
    got = im.image(im.exit_wave(pos, Z))
    assert np.abs(got - want).max() < 1e-3 * want.std() + 2e-5


def test_wide_field_correction_finds_the_atoms():
    box = np.array([30.0, 30.0, 20.0])
    p = water_block(box, seed=2)
    ice = dict(pos=p, box=box)
    ball = np.random.default_rng(0).normal(size=(120, 3)) * 2.5 + box / 2
    f = WideField(box, ice, pixel_A=0.6, optics=Optics(defocus_A=10000.0))
    keep = np.repeat(np.linalg.norm(p[::3] - box / 2, axis=1) > 7, 3)
    pos, Z = (
        np.concatenate([ball, p[keep]]),
        np.concatenate([np.full(120, 6), [8, 1, 1] * (keep.sum() // 3)]),
    )
    v = f.low_pass(f.correct(f.image(pos, Z)), 8.0)[f.crop]
    n = v.shape[0]
    middle = v[2 * n // 5 : 3 * n // 5, 2 * n // 5 : 3 * n // 5].mean()
    assert middle > v[: n // 5].mean() + v.std()  # more projected potential, with the right sign
