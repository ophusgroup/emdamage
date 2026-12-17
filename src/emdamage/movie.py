"""
Movies of a beam run: the atoms, their projected potential, and integrated HRTEM images.

Integrated images are the sum over all electrons since the start, as a detector would record them.
The structure at each dose is the relaxed one, since losses in a small volume are milliseconds
apart.
"""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from .events import CoreK
from .render import Movie, font, spheres, text
from .species import NICE, molecules
from .tracks import LossTables
from .units import data_root

INK, GRAY, RED, BLUE = (25, 30, 40), (105, 110, 120), (185, 45, 25), (44, 84, 150)
PANEL, GAP, TOP, LABEL, BOTTOM = 540, 30, 100, 44, 400  # sizes in pixels
CHAIN = 20  # heavy atoms. Smaller pieces of a protein count as fragments
# formula, label, color
SPECIES = [
    ("OH", "OH", (0.95, 0.45, 0.05)),
    ("H", "H", (0.97, 0.75, 0.05)),
    ("H2", "H₂", (0.15, 0.65, 0.25)),
    ("H3O", "H₃O", (0.80, 0.15, 0.55)),
    ("H2O2", "H₂O₂", (0.80, 0.05, 0.10)),
    ("HO2", "HO₂", (0.60, 0.05, 0.10)),
    ("O", "O", (0.45, 0.10, 0.65)),
    ("O2", "O₂", (0.55, 0.0, 0.25)),
    ("CO2", "CO₂", (0.05, 0.55, 0.60)),
    ("e-", "trapped e⁻", (0.10, 0.60, 0.80)),
]
COUNTED = ("OH", "H2", "H3O", "H2O2", "CO2", "e-")
ELEMENT_COLOR = {
    1: (0.93, 0.93, 0.93),
    6: (0.33, 0.36, 0.40),
    7: (0.20, 0.35, 0.85),
    8: (0.85, 0.18, 0.15),
    16: (0.93, 0.78, 0.10),
}
ELEMENT_RADIUS = {1: 0.65, 6: 1.15, 7: 1.10, 8: 1.05, 16: 1.35}


def to_gray(a: NDArray, lo: float, hi: float, size: int = PANEL) -> NDArray:
    """
    Image of an array indexed [x, y], with y pointing up.

    Parameters
    ----------
    a : NDArray
        Values, (nx, ny).
    lo, hi : float
        Values that appear black and white.
    size : int
        Width and height of the result, pixels.

    Returns
    -------
    NDArray
        Image, (size, size, 3), uint8.
    """
    g = (np.clip((a.T[::-1] - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    im = Image.fromarray(g).resize((size, size), Image.BICUBIC)
    return np.repeat(np.asarray(im)[:, :, None], 3, axis=2)


class SpectrumPlot:
    """
    Histogram of the energy losses of all beam electrons so far, on a logarithmic scale.

    Parameters
    ----------
    run : mapping
        Arrays of a run file: box, Z, loss_E, loss_kind, and loss_dose.
    width, height : int
        Size of the plot, pixels.
    """

    def __init__(self, run, width: int, height: int):
        self.w, self.h = width, height
        self.x = (92, int(0.56 * width), int(0.56 * width) + 26, width - 26)
        self.y0, self.y1, self.ymin, self.ymax = height - 62, 14, 3e-3, 3e5
        self.lo, self.hi = np.arange(-5, 100, 2.0), np.arange(100, 801, 10.0)
        t, kind = LossTables(), np.asarray(run["loss_kind"])
        self.area = run["box"][0] * run["box"][1]
        valence = ~np.isin(kind, ["CK", "NK", "knock-on"])
        per_dose = valence.sum() / float(run["loss_dose"].max())
        # a blur of 2 eV, so that the sharp thresholds of the model do not look like measured steps
        E = np.arange(0, 800, 0.25)
        k = np.exp(-0.5 * (np.arange(-40, 41) * 0.25 / 2.0) ** 2)
        s = np.convolve(np.interp(E, t.E, t.spec, left=0), k / k.sum(), "same") * t.mfp * per_dose
        for Z, edge in ((6, 284.0), (7, 401.0)):
            n = (run["Z"] == Z).sum() * CoreK(Z, edge, t).cross_section()
            s = s + np.where(E > edge, n * 2.5 / edge * (np.maximum(E, edge) / edge) ** -3.5, 0)
        self.E, self.expected = E[8:], s[8:]

    def to_x(self, E: NDArray) -> NDArray:
        """Horizontal position of an energy. The scale changes at 100 eV."""
        a, b, c, d = self.x
        E = np.asarray(E, float)
        return np.where(E <= 100, a + (E + 5) / 105 * (b - a), c + (E - 100) / 700 * (d - c))

    def to_y(self, v: NDArray) -> NDArray:
        """Vertical position of a number of electrons per eV."""
        f = np.log(np.clip(v, self.ymin, None) / self.ymin) / np.log(self.ymax / self.ymin)
        return self.y0 - np.clip(f, 0, 1) * (self.y0 - self.y1)

    def draw(self, dose: float, energies: NDArray) -> NDArray:
        """
        Plot the losses up to one dose.

        Parameters
        ----------
        dose : float
            Dose so far, e/A^2.
        energies : NDArray
            Energies of the losses so far, eV.

        Returns
        -------
        NDArray
            Image, (height, width, 3), uint8.
        """
        S = 2  # drawn at twice the size
        im = Image.new("RGB", (self.w * S, self.h * S), "white")
        d = ImageDraw.Draw(im)
        a, b, c, e = self.x
        sides = ((a, b, range(0, 101, 20)), (c, e, range(200, 801, 100)))

        def label(x, y, s, size=19, color=INK, anchor="mt", bold=False):
            d.text((x * S, y * S), s, font=font(size * S, bold), fill=color, anchor=anchor)

        for p in range(-2, 6):
            y = float(self.to_y(10.0**p))
            for x0, x1, _ in sides:
                d.line([(x0 * S, y * S), (x1 * S, y * S)], fill=(232, 234, 238), width=S)
            if p % 2 == 0:
                label(a - 34, y, "10", color=GRAY, anchor="rm")
                label(a - 33, y - 9, str(p), 14, GRAY, "lm")
        zero_loss = dose * self.area - len(energies)
        for edges in (self.lo, self.hi):
            n = np.histogram(energies, edges)[0]
            for k, (e0, e1) in enumerate(zip(edges[:-1], edges[1:])):
                z = e0 <= 0 < e1
                m = n[k] + (zero_loss if z else 0)
                if m > 0:
                    x0, x1 = float(self.to_x(e0 + 1e-9)) * S, float(self.to_x(e1)) * S
                    y = float(self.to_y(m / (e1 - e0))) * S
                    color = (60, 68, 84) if z else (96, 138, 196)
                    d.rectangle([x0 + 1, y, x1 - 1, self.y0 * S], fill=color)
        for m in (self.E <= 100, self.E > 100):
            y = self.to_y(self.expected[m] * dose)
            q = [(u * S, v * S) for u, v in zip(self.to_x(self.E[m]), y) if v < self.y0 - 0.5]
            if len(q) > 2:
                d.line(q, fill=(170, 40, 25), width=2 * S)
        for x0, x1, ticks in sides:
            d.line([(x0 * S, self.y0 * S), (x1 * S, self.y0 * S)], fill=INK, width=2 * S)
            for v in ticks:
                label(float(self.to_x(v)), self.y0 + 8, str(v), color=GRAY)
        for edge, s in ((284, "C K"), (401, "N K"), (540, "O K")):
            x, y = float(self.to_x(edge)), self.to_y(60.0)
            d.line([(x * S, y * S), (x * S, self.y0 * S)], fill=BLUE, width=S)
            label(x, y - 6, s, 20, BLUE, "mb", True)
        label(float(self.to_x(0)) + 14, 2, "Zero loss", 20, INK, "lt", True)
        label(float(self.to_x(30)), self.to_y(400.0), "Plasmon and valence", 20, BLUE, "mb", True)
        label((a + e) / 2, self.h - 24, "Energy loss (eV)", 20)
        d.rectangle([(e - 420) * S, 4 * S, (e - 406) * S, 18 * S], fill=(96, 138, 196))
        label(e - 398, 11, "this run", 18, INK, "lm")
        d.line([((e - 290) * S, 11 * S), ((e - 264) * S, 11 * S)], fill=(170, 40, 25), width=2 * S)
        label(e - 256, 11, "average of many runs", 18, INK, "lm")
        im = im.resize((self.w, self.h), Image.LANCZOS)
        side = Image.new("RGB", (self.h, 30), "white")
        ImageDraw.Draw(side).text(
            (self.h / 2 + 24, 15), "Electrons per eV", font=font(20), fill=INK, anchor="mm"
        )
        im.paste(side.rotate(90, expand=True), (0, 0))
        return np.asarray(im)


@dataclass
class Step:
    """
    Panels of one dose.

    Attributes
    ----------
    cell, bare : NDArray
        Drawings of all atoms, and of the protein and the products only, uint8.
    potential, protein : NDArray
        Projected potential of all atoms and of the protein, V A.
    image : NDArray
        Noise-free image of the whole field, relative to the incident beam, if needed.
    count : Counter
        Number of molecules of each kind.
    pieces, cut : int
        Number of pieces of the protein chain, and number of atoms that are no longer part of it.
    """

    cell: NDArray
    bare: NDArray
    potential: NDArray
    protein: NDArray
    image: NDArray
    count: Counter
    pieces: int
    cut: int


def scale_bar(box: NDArray) -> int:
    """Length of the scale bar for a box, nm: 1, 2, or 5."""
    return min((1, 2, 5), key=lambda x: abs(10 * x - box[0] / 5))


def _start(run, defocus, ice, charges, slab=None, size=PANEL, images=True):
    """Load the run and the ice in a worker process."""
    import torch

    from .imaging import Optics, WideField

    global RUN, FRAMES, ROWS, SHIFT, FIELD, CHARGES, SIZE, IMAGES, SLAB
    torch.set_num_threads(1)
    SIZE, IMAGES, SLAB = size, images, slab
    f = np.load(data_root() / "runs" / f"{run}.npz", allow_pickle=True)
    RUN = {k: f[k] for k in f.files if k not in ("frames", "cold")}
    FRAMES, ROWS, CHARGES = f["frames"], json.loads(str(RUN["rows"])), charges
    n = int(RUN["n_protein"])
    SHIFT = RUN["box"] / 2 - FRAMES[0][:n].mean(0) if n else np.zeros(3)
    ice = np.load(data_root() / "boxes" / f"{ice}.npz")
    FIELD = WideField(RUN["box"], ice, optics=Optics(defocus_A=defocus))


def _step(k):
    """Draw and image one frame in a worker process."""
    Z, box, n = RUN["Z"], RUN["box"], int(RUN["n_protein"])
    p = FRAMES[k].astype(float) + SHIFT
    ids, names = molecules(p, Z, box)
    names = np.array([{"C1O2": "CO2"}.get(x, NICE.get(x, x)) for x in names])
    count = Counter(names.tolist())
    heavy = np.bincount(ids[:n][Z[:n] > 1], minlength=len(names))
    chain = np.isin(ids, np.flatnonzero(heavy >= CHAIN))
    piece = np.isin(ids, ids[:n][Z[:n] == 6]) & ~chain
    solute = chain | piece
    w = p.copy()
    w[n:] = np.mod(p[n:], box)
    color = np.where((Z == 8)[:, None], [0.62, 0.76, 0.92], [0.88, 0.92, 0.97])
    radius, glow = np.where(Z == 8, 0.46, 0.28), np.full(len(Z), 0.25)
    for z in ELEMENT_COLOR:
        m = solute & (Z == z)
        color[m], radius[m] = ELEMENT_COLOR[z], ELEMENT_RADIUS[z]
    glow[solute] = 0.0
    color[piece] = 0.45 * color[piece] + 0.55 * np.array([0.05, 0.60, 0.35])
    few = solute.copy()
    for s, _, c in SPECIES:
        m = (names[ids] == s) & ~chain
        color[m], glow[m], radius[m] = c, 1.0, np.where(Z[m] == 1, 0.7, 1.05)
        few |= m
    q = np.array(ROWS[k].get("charges") or np.zeros((0, 4)), float).reshape(-1, 4)
    q[:, :3] = np.mod(q[:, :3] + SHIFT, box)
    count["e-"] = int((q[:, 3] < 0).sum())
    view = dict(width=SIZE, height=SIZE, scale=SIZE / box[0], center=box / 2)
    if SLAB:  # whole molecules of water, and the part of the protein inside the slab
        z = w[:, 2].copy()
        water = np.flatnonzero(names[ids] == "H2O")
        water = water[Z[water] == 1]
        oxygen = np.full(len(names), -1)
        oxygen[ids[Z == 8]] = np.flatnonzero(Z == 8)
        z[water] = z[oxygen[ids[water]]]
        near = abs(z - box[2] / 2) < SLAB / 2
        few &= near
        a = near
    else:
        a = np.ones(len(Z), bool)
    cell = spheres(w[a], radius[a], color[a], glow=glow[a], **view)
    small = np.where(solute, radius, 0.75 * radius)[few]
    bare = spheres(w[few], small, color[few], glow=np.where(solute, 0.0, 0.35)[few], **view)
    at = np.append(FIELD.cell[:2] * FIELD.at, 0.0)
    every = np.concatenate([w + at, FIELD.pos]), np.concatenate([Z, FIELD.Z])
    return Step(
        cell,
        bare,
        FIELD.im.projected(*every).astype(np.float32),
        FIELD.im.projected(w[solute] + at, Z[solute], smooth=True).astype(np.float32),
        FIELD.image(w, Z, q if CHARGES else None) if IMAGES else None,
        count,
        int((heavy >= CHAIN).sum()),
        int(n - chain[:n].sum()),
    )


def relaxed(rows: list[dict], max_dose: float | None = None) -> list[int]:
    """Indices of the frames to show: the start, and the structures that had time to relax."""
    return [
        k
        for k, x in enumerate(rows)
        if (k == 0 or x.get("settled") or x["t"] > 1000)
        and (max_dose is None or x["dose"] <= max_dose)
    ]


class Film:
    """Base class of the movies, with the attributes `k`, `dose`, `width`, and `height`."""

    def draw(self, i: int) -> NDArray:
        """Image of the movie at step `i`, (height, width, 3), uint8."""
        raise NotImplementedError

    def save(self, path: str | Path, fps: int = 24, hold: int = 5) -> None:
        """
        Write the movie.

        The first frame is held for half a second and the last one for a second.

        Parameters
        ----------
        path : str or Path
            MP4 file to write.
        fps : int, default 24
            Frames per second.
        hold : int, default 5
            Number of frames per step of dose.
        """
        m = Movie(path, self.width, self.height, fps=fps, crf=16)
        n = len(self.k)
        for i in range(n):
            m.add(self.draw(i), max(hold, fps // 2 if i == 0 else fps if i == n - 1 else 0))
        m.close()

    def save_still(self, path: str | Path, dose: float) -> None:
        """Write one PNG image at the step closest to a dose in e/A^2."""
        Image.fromarray(self.draw(int(abs(self.dose - dose).argmin()))).save(path)


class DamageMovie(Film):
    """
    Movie of a beam run with eight panels and the energy-loss spectrum.

    The upper row shows the cell along the beam, its projected potential, the integrated noise-free
    image, and the same image after CTF correction. The lower row shows the protein without the
    ice, its projected potential, and the images with counting noise. The gray range of each panel
    is fixed for the whole movie.

    Parameters
    ----------
    run : str
        Name of a file in the folder runs.
    defocus_A : float, default 20000.0
        Underfocus, A.
    res : float, default 7.0
        All images are filtered to half amplitude at this resolution, A.
    ice : str, default "ice_50_s0"
        Box of pure ice that fills the field around the cell.
    charges : bool, default True
        Include the electric fields of ions and trapped electrons.
    title : str
        Title of the movie.
    max_dose : float, optional
        Last dose to show, e/A^2.
    seed : int, default 0
        Seed of the counting noise.
    slab : float, optional
        Draw only the atoms in a slab of this thickness in the middle of the cell, A. This shows
        the inside of a large protein. The images always use all atoms.

    Example
    -------
    >>> movie = DamageMovie("my_run", title="Ubiquitin in ice")
    >>> movie.compute()
    >>> movie.save("my_run.mp4")
    """

    def __init__(
        self,
        run: str,
        defocus_A: float = 20000.0,
        res: float = 7.0,
        ice: str = "ice_50_s0",
        charges: bool = True,
        title: str = "",
        max_dose: float | None = None,
        seed: int = 0,
        slab: float | None = None,
    ):
        from .imaging import Optics, WideField

        f = np.load(data_root() / "runs" / f"{run}.npz", allow_pickle=True)
        self.run = {k: f[k] for k in f.files if k not in ("frames", "cold")}
        self.rows, self.box = json.loads(str(self.run["rows"])), self.run["box"]
        self.k = relaxed(self.rows, max_dose)
        self.dose = np.array([self.rows[k]["dose"] for k in self.k])
        self.res, self.title, self.defocus, self.seed = res, title, defocus_A, seed
        self.args, self.slab = (run, defocus_A, ice, charges, slab), slab
        ice = np.load(data_root() / "boxes" / f"{ice}.npz")
        self.field = WideField(self.box, ice, optics=Optics(defocus_A=defocus_A))
        self.width, self.height = 4 * PANEL + 5 * GAP, TOP + 2 * (LABEL + PANEL) + 14 + BOTTOM
        self.plot = SpectrumPlot(self.run, self.width - 2 * GAP, BOTTOM - 16)

    def compute(self, workers: int = 8) -> None:
        """Calculate all panels and their gray ranges, with several processes."""
        with ProcessPoolExecutor(workers, initializer=_start, initargs=self.args) as ex:
            self.steps = list(ex.map(_step, self.k))
        wf, rng = self.field, np.random.default_rng(self.seed)

        def cut(a):
            return wf.low_pass(a, self.res)[wf.crop].astype(np.float32)

        pixel = float(wf.im.dx.prod())
        total, counts, self.panels = 0.0, np.zeros(wf.im.shape), []
        for i, s in enumerate(self.steps):
            if i:
                new = 0.5 * (s.image + last) * (self.dose[i] - self.dose[i - 1])  # noqa: F821
                total = total + new
                counts += rng.poisson(new * pixel)
            last = s.image  # noqa: F841
            clean = total / self.dose[i] if i else s.image
            p = [
                cut(s.potential),
                cut(s.protein),
                cut(clean / clean.mean()),
                cut(wf.correct(clean)),
            ]
            if counts.sum() > 0:
                p += [cut(counts / counts.mean()), cut(wf.correct(counts))]
            else:  # no electrons yet: the normalized level
                p += [np.ones_like(p[2]), np.zeros_like(p[3])]
            self.panels.append(p)
            s.image = None
        sd = np.array([[a.std() for a in p] for p in self.panels])
        # the noise at a quarter of the dose fills the range of the noisy panels
        q = max(int(abs(self.dose - 0.25 * self.dose[-1]).argmin()), min(1, len(self.k) - 1))
        noisy = [3.2 * max(sd[q, j], 1e-6) for j in (4, 5)]
        ends = [[np.percentile(p[j], [1, 99.8]) for p in self.panels] for j in range(4)]
        self.range = [(np.min(x, 0)[0], np.max(x, 0)[1]) for x in ends]
        self.range[1] = (0.0, max(p[1].max() for p in self.panels))
        self.range[2] = tuple(1 + np.array([-3.2, 3.2]) * np.median(sd[:, 2]))
        self.range += [(1 - noisy[0], 1 + noisy[0]), (-noisy[1], noisy[1])]

    def draw(self, i: int) -> NDArray:
        """Image of the movie at step `i`, (height, width, 3), uint8."""
        s, D, W, H = self.steps[i], self.dose[i], self.width, self.height
        gray = [to_gray(a, *r) for a, r in zip(self.panels[i], self.range)]
        um = f"{self.defocus / 1e4:g} µm defocus"
        cut = f", central {self.slab / 10:g} nm" if self.slab else ""
        panels = [
            (s.cell, "Cell along the beam" + cut, None),
            (gray[0], "Projected potential, instantaneous", None),
            (gray[2], f"Integrated noise-free, {um}", self.range[2]),
            (gray[3], "Integrated noise-free, CTF corrected", None),
            (s.bare, "Without the ice", None),
            (gray[1], "Protein only, instantaneous potential", None),
            (gray[4], f"Integrated noisy, {um}", self.range[4]),
            (gray[5], "Integrated noisy, CTF corrected", None),
        ]
        out, words, nm = np.full((H, W, 3), 255, np.uint8), [], scale_bar(self.box)
        bar = int(10 * nm * PANEL / self.box[0])
        for j, (a, name, span) in enumerate(panels):
            x = GAP + (j % 4) * (PANEL + GAP)
            y = TOP + LABEL + (j // 4) * (PANEL + 14 + LABEL)
            out[y : y + PANEL, x : x + PANEL] = a
            xb, yb = x + PANEL - 17, y + PANEL - 16
            out[yb - (36 if j == 0 else 10) : yb + 4, xb - bar - 7 : xb + 7] = 255
            out[yb - 6 : yb, xb - bar : xb] = INK
            if j == 0:
                words.append((xb - bar // 2, yb - 14, f"{nm} nm", 20, INK, "ms", True))
            words.append((x, y - 12, name, 24, INK, "ls", True))
            if span:
                s_ = f"{span[0]:.2f} to {span[1]:.2f}"
                words.append((x + PANEL, y - 12, s_, 19, GRAY, "rs", False))
        seen = sorted({j for k in range(self.k[i] + 1) for j in self.rows[k]["done"]})
        seen = [j for j in seen if self.run["loss_kind"][j] != "knock-on"]
        out[H - BOTTOM + 16 :, GAP : W - GAP] = self.plot.draw(D, self.run["loss_E"][seen])
        facts = (
            f"{D * self.box[0] * self.box[1]:,.0f} beam electrons at 300 kV, {len(seen):,} energy "
            f"losses, {self.box[2] / 10:.1f} nm of ice at 90 K, images filtered to {self.res:g} Å"
        )
        words += [
            (GAP, 52, f"{D:.1f} e/Å²", 46, RED, "ls", True),
            (GAP + 270, 52, self.title, 34, INK, "ls", True),
            (GAP + 270, 84, facts, 22, GRAY, "ls", False),
        ]
        shown = [x for x in SPECIES if x[0] in COUNTED]
        for j, (key, name, c) in enumerate(reversed(shown)):  # fixed places for the numbers
            x = W - GAP - 120 * j - 70 * (j > 0)
            rgb = tuple(int(230 * v) for v in c)
            words.append((x, 52, f"{s.count[key]} {name}", 24, rgb, "rs", True))
        if int(self.run["n_protein"]):
            first = self.steps[0].pieces
            t = "protein: " if first == 1 else f"{first} protein chains: "
            if s.pieces > first:
                t += f"{s.pieces} pieces, "
            words.append((W - GAP, 84, f"{t}{s.cut} atoms cut off", 22, GRAY, "rs", False))
        return text(out, words)


class CloseUp(Film):
    """
    Movie with two large panels, which makes the motion of the protein easy to see.

    The left panel shows the protein and the damage products without the ice. The right panel
    shows the projected potential of the protein.

    Parameters
    ----------
    run : str
        Name of a file in the folder runs.
    res : float, default 4.0
        The potential is filtered to half amplitude at this resolution, A.
    ice : str, default "ice_50_s0"
        Box of pure ice, needed only for the grid of the potential.
    title : str
        Title of the movie.
    max_dose : float, optional
        Last dose to show, e/A^2.
    slab : float, optional
        Draw only the atoms in a slab of this thickness in the middle of the cell, A.

    Example
    -------
    >>> movie = CloseUp("my_run", title="Ubiquitin in ice")
    >>> movie.compute()
    >>> movie.save("my_run_close.mp4", fps=20, hold=1)
    """

    SIZE, SIDE, HEAD = 900, 40, 140  # pixels

    def __init__(
        self,
        run: str,
        res: float = 4.0,
        ice: str = "ice_50_s0",
        title: str = "",
        max_dose: float | None = None,
        slab: float | None = None,
    ):
        f = np.load(data_root() / "runs" / f"{run}.npz", allow_pickle=True)
        rows, self.box = json.loads(str(f["rows"])), f["box"]
        self.k = relaxed(rows, max_dose)
        self.dose = np.array([rows[k]["dose"] for k in self.k])
        self.res, self.title, self.slab = res, title, slab
        self.args = (run, 20000.0, ice, False, slab, self.SIZE, False)
        self.width, self.height = 1920, 1080

    def compute(self, workers: int = 8) -> None:
        """Draw the atoms and calculate the potentials, with several processes."""
        from .imaging import WideField

        with ProcessPoolExecutor(workers, initializer=_start, initargs=self.args) as ex:
            self.steps = list(ex.map(_step, self.k))
        ice = np.load(data_root() / "boxes" / f"{self.args[2]}.npz")
        wf = WideField(self.box, ice)
        self.potential = [wf.low_pass(s.protein, self.res)[wf.crop] for s in self.steps]
        self.top = max(float(np.percentile(self.potential[0], 99.9)), 1e-6)

    def draw(self, i: int) -> NDArray:
        """Image of the movie at step `i`, (height, width, 3), uint8."""
        s, size, side, head = self.steps[i], self.SIZE, self.SIDE, self.HEAD
        out = np.full((self.height, self.width, 3), 255, np.uint8)
        right, nm = self.width - side - size, scale_bar(self.box)
        bar = int(10 * nm * size / self.box[0])
        cut = f"central {self.slab / 10:g} nm" if self.slab else "ice hidden"
        step = np.diff(self.dose).mean() if len(self.dose) > 1 else 1.0
        words = [
            (side, 62, f"{self.dose[i]:.{0 if step > 0.9 else 1}f} e/Å²", 60, RED, "ls", True),
            (side + 320, 58, self.title, 38, INK, "ls", True),
        ]
        for x, im, name in (
            (side, s.bare, f"Protein and damage products, {cut}"),
            (
                right,
                to_gray(self.potential[i], 0, self.top, size),
                f"Projected potential of the protein, filtered to {self.res:g} Å",
            ),
        ):
            out[head : head + size, x : x + size] = im
            xb, yb = x + size - 24, head + size - 24
            out[yb - 44 : yb + 8, xb - bar - 10 : xb + 10] = 255
            out[yb - 8 : yb, xb - bar : xb] = INK
            words.append((xb - bar // 2, yb - 16, f"{nm} nm", 24, INK, "ms", True))
            words.append((x, head - 14, name, 28, INK, "ls", True))
        shown = [x for x in SPECIES if x[0] in ("OH", "H2", "H2O2", "CO2")]
        for j, (key, name, c) in enumerate(reversed(shown)):
            rgb = tuple(int(230 * v) for v in c)
            x = self.width - side - 170 * j
            words.append((x, 58, f"{s.count[key]} {name}", 32, rgb, "rs", True))
        return text(out, words)
