"""Movie of a beam run, in two layouts.

--layout seven: row 1 is the cell along the beam, its projected potential and the noise-free defocused image.
Row 2 is the same without the ice, its projected potential, and the image with counting noise.
--layout nine: row 1 has the cell, projected potential, noise-free image and noisy image with all atoms, and row 2
the same four without the ice. Its images have either the protein in a smooth solvent of constant mean potential
(--solvent smooth) or the protein alone in vacuum (--solvent none).
The last row is the energy-loss histogram of all beam electrons so far, counts on a log scale.

Noisy panels are the sum of Poisson counts of the frames inside a moving window of --window e/A^2, so they
include the blur from motion during that window.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from emdamage.events import CoreK
from emdamage.render import Movie, spheres, text
from emdamage.units import data_root

INK, GREY, RED = (25, 30, 40), (105, 110, 120), (185, 45, 25)
GAP, TOP, LAB, HIST = 30, 100, 44, 372
P = 600                  # pixels of one panel, 540 with four columns
SPECIES = [("OH", "OH", (0.95, 0.45, 0.05)), ("H", "H", (0.97, 0.75, 0.05)), ("H2", "H₂", (0.15, 0.65, 0.25)),
           ("H3O", "H₃O", (0.80, 0.15, 0.55)), ("H2O2", "H₂O₂", (0.80, 0.05, 0.10)), ("HO2", "HO₂", (0.60, 0.05, 0.10)),
           ("O", "O", (0.45, 0.10, 0.65)), ("O2", "O₂", (0.55, 0.0, 0.25)), ("CO2", "CO₂", (0.05, 0.55, 0.60)),
           ("e-", "e⁻", (0.10, 0.60, 0.80))]
PCOL = {1: (0.93, 0.93, 0.93), 6: (0.33, 0.36, 0.40), 7: (0.20, 0.35, 0.85), 8: (0.85, 0.18, 0.15), 16: (0.93, 0.78, 0.10)}
PRAD = {1: 0.65, 6: 1.15, 7: 1.10, 8: 1.05, 16: 1.35}


def setup(run, defocus, n, solvent, panel):
    global R, IM, FR, ROWS, SHIFT, SOLVENT, P
    SOLVENT, P = solvent, panel
    import torch
    torch.set_num_threads(1)
    from emdamage.imaging import Imager, Optics
    root = data_root()
    r = np.load(root / "runs" / f"{run}.npz", allow_pickle=True)
    R = {k: r[k] for k in r.files if k != "frames"}
    FR = r["frames"]
    ROWS = json.loads(str(R["rows"]))
    npr = int(R["n_protein"])
    SHIFT = R["box"] / 2 - FR[0][:npr].mean(0) if npr else np.zeros(3)        # protein in the middle
    IM = Imager(R["box"], n=n, slice_A=3.0, optics=Optics(defocus_A=defocus))


def frame(k):
    """Everything per frame that does not depend on other frames."""
    from emdamage.species import NICE, molecules
    Z, box, npr = R["Z"], R["box"], int(R["n_protein"])
    p = FR[k].astype(float) + SHIFT
    ids, names = molecules(p, Z, box)
    nm = np.array([NICE.get(x, x) for x in names])
    nm[nm == "C1O2"] = "CO2"
    count = {}
    for x in nm:
        if x != "H2O":
            count[x] = count.get(x, 0) + 1
    atom = nm[ids]
    prot = np.zeros(len(Z), bool)
    chain = np.zeros(0, int)
    if npr:
        # a cut chain is still protein: every piece with 20 or more heavy atoms. Smaller pieces with carbon broke off.
        chain = np.flatnonzero(np.bincount(ids[:npr][Z[:npr] > 1], minlength=len(nm)) >= 20)
        prot = np.isin(ids, chain)
        frag = np.isin(ids, np.unique(ids[:npr][Z[:npr] == 6])) & ~prot
    else:
        frag = np.zeros(len(Z), bool)
    w = p.copy()
    out = ~np.isin(np.arange(len(Z)), np.arange(npr))
    w[out] = np.mod(p[out], box)
    c = w - box / 2
    col = np.where((Z == 8)[:, None], np.array([0.62, 0.76, 0.92]), np.array([0.88, 0.92, 0.97]))
    rad = np.where(Z == 8, 0.46, 0.28)
    glow = np.full(len(Z), 0.25)
    for z in PCOL:
        m = (prot | frag) & (Z == z)
        col[m], rad[m] = PCOL[z], PRAD[z]
    glow[prot | frag] = 0.0
    special = frag.copy()
    col[frag] = 0.45 * col[frag] + 0.55 * np.array([0.05, 0.60, 0.35])
    for s, _, cc in SPECIES:
        m = (atom == s) & ~prot
        col[m], glow[m] = cc, 1.0
        rad[m] = np.where(Z[m] == 1, 0.7, 1.05)
        special |= m
    sc = P / box[0]
    q = np.array(ROWS[k].get("charges") or np.zeros((0, 4)), float).reshape(-1, 4)
    q[:, :3] = np.mod(q[:, :3] + SHIFT, box)
    el = q[q[:, 3] < 0]
    if len(el):                                     # trapped electrons, drawn 2.4 A wide
        c = np.vstack([c, el[:, :3] - box / 2])
        col, rad = np.vstack([col, np.tile([0.10, 0.75, 0.95], (len(el), 1))]), np.append(rad, [1.2] * len(el))
        glow, special = np.append(glow, [1.0] * len(el)), np.append(special, [True] * len(el))
        prot, frag = (np.append(m, [False] * len(el)) for m in (prot, frag))
        count["e-"] = len(el)
    allatoms = spheres(c, rad, col, P, P, sc, (0, 0, 0), glow=glow)
    keep = prot | frag
    few = keep | special
    keep = keep.astype(bool)
    few = few.astype(bool)
    alone = spheres(c[few], np.where(keep[few], rad[few], 0.75 * rad[few]), col[few], P, P, sc, (0, 0, 0), glow=np.where(keep[few], 0.0, 0.35))
    solute = keep[:len(Z)]
    va, vp = IM.projected(w, Z, blur=0.35), IM.projected(w[solute], Z[solute], blur=0.35)
    q = q if len(q) else None
    img = [IM.image(IM.exit_wave(w, Z, q)).astype(np.float32)]
    if SOLVENT:
        img.append(IM.image(IM.exit_wave(w, Z, q, solvent=SOLVENT, solute=solute)).astype(np.float32))
    info = dict(count=count, frag=int(len(np.unique(ids[frag[:len(Z)]]))), pieces=len(chain), lost=int(npr - np.isin(ids[:npr], chain).sum()))
    if npr:
        h = np.flatnonzero(Z[:npr] > 1)
        a, b = FR[0][h].astype(float), p[h]
        a, b = a - a.mean(0), b - b.mean(0)
        U, _, V = np.linalg.svd(a.T @ b)
        Q = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ V))]) @ V
        info["rms"] = float(np.sqrt(((a @ Q - b) ** 2).sum(1).mean()))
    return allatoms, alone, va, vp, img, info


def show(a, lo, hi, nearest=False):
    """Array indexed [x, y] as a gray image with y up."""
    from PIL import Image
    g = np.clip((a - lo) / (hi - lo), 0, 1)
    im = Image.fromarray((255 * g).astype(np.uint8).T[::-1])
    im = im.resize((P, P), Image.NEAREST if nearest else Image.BICUBIC)
    return np.repeat(np.asarray(im)[:, :, None], 3, 2)


class Histogram:
    """Low losses left (0 to 100 eV), core losses right (100 to 800 eV), one log axis of counts per eV."""

    def __init__(self, R, w, h):
        from emdamage.tracks import LossTables
        self.w, self.h, self.L, self.x = w, h, 92, (92, int(0.56 * w), int(0.56 * w) + 26, w - 26)
        self.y0, self.y1 = h - 62, 14
        t = LossTables()
        box, Z = R["box"], R["Z"]
        self.area = box[0] * box[1]
        self.spec, self.E = t.spec, t.E
        self.scale_in = (np.array(R["loss_kind"]) != "CK") & (np.array(R["loss_kind"]) != "NK")
        self.total = self.scale_in.sum() / (float(R["loss_dose"].max()) * t.mfp)    # losses per e/A^2 divided by table losses per A
        self.nC, self.nN = int((Z == 6).sum()), int((Z == 7).sum())
        self.sK = {EK: CoreK(z, EK, t).cross_section() for z, EK in ((6, 284.0), (7, 401.0))}
        self.n_per_dose = self.scale_in.sum() / float(R["loss_dose"].max())
        # shown with 2 eV of blur, so that the model's sharp thresholds do not look like measured steps
        Eg = np.arange(0, 2000, 0.25)
        sg = np.interp(Eg, t.E, t.spec, left=0)
        kk = np.exp(-0.5 * (np.arange(-40, 41) * 0.25 / 2.0) ** 2)
        self.E, self.spec, self.t = Eg[8:], np.convolve(sg, kk / kk.sum(), "same")[8:], t
        self.ymin, self.ymax = 3e-3, 3e5
        self.lo, self.hi = np.arange(-5, 100, 2.0), np.arange(100, 801, 10.0)

    def X(self, E):
        a, b, c, d = self.x
        E = np.asarray(E, float)
        return np.where(E <= 100, a + (E + 5) / 105 * (b - a), c + (E - 100) / 700 * (d - c))

    def Y(self, v):
        f = (np.log10(np.clip(v, self.ymin, None)) - np.log10(self.ymin)) / (np.log10(self.ymax) - np.log10(self.ymin))
        return self.y0 - np.clip(f, 0, 1) * (self.y0 - self.y1)

    def draw(self, dose, losses, new):
        from PIL import Image, ImageDraw

        from emdamage.render import font
        S = 2
        im = Image.new("RGB", (self.w * S, self.h * S), "white")
        dr = ImageDraw.Draw(im)
        a, b, c, d = self.x
        for e in range(-2, 6):
            y = self.Y(10.0 ** e) * S
            for x0, x1 in ((a, b), (c, d)):
                dr.line([(x0 * S, y), (x1 * S, y)], fill=(232, 234, 238), width=S)
            if e % 2 == 0:
                dr.text(((a - 34) * S, y), "10", font=font(19 * S), fill=GREY, anchor="rm")
                dr.text(((a - 33) * S, y - 9 * S), str(e), font=font(14 * S), fill=GREY, anchor="lm")
        ne = max(dose, 1e-6) * self.area
        nz = ne - len(losses)
        for edges in (self.lo, self.hi):
            h, _ = np.histogram(losses, edges)
            hn, _ = np.histogram(new, edges)
            dE = edges[1] - edges[0]
            for k in range(len(h)):
                e0, e1 = edges[k], edges[k + 1]
                cnt = h[k] + (nz if e0 <= 0 < e1 else 0)
                if cnt == 0:
                    continue
                zl = e0 <= 0 < e1
                x0, x1 = float(self.X(max(e0, edges[0]) + 1e-9)) * S, float(self.X(e1)) * S
                dr.rectangle([x0 + 1, float(self.Y(cnt / dE)) * S, x1 - 1, self.y0 * S], fill=(60, 68, 84) if zl else (96, 138, 196))
                if hn[k] and not zl:
                    dr.rectangle([x0 + 1, float(self.Y(cnt / dE)) * S, x1 - 1, float(self.Y(cnt / dE)) * S + 7 * S], fill=(240, 110, 30))
        # expected spectrum for the same dose
        E = self.E[self.E < 800]
        s = self.spec[self.E < 800] * self.t.mfp * self.n_per_dose * dose
        for EK, n in ((284.0, self.nC), (401.0, self.nN)):
            s = s + np.where(E > EK, n * self.sK[EK] * dose * 2.5 / EK * (np.maximum(E, EK) / EK) ** -3.5, 0)
        for m in (E <= 100, E > 100):
            pts = list(zip(self.X(E[m]) * S, self.Y(s[m]) * S))
            pts = [q for q in pts if q[1] < self.y0 * S - 1]
            if len(pts) > 2:
                dr.line(pts, fill=(170, 40, 25), width=2 * S)
        for x0, x1, ticks in ((a, b, range(0, 101, 20)), (c, d, range(200, 801, 100))):
            dr.line([(x0 * S, self.y0 * S), (x1 * S, self.y0 * S)], fill=INK, width=2 * S)
            for tt in ticks:
                x = float(self.X(tt)) * S
                dr.line([(x, self.y0 * S), (x, (self.y0 + 6) * S)], fill=INK, width=S)
                dr.text((x, (self.y0 + 10) * S), str(tt), font=font(19 * S), fill=GREY, anchor="ma")
        dr.text(((a + d) / 2 * S, (self.h - 2) * S), "Energy loss (eV)", font=font(22 * S), fill=INK, anchor="mb")
        tx = Image.new("RGB", ((self.y0 - self.y1) * S + 80 * S, 28 * S), "white")
        ImageDraw.Draw(tx).text((tx.width / 2, 14 * S), "Electrons per eV", font=font(22 * S), fill=INK, anchor="mm")
        tx = tx.rotate(90, expand=True)
        im.paste(tx, (2 * S, int((self.y0 + self.y1) / 2 * S - tx.height / 2)))
        dr.text(((float(self.X(3)) + 2) * S, (self.y1 + 4) * S), "Zero loss", font=font(22 * S, True), fill=INK)
        for EE, yy, name in ((21, 1.0, "Valence, plasmon-like"), (284, 1.0, "C K"), (401, 1.0, "N K"), (540, 1.0, "O K")):
            if name in ("C K", "N K") and not self.nC:
                continue
            x = float(self.X(EE))
            m = int(np.argmin(abs(E - EE - (3 if EE > 100 else 0))))
            top = float(self.Y(max(s[m], self.ymin * 1.5)))
            if EE < 100:
                top = min(top, float(self.Y(max(s.max(), self.ymin * 3)))) - 8
                dr.text((x * S, max(top, self.y1 + 34) * S), name, font=font(22 * S, True), fill=(60, 95, 160), anchor="lb")
            else:
                top = float(self.Y(6.0))
                dr.line([(x * S, top * S), (x * S, self.y0 * S)], fill=(60, 95, 160), width=S)
                dr.text((x * S, (top - 4) * S), name, font=font(22 * S, True), fill=(60, 95, 160), anchor="mb")
        dr.rectangle([(d - 560) * S, (self.y1 + 4) * S, (d - 544) * S, (self.y1 + 20) * S], fill=(96, 138, 196))
        dr.text(((d - 536) * S, (self.y1 + 12) * S), "drawn in this run", font=font(19 * S), fill=INK, anchor="lm")
        dr.rectangle([(d - 372) * S, (self.y1 + 4) * S, (d - 356) * S, (self.y1 + 20) * S], fill=(240, 110, 30))
        dr.text(((d - 348) * S, (self.y1 + 12) * S), "now", font=font(19 * S), fill=INK, anchor="lm")
        dr.line([((d - 296) * S, (self.y1 + 12) * S), ((d - 268) * S, (self.y1 + 12) * S)], fill=(170, 40, 25), width=2 * S)
        dr.text(((d - 260) * S, (self.y1 + 12) * S), "average of many runs", font=font(19 * S), fill=INK, anchor="lm")
        return np.asarray(im.resize((self.w, self.h), Image.LANCZOS))


def main():
    global P
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--layout", choices=["seven", "nine"], default="seven")
    ap.add_argument("--solvent", choices=["smooth", "none"], default="smooth", help="images of row 2 in the nine-panel layout")
    ap.add_argument("--defocus", type=float, default=20000.0, help="A, underfocus")
    ap.add_argument("--window", type=float, default=3.0, help="e/A^2 in the noisy images")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--bin", type=int, default=4)
    ap.add_argument("--title", default="")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--hold", type=int, default=1, help="video frames per saved frame")
    ap.add_argument("--still", type=int, help="write one frame as PNG instead")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max_dose", type=float)
    ap.add_argument("--out")
    a = ap.parse_args()
    nine = a.layout == "nine"
    ncol = 4 if nine else 3
    P = 540 if nine else 600
    W, H = ncol * P + (ncol + 1) * GAP, TOP + 2 * (LAB + P) + 14 + HIST
    W, H = W + W % 2, H + H % 2
    root = data_root()
    r = np.load(root / "runs" / f"{a.run}.npz", allow_pickle=True)
    R = {k: r[k] for k in r.files if k not in ("frames", "cold")}
    rows, box, npr = json.loads(str(R["rows"])), R["box"], int(R["n_protein"])
    dose = np.array([x["dose"] for x in rows])
    ks = [k for k in range(0, len(rows), a.every) if a.max_dose is None or dose[k] <= a.max_dose]
    if a.still is not None:
        ks = [k for k in ks if k <= a.still]
    hist = Histogram(R, W - 2 * GAP, HIST - 16)
    rng = np.random.default_rng(7)
    px = box[0] / a.n * a.bin
    out = root / "movies" / (a.out or a.run)
    mv = None if a.still is not None else Movie(str(out) + ".mp4", W, H, fps=a.fps, crf=18)
    lim, win, seen = None, [], set()
    todo = ks if a.still is None else [k for k in ks if dose[k] > dose[a.still] - a.window - 0.2 or k == 0]
    with ProcessPoolExecutor(a.workers, initializer=setup, initargs=(a.run, a.defocus, a.n, a.solvent if nine else None, P)) as ex:
        for k, (allatoms, alone, va, vp, imgs, info) in zip(todo, ex.map(frame, todo, chunksize=2)):
            if lim is None:                              # gray scales from the first frame, the same for all images
                s = imgs[0].std()
                lim = dict(va=(np.percentile(va, 1), np.percentile(va, 99.7)), vp=(0, max(np.percentile(vp, 99.5), 1)),
                           im=(imgs[0].mean() - 3.2 * s, imgs[0].mean() + 3.2 * s))
            i = ks.index(k)
            dd = dose[k] - (dose[ks[i - 1]] if i else 0.0)                     # electrons since the last frame
            if dd > 0:
                b = [x.reshape(a.n // a.bin, a.bin, a.n // a.bin, a.bin).mean((1, 3)) for x in imgs]
                win.append((dose[k], dd, [rng.poisson(x * dd * px * px) for x in b]))
            win = [w for w in win if w[0] > dose[k] - a.window + 1e-9]
            got = sum(w[1] for w in win)
            seen = set().union(*[set(rows[j]["done"]) for j in ks[:i + 1]]) if a.still is not None else seen | set(rows[k]["done"])
            if a.still is not None and k != todo[-1]:
                continue

            def noisy(j):
                if got <= 0:
                    return np.full((P, P, 3), 128, np.uint8)
                s = np.sqrt(1 / (min(a.window, max(got, 0.5)) * px * px))
                return show(sum(w[2][j] for w in win) / (got * px * px), 1 - 3 * s, 1 + 3 * s, nearest=True)

            um = f"{a.defocus / 1e4:g} µm defocus"
            last = f"last {min(a.window, got):.1f} e/Å²"
            bare = "Without the ice" if npr else "Fragments only"
            p_all, p_bare = (show(va, *lim["va"]), "Projected potential"), (show(vp, *lim["vp"]), "Projected potential without ice")
            clean = [show(x, *lim["im"]) for x in imgs]
            if nine:
                sol = "smooth solvent" if a.solvent == "smooth" else "no solvent"
                cells = [(allatoms, "Cell along the beam"), p_all, (clean[0], f"Noise-free image, {um}"), (noisy(0), f"Image with noise, {last}"),
                         (alone, bare), p_bare, (clean[1], f"Noise-free, {sol}"), (noisy(1), f"With noise, {sol}")]
            else:
                cells = [(allatoms, "Cell along the beam"), p_all, (clean[0], f"Noise-free image, {um}"),
                         (alone, bare), p_bare, (noisy(0), f"Image with noise, {um}, {last}")]
            cv = np.full((H, W, 3), 255, np.uint8)
            at = [(GAP + (j % ncol) * (P + GAP), TOP + LAB + (j // ncol) * (P + 14 + LAB)) for j in range(len(cells))]
            it = []
            for (x, y), (pic, lab) in zip(at, cells):
                cv[y:y + P, x:x + P] = pic
                it.append((x, y - 12, lab, 25, INK, "ls", True))
            lost = np.array([R["loss_E"][j] for j in sorted(seen)]) if seen else np.zeros(0)
            new = np.array([R["loss_E"][j] for j in rows[k]["done"]]) if rows[k]["t"] < 1000 else np.zeros(0)
            cv[H - HIST + 16:H, GAP:GAP + hist.w] = hist.draw(dose[k], lost, new)
            it.append((GAP, 52, f"{dose[k]:.1f} e/Å²", 46, RED, "ls", True))
            it.append((GAP + 250, 52, a.title, 34, INK, "ls", True))
            sub = f"{len(seen)} energy losses from {dose[k] * box[0] * box[1]:,.0f} beam electrons at 300 kV, {box[2] / 10:.1f} nm thick cell, 90 K"
            it.append((GAP + 250, 84, sub, 22, GREY, "ls", False))
            x = W - GAP
            for s, pretty, cc in reversed(SPECIES):
                if info["count"].get(s):
                    t = f"{info['count'][s]} {pretty}"
                    it.append((x, 52, t, 26, tuple(int(230 * q) for q in cc), "rs", True))
                    x -= 24 + 14.5 * len(t)
            if npr:
                cut = f"chain in {info['pieces']} pieces, " if info["pieces"] > 1 else ""
                it.append((W - GAP, 84, f"protein: {cut}{info['lost']} atoms lost, heavy atoms moved {info['rms']:.1f} Å rms", 22, GREY, "rs", False))
            bar = int(10 * P / box[0])
            for j, (x, y) in enumerate(at):
                cv[y + P - (52 if j == 0 else 26):y + P - 12, x + P - 24 - bar:x + P - 10] = 255
                cv[y + P - 22:y + P - 16, x + P - 17 - bar:x + P - 17] = INK
            it.append((at[0][0] + P - 17 - bar // 2, at[0][1] + P - 30, "1 nm", 20, INK, "ms", True))
            cv = text(cv, it)
            if mv is None:
                from PIL import Image
                Image.fromarray(cv).save(f"{out}_{k}.png")
                print(f"{out}_{k}.png")
            else:
                mv.add(cv, repeat=a.fps if k == ks[0] else (2 * a.fps if k == ks[-1] else a.hold))
    if mv is not None:
        mv.close()
        print(f"{out}.mp4", len(ks), "frames to", dose[ks[-1]], "e/A^2")


if __name__ == "__main__":
    main()
