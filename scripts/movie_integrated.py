"""Movie of a beam run that shows how images build up and fade while the damage grows.

Row 1: the cell along the beam, its projected potential, the integrated image without noise, and the same after CTF correction.
Row 2: the same without the ice, and with counting noise. Below: energy losses, and how well both corrected images match the
undamaged protein.

Integrated means: summed over all electrons since the start, as a detector would. Each step uses the relaxed structure
at its dose, since the beam finds a relaxed specimen: losses this close to each other are milliseconds apart.
Images come from multislice in a field three times as wide as the cell, with ice around it, and are filtered to --res.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import movie as base
import numpy as np
from movie import GAP, GREY, INK, LAB, PCOL, PRAD, RED, SPECIES, TOP, Histogram
from PIL import Image, ImageDraw

from emdamage.render import Movie, font, spheres, text
from emdamage.units import data_root

P, BOTTOM = 540, 400
BLUE, ORANGE = (40, 95, 170), (215, 105, 20)


def setup(run, defocus, ice, charges):
    global R, FR, ROWS, SHIFT, WF, Q
    import torch
    torch.set_num_threads(1)
    from emdamage.imaging import Optics, WideField
    f = np.load(data_root() / "runs" / f"{run}.npz", allow_pickle=True)
    R = {k: f[k] for k in f.files if k not in ("frames", "cold")}
    FR, ROWS, Q = f["frames"], json.loads(str(R["rows"])), charges
    n = int(R["n_protein"])
    SHIFT = R["box"] / 2 - FR[0][:n].mean(0)
    WF = WideField(R["box"], np.load(data_root() / "boxes" / f"{ice}.npz"), optics=Optics(defocus_A=defocus))


def frame(k):
    from emdamage.species import NICE, molecules
    Z, box, npr = R["Z"], R["box"], int(R["n_protein"])
    p = FR[k].astype(float) + SHIFT
    ids, names = molecules(p, Z, box)
    nm = np.array([NICE.get(x, x) for x in names])
    nm[nm == "C1O2"] = "CO2"
    count = dict(zip(*[x.tolist() for x in np.unique(nm, return_counts=True)]))
    chain = np.flatnonzero(np.bincount(ids[:npr][Z[:npr] > 1], minlength=len(nm)) >= 20)
    prot = np.isin(ids, chain)
    frag = np.isin(ids, np.unique(ids[:npr][Z[:npr] == 6])) & ~prot
    w = p.copy()
    w[npr:] = np.mod(p[npr:], box)
    col = np.where((Z == 8)[:, None], [0.62, 0.76, 0.92], [0.88, 0.92, 0.97])
    rad, glow = np.where(Z == 8, 0.46, 0.28), np.full(len(Z), 0.25)
    for z in PCOL:
        m = (prot | frag) & (Z == z)
        col[m], rad[m] = PCOL[z], PRAD[z]
    glow[prot | frag] = 0.0
    col[frag] = 0.45 * col[frag] + 0.55 * np.array([0.05, 0.60, 0.35])
    few = prot | frag
    for s, _, c in SPECIES:
        m = (nm[ids] == s) & ~prot
        col[m], glow[m], rad[m] = c, 1.0, np.where(Z[m] == 1, 0.7, 1.05)
        few |= m
    c, solute = w - box / 2, prot | frag
    q = np.array(ROWS[k].get("charges") or np.zeros((0, 4)), float).reshape(-1, 4)
    q[:, :3] = np.mod(q[:, :3] + SHIFT, box)
    count["e-"] = int((q[:, 3] < 0).sum())
    sc = P / box[0]
    cell = spheres(c, rad, col, P, P, sc, (0, 0, 0), glow=glow)
    bare = spheres(c[few], np.where(solute[few], rad[few], 0.75 * rad[few]), col[few], P, P, sc, (0, 0, 0), glow=np.where(solute[few], 0.0, 0.35))
    shift = np.append(WF.cell[:2] * WF.at, 0.0)
    wide = np.concatenate([w + shift, WF.pos]), np.concatenate([Z, WF.Z])
    va = WF.im.projected(*wide).astype(np.float32)
    vp = WF.im.projected(w[solute] + shift, Z[solute], smooth=True).astype(np.float32)
    return cell, bare, va, vp, WF.image(w, Z, q if Q else None), dict(count=count, pieces=len(chain), lost=int(npr - prot[:npr].sum()))


def curve(x, ys, xmax, w, h):
    """Match of the images to the undamaged protein against dose."""
    S = 2
    im = Image.new("RGB", (w * S, h * S), "white")
    d = ImageDraw.Draw(im)
    x0, x1, y0, y1 = 84 * S, (w - 20) * S, (h - 62) * S, 50 * S
    X, Y = lambda v: x0 + v / xmax * (x1 - x0), lambda v: y0 - np.clip(v, 0, 1) * (y0 - y1)
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        d.line([(x0, Y(v)), (x1, Y(v))], fill=(232, 234, 238), width=S)
        d.text((x0 - 8 * S, Y(v)), f"{v:g}", font=font(19 * S), fill=GREY, anchor="rm")
    step = next(s for s in (0.5, 1, 2, 5, 10, 20, 50) if xmax / s <= 8)
    for v in np.arange(0, xmax + 1e-6, step):
        d.text((X(v), y0 + 10 * S), f"{v:g}", font=font(19 * S), fill=GREY, anchor="ma")
    d.line([(x0, y0), (x1, y0)], fill=INK, width=2 * S)
    d.text((x0, 8 * S), "Match to the undamaged protein", font=font(22 * S, True), fill=INK, anchor="la")
    d.text(((x0 + x1) / 2, (h - 2) * S), "Dose (e/Å²)", font=font(22 * S), fill=INK, anchor="mb")
    for (y, c, name), top in zip(ys, (0, 1)):
        pts = [(X(a), Y(b)) for a, b in zip(x, y) if np.isfinite(b)]
        if len(pts) > 1:
            d.line(pts, fill=c, width=4 * S)
        if pts:
            a, b = pts[-1]
            d.ellipse([a - 6 * S, b - 6 * S, a + 6 * S, b + 6 * S], fill=c)
        d.text((x1 - (0 if top else 130 * S), 12 * S), name, font=font(20 * S, True), fill=c, anchor="ra")
    return np.asarray(im.resize((w, h), Image.LANCZOS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--defocus", type=float, default=20000.0, help="A, underfocus")
    ap.add_argument("--res", type=float, default=7.0, help="A, filter of all images: half amplitude at this resolution")
    ap.add_argument("--ice", default="ice_50_s0", help="box of pure ice that fills the field around the cell")
    ap.add_argument("--charges", action="store_true", help="add the fields of ions and trapped electrons")
    ap.add_argument("--title", default="")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--hold", type=int, default=5, help="video frames per step")
    ap.add_argument("--stills", type=float, nargs="*", help="write PNGs at these doses instead")
    ap.add_argument("--max_dose", type=float)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out")
    a = ap.parse_args()
    from emdamage.imaging import Optics, WideField
    W, H = 4 * P + 5 * GAP, TOP + 2 * (LAB + P) + 14 + BOTTOM
    W, H = W + W % 2, H + H % 2
    root = data_root()
    f = np.load(root / "runs" / f"{a.run}.npz", allow_pickle=True)
    R = {k: f[k] for k in f.files if k not in ("frames", "cold")}
    rows, box = json.loads(str(R["rows"])), R["box"]
    ks = [k for k, x in enumerate(rows) if (k == 0 or x["t"] > 1000 or x.get("settled")) and (a.max_dose is None or x["dose"] <= a.max_dose)]
    if a.stills:
        ks = [k for k in ks if rows[k]["dose"] <= max(a.stills) + 0.1]
    dose = np.array([rows[k]["dose"] for k in ks])
    shots = {int(abs(dose - s).argmin()) for s in a.stills} if a.stills else set()
    wf = WideField(box, np.load(root / "boxes" / f"{a.ice}.npz"), optics=Optics(defocus_A=a.defocus))
    hist = Histogram(R, int(0.64 * W), BOTTOM - 16)
    rng, px2 = np.random.default_rng(7), float(wf.im.dx.prod())
    out = root / "movies" / (a.out or f"{a.run}_integrated")
    mv = None if a.stills else Movie(str(out) + ".mp4", W, H, fps=a.fps, crf=16)
    base.P = P
    total = counts = last = lim = ref = None
    seen, good, noisy_good, sign = set(), [], [], 1.0

    def cut(x):
        return wf.low_pass(x, a.res)[wf.crop]

    def match(x):
        return float(np.corrcoef(x.ravel(), ref.ravel())[0, 1])

    blank = np.full((P, P, 3), 128, np.uint8)
    with ProcessPoolExecutor(a.workers, initializer=setup, initargs=(a.run, a.defocus, a.ice, a.charges)) as ex:
        for i, (cell, bare, va, vp, img, info) in enumerate(ex.map(frame, ks)):
            D, dd = dose[i], dose[i] - dose[i - 1] if i else 0.0
            for k in range(ks[i - 1] + 1 if i else 0, ks[i] + 1):
                seen |= set(rows[k]["done"])
            if i == 0:
                total, counts, clean = np.zeros_like(img, float), np.zeros(img.shape), img
            else:
                total += 0.5 * (img + last) * dd
                counts += rng.poisson(0.5 * (img + last) * dd * px2)
                clean = total / D
            last = img
            fixed = wf.correct(clean)
            c_img, c_fix, v_all, v_one = cut(clean / clean.mean()), cut(fixed), cut(va), cut(vp)
            if i == 0:
                ref = v_one
                sign = np.sign((c_fix * (ref - ref.mean())).sum())
                s = c_img.std()
                lim = dict(v=(np.percentile(v_all, 1), v_all.max()), one=(0.0, ref.max()), im=(1 - 3.2 * s, 1 + 3.2 * s),
                           fix=tuple(np.percentile(sign * c_fix, [2, 99.9])))
            good.append(match(sign * c_fix))
            if counts.sum() > 0:
                n_img = cut(counts / counts.mean())
                n_fix = sign * cut(wf.correct(counts))
                noisy_good.append(match(n_fix))
            else:
                n_img = n_fix = None
                noisy_good.append(np.nan)
            if a.stills and i not in shots:
                continue
            # noisy panels keep the gray scale of the clean ones, widened while noise dominates
            def wide(x, lo, hi):
                k = max(1.0, x.std() / c_img.std() if lo > 0 and hi < 2 else x.std() / c_fix.std())
                m = x.mean()
                return base.show(x, m + (lo - (lo + hi) / 2) * k, m + (hi - (lo + hi) / 2) * k)

            um = f"{a.defocus / 1e4:g} µm defocus"
            cells = [(cell, "Cell along the beam"), (base.show(v_all, *lim["v"]), "Projected potential, instantaneous"),
                     (base.show(c_img, *lim["im"]), f"Integrated noise-free signal, {um}"),
                     (base.show(sign * c_fix, *lim["fix"]), "Integrated noise-free, CTF corrected"),
                     (bare, "Without the ice"), (base.show(v_one, *lim["one"]), "Protein only, instantaneous potential"),
                     (blank if n_img is None else wide(n_img, *lim["im"]), f"Integrated noisy signal, {um}"),
                     (blank if n_fix is None else wide(n_fix, *lim["fix"]), "Integrated noisy, CTF corrected")]
            cv = np.full((H, W, 3), 255, np.uint8)
            at = [(GAP + (j % 4) * (P + GAP), TOP + LAB + (j // 4) * (P + 14 + LAB)) for j in range(8)]
            it = []
            for (x, y), (pic, lab) in zip(at, cells):
                cv[y:y + P, x:x + P] = pic
                it.append((x, y - 12, lab, 24, INK, "ls", True))
                if pic is blank:
                    it.append((x + P // 2, y + P // 2, "no electrons yet", 26, (235, 235, 235), "mm", False))
            E = np.array([R["loss_E"][j] for j in sorted(seen)]) if seen else np.zeros(0)
            h = hist.draw(D, E, np.zeros(0))
            cv[H - BOTTOM + 16:H, GAP:GAP + hist.w] = h
            w2 = W - 3 * GAP - hist.w
            cv[H - BOTTOM + 16:H, W - GAP - w2:W - GAP] = curve(
                dose[:i + 1], [(good, BLUE, "no noise"), (noisy_good, ORANGE, "noisy")], max(dose[-1], 1), w2, BOTTOM - 16)
            it += [(GAP, 52, f"{D:.1f} e/Å²", 46, RED, "ls", True), (GAP + 270, 52, a.title, 34, INK, "ls", True),
                   (GAP + 270, 84, f"{D * box[0] * box[1]:,.0f} beam electrons at 300 kV, {len(seen):,} energy losses, {box[2] / 10:.1f} nm of ice at 90 K, "
                    f"images filtered to {a.res:g} Å", 22, GREY, "ls", False)]
            shown = [s for s in SPECIES if s[0] in ("OH", "H2", "H3O", "H2O2", "CO2", "e-")]
            for j, (s, pretty, c) in enumerate(reversed(shown)):        # fixed places, so that only the numbers change
                it.append((W - GAP - 120 * j, 52, f"{info['count'].get(s, 0)} {pretty}", 24, tuple(int(230 * q) for q in c), "rs", True))
            txt = f"chain in {info['pieces']} pieces, " if info["pieces"] > 1 else ""
            it.append((W - GAP, 84, f"protein: {txt}{info['lost']} atoms lost", 22, GREY, "rs", False))
            bar = int(10 * P / box[0])
            for j, (x, y) in enumerate(at):
                cv[y + P - (52 if j == 0 else 26):y + P - 12, x + P - 24 - bar:x + P - 10] = 255
                cv[y + P - 22:y + P - 16, x + P - 17 - bar:x + P - 17] = INK
            it.append((at[0][0] + P - 17 - bar // 2, at[0][1] + P - 30, "1 nm", 20, INK, "ms", True))
            cv = text(cv, it)
            if mv is None:
                Image.fromarray(cv).save(f"{out}_{D:.0f}.png")
                print(f"{out}_{D:.0f}.png: dose {D:.2f}, match without noise {good[-1]:.2f}, noisy {noisy_good[-1]:.2f}", flush=True)
            else:
                mv.add(cv, repeat=a.fps if i == 0 else (2 * a.fps if i == len(ks) - 1 else a.hold))
    if mv is not None:
        mv.close()
        print(f"{out}.mp4: {len(ks)} steps to {dose[-1]:.2f} e/A^2; match without noise {good[0]:.2f} to {good[-1]:.2f}, noisy best "
              f"{np.nanmax(noisy_good):.2f} at {dose[int(np.nanargmax(noisy_good))]:.1f} e/A^2, last {noisy_good[-1]:.2f}")


if __name__ == "__main__":
    main()
