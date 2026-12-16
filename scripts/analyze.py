"""Compare beam runs with measurements.

Usage: analyze.py run1 run2 --control control_run

For each run we print the motion of the water molecules, the fading of the field at 3.7 A, the
chemical yields, and the dose at which the structure factors of the protein fall to 1/e.
"""

import argparse
import json
from collections import Counter

import numpy as np

from emdamage.analysis import Run, correlation, fade_rate, structure_factor_kept, superpose
from emdamage.tracks import LossTables

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--control")
a = ap.parse_args()
stop = LossTables().stop
base = 0.0
if a.control:
    m = (Run(a.control).moved()[1:] ** 2).sum(-1).mean(1)
    base = m.mean()
    print(
        f"control {a.control}: mean squared displacement of O {base:.3f} A^2, constant to {m.std():.3f}"
    )
for name in a.runs:
    r = Run(name)
    b = 0.0 if r.still else base
    u, d = r.moved(), r.dose
    m, D = (u**2).sum(-1), d[-1]
    print(
        f"\n== {name}: {D:.2f} e/A^2, {len(d) - 1} rounds, losses {r.losses()}, positions {'relaxed at 0 K' if r.still else 'with thermal motion'}"
    )
    print(
        f"water: {(m[-1].mean() - b) / D:.2f} A^2 per e/A^2 summed over axes (slope {np.polyfit(d[1:], m[1:].mean(1), 1)[0]:.2f}); measured 1.11"
    )
    print(
        f"       field at 3.7 A fades at {fade_rate(d, correlation(u, 3.7)):.2f} per e/A^2; measured 0.53 from the ice ring"
    )
    s = np.sort(m[-1])[::-1]
    print(
        f"       10% of the molecules hold {s[: len(s) // 10].sum() / s.sum():.2f} of the mean square; median {np.sqrt(np.median(s)):.2f} A"
    )
    E, c = D * stop * r.box.prod(), r.species(-1)
    print(
        f"per 100 eV of {E:.0f} eV: "
        + ", ".join(
            f"{k} {100 * c[k] / E:.2f}"
            for k in ("OH", "H2", "H2O2", "H3O", "H", "HO2", "O2")
            if c[k]
        )
    )
    if "reactions" in r.file.files:
        print(
            "   ",
            dict(Counter(x[0].split(" over")[0] for x in json.loads(str(r.file["reactions"])))),
        )
        print(
            f"    trapped electrons per 100 eV {100 * sum(q[3] < 0 for q in r.row[-1]['charges']) / E:.2f} (an input)"
        )
    if not r.n_protein:
        continue
    res = (20, 10, 7, 5, 4, 3)
    ref, w = r.pos[0][r.heavy].astype(float), r.Z[r.heavy].astype(float)
    y = [superpose(p[r.heavy].astype(float), ref) for p in r.pos]
    kept = np.array([[structure_factor_kept(x, ref, w, q) for q in res] for x in y])
    print("protein: dose, heavy atoms rms (A), structure factor kept at", res, "A")
    for k in np.unique(np.linspace(0, len(d) - 1, 9).astype(int)):
        print(
            f"   {d[k]:5.2f}  {np.sqrt(((y[k] - ref) ** 2).sum(1).mean()):.2f}   "
            + " ".join(f"{x:.2f}" for x in kept[k])
        )
    print(
        "   dose for 1/e of the intensity (e/A^2): "
        + ", ".join(f"{q} A: {1 / (2 * fade_rate(d, kept[:, j])):.1f}" for j, q in enumerate(res))
        + "  (measured 4.3 at 3 A, 9.1 at 7 A, 39 at 20 A)"
    )
    if "co2" in r.row[-1]:
        print(f"   {r.row[-1]['co2']} carboxylates lost CO2")
