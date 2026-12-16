"""Four-fold network of oxygens for low-density amorphous ice, by bond switching in the ATOMODE package (imports as tricor).

The steps and settings are those of the 44 A reference box: a diamond lattice is melted and cooled by bond switches with a
Keating energy, then pairs that came close without a bond are pushed apart, and the box is scaled to the density.
Writes boxes/net_<out>.npz with positions, nbrs (N, 4) and cell, for make_ice.py --network. The box is about 6.34 A times --cells.
Takes about 6 minutes per 1000 molecules on one core.
"""
import argparse
import time

import numpy as np
from tricor.crn import Keating, Network, WWWAnnealer, build_crn, calibrate_t_melt

from emdamage.units import data_root, water_per_A3

ap = argparse.ArgumentParser()
ap.add_argument("--cells", type=int, default=8, help="diamond cells per side, 8 molecules each")
ap.add_argument("--density", type=float, default=0.94)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--quick", action="store_true", help="skip the last search for better bonds, which takes most of the time")
ap.add_argument("--out", required=True)
a = ap.parse_args()
t = time.time()
net = Network.from_diamond(a.cells)
t_melt = calibrate_t_melt(net, rng=np.random.default_rng(0))
print(f"{net.n} molecules, melts at {t_melt:.3f} eV, {time.time() - t:.0f} s", flush=True)


def report(ev):
    print({k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in ev.items()}, f"{time.time() - t:.0f} s", flush=True)


ann, _ = build_crn(net, t_max=t_melt, rng=np.random.default_rng(a.seed), on_event=report, structured_quench=not a.quick)
net = Network(ann.net.pos, ann.net.nbrs, ann.net.L, Keating(angle_mode="tetrahedral"))
d = net.pot.d
ann = WWWAnnealer(net, T=0.0, rng=np.random.default_rng(11))
n = ann.repair_close_pairs(r_close=0.92 * d)
ann.global_quench(iters=8000, fmax_stop=1e-6, k_rep=20.0, r_rep=1.12 * d)
s = (net.n / water_per_A3(a.density)) ** (1 / 3) / float(net.L[0])
box = net.L * s
f = data_root() / "boxes" / f"net_{a.out}.npz"
np.savez(f, positions=np.mod(net.pos * s, box), nbrs=net.nbrs, cell=box, density=a.density, seed=a.seed)
print(f"{f}: {net.n} molecules, box {box.round(2)}, energy {net.energy_per_atom():.4f} eV per atom, {n} close pairs rewired, {time.time() - t:.0f} s")
