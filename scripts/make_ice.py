"""Amorphous ice, from one of two starts. Writes boxes/<out>.npz. Equilibrate it with the potential of the beam run.

Default: quench flexible SPC/Fw water at fixed density. Cooling in picoseconds leaves the diffraction ring near 3.4 A.
--network file.npz: oxygens of a four-fold network (positions, nbrs, cell), with H added by the ice rules, then a short
SPC/Fw run at 90 K that removes strain. Good networks keep the ring near the 3.7 A of low-density amorphous ice."""
import argparse
import time

import numpy as np
import torch

from emdamage.icebox import protons_on_network, water_block
from emdamage.potentials.spcfw import SPCFw, run_langevin
from emdamage.units import ICE_DENSITY, data_root

ap = argparse.ArgumentParser()
ap.add_argument("--L", type=float, default=30.0)
ap.add_argument("--density", type=float, default=ICE_DENSITY)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--liquid_ps", type=float, default=15.0)
ap.add_argument("--quench_ps", type=float, default=20.0)
ap.add_argument("--network")
ap.add_argument("--relax_ps", type=float, default=2.0, help="SPC/Fw time at 90 K after --network")
ap.add_argument("--out")
ap.add_argument("--device", default="cpu", help="cpu, cuda or mps")
a = ap.parse_args()
t = time.time()
if a.network:
    d = np.load(a.network)
    box = d["cell"].astype(float)
    p = protons_on_network(d["positions"].astype(float), d["nbrs"], box, a.seed)
    out = a.out or "ice_network"
else:
    box = np.array([a.L] * 3)
    p = water_block(box, a.density, a.seed)
    out = a.out or f"ice_{a.L:g}_s{a.seed}"
n = len(p) // 3
pos, v = torch.tensor(p, dtype=torch.float32, device=a.device), None
pot = SPCFw(n, box, device=a.device)
if a.network:
    plan = [(np.full(3000, 90.0), 0.1, 1.0), (np.full(int(a.relax_ps * 2000), 90.0), 0.5, 0.02)]
else:
    T = np.concatenate([np.full(int(a.liquid_ps * 1000), 300.0), np.linspace(300, 90, int(a.quench_ps * 1000)), np.full(2000, 90.0)])
    plan = [(np.full(2000, 300.0), 0.2, 0.1), (T, 1.0, 0.005)]
for k, (T, dt, gamma) in enumerate(plan):
    pos, v, _ = run_langevin(pot, pos, T, dt=dt, gamma=gamma, vel=v, seed=a.seed + k, log=5000 if k else None)
f = data_root() / "boxes" / f"{out}.npz"
f.parent.mkdir(parents=True, exist_ok=True)
np.savez(f, pos=pos.cpu().numpy(), vel=v.cpu().numpy(), Z=np.tile([8, 1, 1], n), box=box)
print(f, n, "molecules", round(time.time() - t), "s")
