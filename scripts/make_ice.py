"""Amorphous ice by quenching flexible SPC/Fw water at fixed density. Writes boxes/ice_<L>_s<seed>.npz. Equilibrate it
with the potential of the beam run by make_cell.py --protein (no names) --ice ice_<L>_s<seed>."""
import argparse
import time

import numpy as np
import torch

from emdamage.icebox import water_block
from emdamage.potentials.spcfw import SPCFw, run_langevin
from emdamage.units import ICE_DENSITY, data_root

ap = argparse.ArgumentParser()
ap.add_argument("--L", type=float, default=30.0)
ap.add_argument("--density", type=float, default=ICE_DENSITY)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--liquid_ps", type=float, default=15.0)
ap.add_argument("--quench_ps", type=float, default=20.0)
ap.add_argument("--device", default="cpu", help="cpu, cuda or mps")
a = ap.parse_args()
p = water_block([a.L] * 3, a.density, a.seed)
n = len(p) // 3
pos = torch.tensor(p, dtype=torch.float32, device=a.device)
pot = SPCFw(n, [a.L] * 3, device=a.device)
t = time.time()
pos, v, _ = run_langevin(pot, pos, np.full(2000, 300.0), dt=0.2, gamma=0.1, seed=a.seed)
T = np.concatenate([np.full(int(a.liquid_ps * 1000), 300.0), np.linspace(300, 90, int(a.quench_ps * 1000)), np.full(2000, 90.0)])
pos, v, _ = run_langevin(pot, pos, T, dt=1.0, gamma=0.005, vel=v, seed=a.seed + 1, log=5000)
f = data_root() / "boxes" / f"ice_{a.L:g}_s{a.seed}.npz"
f.parent.mkdir(parents=True, exist_ok=True)
np.savez(f, pos=pos.cpu().numpy(), vel=v.cpu().numpy(), Z=np.tile([8, 1, 1], n), box=np.array([a.L] * 3), density=a.density)
print(f, n, "molecules", round(time.time() - t), "s")
