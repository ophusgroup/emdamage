"""Simulate beam damage in a box.

Usage: run_beam.py --box ubq_66 --dose 20 --out my_run

The model "events" includes ionization, excitation, secondary electrons, and radicals. The model
"heat" gives --E eV of heat to the --natoms atoms nearest to each loss. The model "control" runs
the same steps without energy.
"""

import argparse

import numpy as np

from emdamage.events import losses
from emdamage.scene import Scene
from emdamage.simulate import BeamDamage
from emdamage.units import data_root

ap = argparse.ArgumentParser()
ap.add_argument("--box", default="ubq_66", help="name in boxes/, or a path")
ap.add_argument("--model", choices=["events", "heat", "control"], default="events")
ap.add_argument("--dose", type=float, default=20.0, help="e/A^2")
ap.add_argument("--E", type=float, default=30.0, help="eV per loss in the heat model")
ap.add_argument("--no_knock_on", action="store_true", help="leave out elastic collisions")
ap.add_argument("--natoms", type=int, default=24)
ap.add_argument("--potential", default="so3lr-tauri-m")
ap.add_argument("--T", type=float, default=90.0)
ap.add_argument("--hot", type=float, default=1100.0)
ap.add_argument("--cool", type=float, default=300.0)
ap.add_argument("--ion_fs", type=float, default=300.0, help="fs until electrons return")
ap.add_argument("--settle", type=float, default=1000.0, help="fs at --T before the first round")
ap.add_argument("--dt_max", type=float, default=0.5, help="largest time step, fs")
ap.add_argument("--dx_max", type=float, default=0.05, help="largest motion per step, A")
ap.add_argument(
    "--cold",
    type=float,
    default=400.0,
    help="fs of relaxation at 0 K for positions without thermal motion",
)
ap.add_argument("--dsep", type=float, default=18.0)
ap.add_argument(
    "--ahead", type=float, default=2.0, help="e/A^2 of coming losses that a round may draw from"
)
ap.add_argument(
    "--free_radius", type=float, help="atoms farther than this (A) from every site stand still"
)
ap.add_argument(
    "--check", type=float, default=40.0, help="fs between searches for radicals that meet"
)
ap.add_argument(
    "--frame_step",
    type=float,
    help="e/A^2: save one relaxed frame per step instead of three per round",
)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max_rounds", type=int)
ap.add_argument("--save", type=int, default=10, help="rounds between writes of the run file")
ap.add_argument("--resume", action="store_true", help="go on from the last write of this run")
ap.add_argument("--out", required=True)
a = ap.parse_args()
(data_root() / "runs").mkdir(parents=True, exist_ok=True)
scene = Scene(a.box, a.potential, T=a.T, seed=a.seed)
scene.md.lim = (a.dt_max, 0.02, a.dx_max)
sim = BeamDamage(
    scene,
    losses(a.model, a.E, not a.no_knock_on),
    a.dose,
    data_root() / "runs" / f"{a.out}.npz",
    seed=a.seed,
    hot=a.hot,
    cool=a.cool,
    ion_fs=a.ion_fs,
    cold=a.cold,
    dsep=a.dsep,
    ahead=a.ahead,
    heat_atoms=a.natoms,
    free_radius=a.free_radius,
    check=a.check,
    settle=a.settle,
    frame_step=a.frame_step,
    resume=a.resume,
)
print(
    f"{len(sim.sc.Z)} atoms, {len(sim.loss['loss_E'])} losses to {a.dose} e/A^2 ({np.isin(sim.loss['loss_kind'], ['protein', 'CK', 'NK']).sum()} in protein, {(sim.loss['loss_kind'] == 'knock-on').sum()} knock-on), {sim.n_site} sites, "
    f"{sim.n_unit} units of work",
    flush=True,
)
sim.run(a.max_rounds, save=a.save)
print("done")
