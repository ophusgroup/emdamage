"""Protein (or none) in amorphous ice, equilibrated and quenched with SO3LR.

The box is filled with copies of an ice box, water that touches the protein or overlaps at the seams is
removed, and the number of molecules is set from the ice density and the protein's volume
(0.73 cm3/g, a standard value). Then: relax, hold at 300 K, cool to --T.

Ice from a network must not melt: use --shell 5 to hold only the protein and the water within 5 A of it at 300 K while the
rest stands still, and --cool_from 130. Without a protein: --hold_ps 0 --cool_from 130. The box is that of --ice if no --L is given.
Needs no PyTorch: the ring of the ice is measured by scripts/check_ice.py.
"""
import argparse
import time

import numpy as np
from scipy.spatial import cKDTree

from emdamage.potentials.so3lr import Dynamics, So3
from emdamage.species import census
from emdamage.units import MASS, data_root

ap = argparse.ArgumentParser()
ap.add_argument("--protein", nargs="*", default=["ubiquitin"])
ap.add_argument("--L", type=float, nargs=3)
ap.add_argument("--ice", default="ice_50_s0")
ap.add_argument("--density", type=float, default=0.94)
ap.add_argument("--hold_ps", type=float, default=8.0)
ap.add_argument("--shell", type=float, help="A: only water this close to the protein moves during the hold at 300 K")
ap.add_argument("--cool_from", type=float, default=300.0, help="K, start of the cooling")
ap.add_argument("--quench_ps", type=float, default=10.0)
ap.add_argument("--T", type=float, default=90.0)
ap.add_argument("--model", default="so3lr-tauri-m")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()
root = data_root()
rng = np.random.default_rng(a.seed)
ice = np.load(root / "boxes" / f"{a.ice}.npz")
B = ice["box"].astype(float)
L = np.array(a.L) if a.L else B
whole = np.allclose(L, B)                        # the box of the ice as it is: no seams
pp, pz, meta, mass = np.zeros((0, 3)), np.zeros(0, int), [], 0.0
for k, name in enumerate(a.protein):
    d = np.load(root / "proteins" / f"{name}.npz")
    x = d["pos"] - d["pos"].mean(0)
    w, v = np.linalg.eigh(x.T @ x)
    x = x @ v * np.array([1, 1, np.linalg.det(v)])
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    x = x @ q
    for _ in range(2000):                        # one protein in the middle, more at random without overlap
        c = L / 2 if len(a.protein) == 1 else rng.random(3) * L
        y = x + c
        if len(pp) == 0 or cKDTree(np.mod(pp, L), boxsize=L).query(np.mod(y, L))[0].min() > 8:
            break
    else:
        raise SystemExit("no room for the proteins")
    meta += [(k, str(s), int(i), str(n)) for s, i, n in zip(d["res"], d["res_id"], d["name"])]
    mass += sum(MASS[int(z)] for z in d["Z"])
    pp, pz = np.concatenate([pp, y]), np.concatenate([pz, d["Z"]])
vol = L.prod() - 0.73 * mass / 0.602214
nw = int(round(vol * a.density * 0.602214 / 18.015))
m = ice["pos"].astype(float).reshape(-1, 3, 3)
m = m - B * np.floor(m[:, :1] / B)
reps = np.ceil(L / B).astype(int)
m = np.concatenate([m + B * np.array([i, j, k]) for i in range(reps[0]) for j in range(reps[1]) for k in range(reps[2])])
m = m[(m[:, 0] < L).all(1)]
if len(pp):
    t = cKDTree(np.mod(pp, L), boxsize=L)
    d = t.query(np.mod(m.reshape(-1, 3), L))[0].reshape(-1, 3)
    m = m[(d[:, 0] > 2.6) & (d[:, 1:] > 1.7).all(1)]
while not whole:                                 # overlaps at the seams
    pr = cKDTree(np.mod(m[:, 0], L), boxsize=L).query_pairs(2.45, output_type="ndarray")
    if len(pr) == 0:
        break
    c = np.bincount(pr.ravel(), minlength=len(m))
    m = np.delete(m, np.argmax(c + rng.random(len(m)) * 0.5), axis=0)
print(f"{len(m)} molecules placed, {nw} wanted at {a.density} g/cm3 outside the protein", flush=True)
if len(m) > nw:
    if len(pp):                                  # those that touch the protein most, so that the ice stays whole
        order = np.argsort(cKDTree(np.mod(pp[pz > 1], L), boxsize=L).query(np.mod(m[:, 0], L))[0])
    else:
        order = rng.permutation(len(m))
    m = np.delete(m, order[:len(m) - nw], axis=0)
elif len(m) < nw:                                # add at the largest gaps
    for _ in range(nw - len(m)):
        heavy = np.concatenate([np.mod(m[:, 0], L), np.mod(pp[pz > 1], L)])
        x = rng.random((20000, 3)) * L
        g = cKDTree(heavy, boxsize=L).query(x)[0]
        u = rng.normal(size=(2, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        u[1] -= 0.75 * (u[1] @ u[0]) * u[0]
        u[1] /= np.linalg.norm(u[1])
        o = x[g.argmax()]
        m = np.concatenate([m, np.array([[o, o + 0.96 * u[0], o + 0.96 * u[1]]])])
pos = np.concatenate([pp, m.reshape(-1, 3)])
Z = np.concatenate([pz, np.tile([8, 1, 1], len(m))]).astype(int)
print(f"{len(Z)} atoms, {len(pz)} of them protein, box {L}", flush=True)
s = So3(Z, pos, L, model=a.model)
mass = np.array([MASS[int(z)] for z in Z])[:, None]
md = Dynamics(s, pos, np.zeros_like(pos), T=90, gamma=1.0, dx_max=0.02, seed=a.seed)      # overdamped: removes clashes
t = time.time()
for k in range(10):
    md.run(20.0 * (k + 1))
first = np.asarray(md.pos)
print(f"relaxed: E {float(md.e):.2f} eV, T {md.temperature():.0f} K, {time.time() - t:.0f} s; {census(np.asarray(md.pos), Z, L)}", flush=True)
md.gamma, md.lim = 0.02, (0.6, 0.02, 0.08)
s.p_loop = {}
md.T = 300.0
t0 = md.time
if a.shell and len(pz):
    d = cKDTree(np.mod(pos[:len(pz)], L), boxsize=L).query(np.mod(m[:, 0], L))[0]
    near = np.concatenate([np.ones(len(pz), bool), np.repeat(d < a.shell, 3)])
    print(f"{near.sum()} atoms move during the hold, {(d < a.shell).sum()} water molecules among them", flush=True)
    md.set_free(near)
for k in range(int(a.hold_ps)):
    md.run(t0 + 1000 * (k + 1))
    print(f"300 K {k + 1} ps: T {md.temperature():.0f} K, E {float(md.e):.1f}, {time.time() - t:.0f} s", flush=True)
md.set_free()
t0 = md.time
nq = int(a.quench_ps * 10)
for k in range(nq):
    md.T = a.cool_from + (a.T - a.cool_from) * (k + 1) / nq
    md.run(t0 + 100 * (k + 1))
    if k % 20 == 19:
        print(f"cooling {0.1 * (k + 1):.1f} ps: T {md.temperature():.0f} K, {time.time() - t:.0f} s", flush=True)
t0 = md.time
for k in range(3):
    md.run(t0 + 1000 * (k + 1))
P = np.asarray(md.pos)
o = np.flatnonzero(Z == 8)[(pz == 8).sum():]
print(f"oxygens of the water moved {np.sqrt(((P - first)[o] ** 2).sum(1).mean()):.2f} A rms since the first relaxation")
print(f"final T {md.temperature():.1f} K, E {float(md.e):.2f}, {time.time() - t:.0f} s, {md.steps} steps; not water: {census(P, Z, L)}")
if len(pz):
    h = pz > 1
    A, C = pp[h] - pp[h].mean(0), P[:len(pz)][h] - P[:len(pz)][h].mean(0)
    U, _, V = np.linalg.svd(A.T @ C)
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ V))]) @ V
    print(f"protein heavy atoms: rms {np.sqrt(((A @ R - C) ** 2).sum(1).mean()):.2f} A from the crystal structure")
np.savez(root / "boxes" / f"{a.out}.npz", pos=P, vel=np.asarray(md.vel), Z=Z, box=L, n_protein=len(pz),
         chain=[x[0] for x in meta], res=[x[1] for x in meta], res_id=[x[2] for x in meta], name=[x[3] for x in meta], T=a.T)
print("done")
