"""Place proteins in amorphous ice and equilibrate the box with SO3LR.

We fill the box with copies of an ice box, remove water that overlaps with the protein, and set the
number of molecules from the density of the ice and the volume of the protein (0.73 cm^3/g). The
box is then relaxed, held at 300 K, and cooled to --T.

Ice made from a network should not melt. In this case use --shell 5, such that only the protein and
the water within 5 A of it move at 300 K, and --cool_from 130. The box size is that of --ice unless
--L is given.

A box larger than the ice is filled with pieces of it. Each piece is cut from another place and
turned or mirrored at random, such that no pattern repeats. The water within --shell of a seam also
moves at 300 K.
"""

import argparse
import time

import numpy as np
from scipy.spatial import cKDTree

from emdamage.species import census
from emdamage.units import MASS, data_root

ap = argparse.ArgumentParser()
ap.add_argument("--protein", nargs="*", default=["ubiquitin"])
ap.add_argument("--L", type=float, nargs=3)
ap.add_argument("--ice", default="ice_50_s0")
ap.add_argument("--density", type=float, default=0.94)
ap.add_argument("--keep_axes", action="store_true", help="do not turn the protein at random")
ap.add_argument("--no_md", action="store_true", help="write the box without any motion")
ap.add_argument("--hold_ps", type=float, default=8.0)
ap.add_argument(
    "--shell",
    type=float,
    help="A: only water this close to the protein or a seam moves during the hold at 300 K",
)
ap.add_argument("--cool_from", type=float, default=300.0, help="K, start of the cooling")
ap.add_argument("--quench_ps", type=float, default=10.0)
ap.add_argument("--end_ps", type=float, default=3.0, help="time at --T after the cooling")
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
whole = np.allclose(L, B)  # the box of the ice as it is: no seams
pp, pz, meta, mass = np.zeros((0, 3)), np.zeros(0, int), [], 0.0
for k, name in enumerate(a.protein):
    d = np.load(root / "proteins" / f"{name}.npz")
    x = d["pos"] - d["pos"].mean(0)
    if not a.keep_axes:
        w, v = np.linalg.eigh(x.T @ x)
        x = x @ v * np.array([1, 1, np.linalg.det(v)])
        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        x = x @ q
    for _ in range(2000):  # one protein in the middle, more at random without overlap
        c = L / 2 if len(a.protein) == 1 else rng.random(3) * L
        y = x + c
        if len(pp) == 0 or cKDTree(np.mod(pp, L), boxsize=L).query(np.mod(y, L))[0].min() > 8:
            break
    else:
        raise SystemExit("no room for the proteins")
    c = d["chain"] if "chain" in d else np.zeros(len(x), int)
    c = c + (1 + meta[-1][0] if meta else 0)
    meta += [
        (int(c), str(s), int(i), str(n)) for c, s, i, n in zip(c, d["res"], d["res_id"], d["name"])
    ]
    mass += sum(MASS[int(z)] for z in d["Z"])
    pp, pz = np.concatenate([pp, y]), np.concatenate([pz, d["Z"]])
vol = L.prod() - 0.73 * mass / 0.602214
nw = int(round(vol * a.density * 0.602214 / 18.015))
m = ice["pos"].astype(float).reshape(-1, 3, 3)
m = m - B * np.floor(m[:, :1] / B)
reps = np.ceil(L / B - 1e-6).astype(int)
tile, pieces = L / reps, []
for at in np.ndindex(*reps):
    q = m
    if not whole:  # another place and another orientation for every piece
        turn = np.eye(3)[rng.permutation(3)] * rng.choice([-1, 1], 3)
        q = m @ turn.T + rng.random(3) * B
        q = q - B * np.floor(q[:, :1] / B)
        q = q[(q[:, 0] < tile).all(1)]
    pieces.append(q + tile * np.array(at))
m = np.concatenate(pieces)
m = m[(m[:, 0] < L).all(1)]
if len(pp):
    t = cKDTree(np.mod(pp, L), boxsize=L)
    d = t.query(np.mod(m.reshape(-1, 3), L))[0].reshape(-1, 3)
    m = m[(d[:, 0] > 2.6) & (d[:, 1:] > 1.7).all(1)]
if not whole:  # overlaps at the seams: take out the molecule with the most of them
    pr = cKDTree(np.mod(m[:, 0], L), boxsize=L).query_pairs(2.45, output_type="ndarray")
    near = {}
    for i, j in pr.tolist():
        near.setdefault(i, set()).add(j)
        near.setdefault(j, set()).add(i)
    out = []
    while any(near.values()):
        i = max(near, key=lambda k: len(near[k]))
        for j in near.pop(i):
            near[j].discard(i)
        out.append(i)
    m = np.delete(m, out, axis=0)
print(
    f"{len(m)} molecules placed, {nw} wanted at {a.density} g/cm3 outside the protein", flush=True
)
if len(m) > nw:
    if len(pp):  # those that touch the protein most, so that the ice stays whole
        order = np.argsort(cKDTree(np.mod(pp[pz > 1], L), boxsize=L).query(np.mod(m[:, 0], L))[0])
    else:
        order = rng.permutation(len(m))
    m = np.delete(m, order[: len(m) - nw], axis=0)
elif len(m) < nw:  # add at the largest gaps
    while len(m) < nw:
        heavy = np.concatenate([np.mod(m[:, 0], L), np.mod(pp[pz > 1], L)])
        x = rng.random((20000, 3)) * L
        g = cKDTree(heavy, boxsize=L).query(x)[0]
        got = []
        for k in np.argsort(-g)[:2000]:
            far = [np.linalg.norm((x[k] - y + L / 2) % L - L / 2) > 6 for y in got]
            if all(far) and g[k] > g.max() - 0.2 and len(got) < nw - len(m):
                got.append(x[k])
        for o in got:
            u = rng.normal(size=(2, 3))
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            u[1] -= 0.75 * (u[1] @ u[0]) * u[0]
            u[1] /= np.linalg.norm(u[1])
            m = np.concatenate([m, np.array([[o, o + 0.96 * u[0], o + 0.96 * u[1]]])])
    print(f"the last molecule went into a gap of {g.max():.2f} A", flush=True)
pos = np.concatenate([pp, m.reshape(-1, 3)])
Z = np.concatenate([pz, np.tile([8, 1, 1], len(m))]).astype(int)
print(f"{len(Z)} atoms, {len(pz)} of them protein, box {L}", flush=True)


def save(pos, vel):
    """Write the box."""
    chain, res, res_id, name = zip(*meta) if meta else ([], [], [], [])
    np.savez(
        root / "boxes" / f"{a.out}.npz",
        pos=pos,
        vel=vel,
        Z=Z,
        box=L,
        n_protein=len(pz),
        chain=chain,
        res=res,
        res_id=res_id,
        name=name,
        T=a.T,
    )


if a.no_md:
    save(pos, np.zeros_like(pos))
    raise SystemExit
from emdamage.potentials.so3lr import Dynamics, So3  # noqa: E402

s = So3(Z, pos, L, model=a.model)
mass = np.array([MASS[int(z)] for z in Z])[:, None]
md = Dynamics(
    s, pos, np.zeros_like(pos), T=90, gamma=1.0, dx_max=0.02, seed=a.seed
)  # overdamped: removes clashes
t = time.time()
for k in range(10):
    md.run(20.0 * (k + 1))
first = np.asarray(md.pos)
print(
    f"relaxed: E {float(md.e):.2f} eV, T {md.temperature():.0f} K, {time.time() - t:.0f} s; {census(np.asarray(md.pos), Z, L)}",
    flush=True,
)
md.gamma, md.lim = 0.02, (0.6, 0.02, 0.08)
s.p_loop = {}
md.T = 300.0
t0 = md.time
if a.shell:
    d = np.full(len(m), np.inf)
    if len(pz):
        d = cKDTree(np.mod(pos[: len(pz)], L), boxsize=L).query(np.mod(m[:, 0], L))[0]
    if not whole:
        x = np.mod(m[:, 0], L)
        d = np.minimum(d, np.abs(x - tile * np.round(x / tile)).min(1))
    near = np.concatenate([np.ones(len(pz), bool), np.repeat(d < a.shell, 3)])
    print(
        f"{near.sum()} atoms move during the hold, {(d < a.shell).sum()} water molecules among them",
        flush=True,
    )
    md.set_free(near)
for k in range(int(a.hold_ps)):
    md.run(t0 + 1000 * (k + 1))
    print(
        f"300 K {k + 1} ps: T {md.temperature():.0f} K, E {float(md.e):.1f}, {time.time() - t:.0f} s",
        flush=True,
    )
md.set_free()
t0 = md.time
nq = int(a.quench_ps * 10)
for k in range(nq):
    md.T = a.cool_from + (a.T - a.cool_from) * (k + 1) / nq
    md.run(t0 + 100 * (k + 1))
    if k % 20 == 19:
        print(
            f"cooling {0.1 * (k + 1):.1f} ps: T {md.temperature():.0f} K, {time.time() - t:.0f} s",
            flush=True,
        )
t0 = md.time
md.run(t0 + 1000 * a.end_ps)
P = np.asarray(md.pos)
o = np.flatnonzero(Z == 8)[(pz == 8).sum() :]
print(
    f"oxygens of the water moved {np.sqrt(((P - first)[o] ** 2).sum(1).mean()):.2f} A rms since the first relaxation"
)
print(
    f"final T {md.temperature():.1f} K, E {float(md.e):.2f}, {time.time() - t:.0f} s, {md.steps} steps; not water: {census(P, Z, L)}"
)
if len(pz):
    h = pz > 1
    A, C = pp[h] - pp[h].mean(0), P[: len(pz)][h] - P[: len(pz)][h].mean(0)
    U, _, V = np.linalg.svd(A.T @ C)
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ V))]) @ V
    print(
        f"protein heavy atoms: rms {np.sqrt(((A @ R - C) ** 2).sum(1).mean()):.2f} A from the crystal structure"
    )
save(P, np.asarray(md.vel))
print("done")
