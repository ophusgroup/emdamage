"""
The machine-learned potential SO3LR Tauri on a GPU, with a charge and a spin for every ion and
radical.

SO3LR embeds each atom with a vector that depends on its element, and on the total charge and spin
of the whole system. In a large box, the charge of one ion would then spread over all atoms. Here
we extend the table of these vectors with one row per element of each fragment in FRAGMENTS,
calculated as if the fragment were the whole system. Each atom carries one integer that holds its
row and its fragment. The last step of the model, which makes the predicted charges add up, is done
inside each fragment. An ion therefore keeps its charge and a radical stays neutral.

This changes the program when it starts, and changes none of the weights. New labels need no
compilation.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from ..units import ACC, KB, MASS, data_root  # noqa: E402

NROW, NSEG = 32, 16384
NH = 48  # length of the list of free H atoms. It doubles when more of them are present
NEAR_H = 256  # atoms in the neighbor list of one free H atom. A sphere of 6 A holds about 90
SKIN_H = 1.0  # A, the neighbor lists reach this far beyond the cutoff
ELEMENTS = (1, 6, 7, 8, 16)
# name: ({Z: count}, charge, unpaired electrons). At most 16 rows in all, the limit of the engine's tables.
FRAGMENTS = {
    "OH": ({1: 1, 8: 1}, 0, 1),
    "H": ({1: 1}, 0, 1),
    "H3O+": ({1: 3, 8: 1}, 1, 0),
    "OH-": ({1: 1, 8: 1}, -1, 0),
    "H2O+": ({1: 2, 8: 1}, 1, 1),
    "C*": ({1: 2, 6: 1}, 0, 1),  # carbon radical, CH2 group
}
ROW = {("", z): i for i, z in enumerate(ELEMENTS)}
ROWQ = [0.0] * len(ELEMENTS)
for _k, (_c, _q, _s) in FRAGMENTS.items():
    for _z in sorted(_c):
        ROW[(_k, _z)] = len(ROWQ)
        ROWQ.append(float(_q))


def _patch(E):
    """Replace four methods of the SO3LR engine class `E.FlashSO3LR` by versions with fragments."""
    C = E.FlashSO3LR
    if getattr(C, "_emdamage", False):
        return
    embed = C._embed_table

    def table(self, zu, counts, Q, S):
        dt = self.dtype
        rows = [embed(self, jnp.asarray(ELEMENTS), jnp.ones(len(ELEMENTS), dt), 0.0, 0.0)]
        for c, q, s in FRAGMENTS.values():
            z = sorted(c)
            rows.append(
                embed(self, jnp.asarray(z), jnp.asarray([c[k] for k in z], dt), float(q), float(s))
            )
        return jnp.concatenate(rows)

    @contextlib.contextmanager
    def atoms(self, z, elem, L=None):
        keep = self.z, self.elem, self._Lt, getattr(self, "seg", None)
        self.z, self.elem, self.seg, self._Lt = z, elem % NROW, elem // NROW, L
        try:
            yield
        finally:
            self.z, self.elem, self._Lt, self.seg = keep

    def seg_sum(self, v):
        return jax.ops.segment_sum(v, self.seg, NSEG)

    def equilibrated(self, raw_q):
        if self.seg is None:  # outside the program: So3.charges does it
            return raw_q
        acc = jnp.float64
        n = jnp.maximum(seg_sum(self, jnp.ones_like(raw_q)), 1)
        Q = seg_sum(self, jnp.asarray(ROWQ, raw_q.dtype)[self.elem]) / n
        miss = ((Q.astype(acc) - seg_sum(self, raw_q.astype(acc))) / n.astype(acc)).astype(
            raw_q.dtype
        )
        return raw_q + miss[self.seg]

    def head_tail(self, x, e_atom, gq, ga0, gc6, pos3):
        acc = jnp.float64
        n = jnp.maximum(seg_sum(self, jnp.ones_like(gq)), 1)
        mean = (seg_sum(self, gq.astype(acc)) / n).astype(gq.dtype)
        return e_atom.astype(acc).sum(), self._head_backward(x, gq - mean[self.seg], ga0, gc6)

    C._embed_table, C._atoms, C._equilibrated, C._head_tail = table, atoms, equilibrated, head_tail
    C._emdamage = True


def packed(Z: NDArray, labels: Sequence[tuple[str, Sequence[int]]] = ()) -> NDArray:
    """Label array of the engine: row of the embedding table + NROW * fragment.

    Parameters
    ----------
    Z : NDArray
        Atomic numbers, (N,).
    labels : sequence of tuple
        Name of each fragment and the indices of its atoms.

    Returns
    -------
    NDArray
        One integer per atom, (N,).

    Raises
    ------
    ValueError
        If fragments share an atom, or do not have the composition of their entry in FRAGMENTS.
    """
    Z = np.asarray(Z)
    row = np.array([ROW[("", int(z))] for z in ELEMENTS], np.int32)[np.searchsorted(ELEMENTS, Z)]
    seg = np.zeros(len(Z), np.int32)
    for k, (name, at) in enumerate(labels):
        at = np.asarray(at, int)
        if (seg[at] > 0).any():
            raise ValueError(f"atoms {at} already belong to another fragment")
        want = FRAGMENTS[name][0]
        have = {int(z): int((Z[at] == z).sum()) for z in np.unique(Z[at])}
        if name != "C*" and have != want:
            raise ValueError(f"{name} needs {want}, got {have}")
        row[at] = [ROW[(name, int(z))] for z in Z[at]]
        seg[at] = k + 1
    if len(labels) >= NSEG:
        raise ValueError("too many fragments")
    return row + NROW * seg


class So3:
    """SO3LR for a fixed list of atoms in a periodic orthorhombic box.

    Parameters
    ----------
    Z, pos, box : NDArray
        Atomic numbers, positions in A, and box lengths in A.
    model : str, default "so3lr-tauri-m"
        Name of the SO3LR model.
    precision, kernels : str
        Settings of the SO3LR engine.
    lr_cutoff : float, default 12.0
        Cutoff of the long-range part in real space, A.
    skin : float, default 0.8
        Extra distance of the neighbor list, A.
    """

    def __init__(
        self,
        Z,
        pos,
        box,
        model="so3lr-tauri-m",
        precision="mixed",
        kernels="nvt",
        lr_cutoff=12.0,
        skin=0.8,
    ):
        from ase import Atoms
        from so3lr import kspace_defaults as K
        from so3lr.flash import engine as E
        from so3lr.flash.md import SinglePoints, build_engine

        _patch(E)
        box = np.asarray(box, float)
        at = Atoms(numbers=Z, positions=np.mod(pos, box), cell=np.diag(box), pbc=True)
        st = dict(
            model_path=model,
            lr_cutoff=lr_cutoff,
            dispersion_damping=2.0,
            precision=precision,
            engine="flash",
            kspace_electrostatics="pme",
            kspace_smearing=K.DEFAULT_KSPACE_SMEARING,
            kspace_spacing=K.DEFAULT_KSPACE_SPACING,
            flash_mode="fast",
            flash_kernels="cuda",
        )
        sp = SinglePoints(st, task="ase")
        self.Z, self.box, self.skin, self.dtype = np.asarray(Z), box, skin, sp.position_dtype
        self.eng, staged = build_engine(
            at,
            dict(
                st,
                ensemble=kernels,
                total_charge=0,
                num_unpaired_electrons=0,
                kspace_remove_net_force=False,
            ),
            sp.dtype,
        )
        if staged:
            raise RuntimeError("expected the jitted mode")
        try:
            self.eng._skin_layout(skin)
            self.use_skin = True
        except E.SkinLayoutError:
            self.use_skin = False
        self.lab = jnp.asarray(packed(Z))
        self._builds = -1
        self.h_corr = None
        f = (
            data_root() / "models" / f"h_atom_{model[-1]}.npz"
        )  # optional, made by scripts/fit_h_atom.py
        if f.exists():
            d = np.load(f)
            self.h_corr = dict(
                cO=jnp.asarray(d["cO"], jnp.float32),
                cH=jnp.asarray(d["cH"], jnp.float32),
                cen=jnp.asarray(d["centers"], jnp.float32),
                wid=float(d["width"]),
                rc=float(d["rc"]),
            )

    def set_labels(self, labels: Sequence[tuple[str, Sequence[int]]]) -> None:
        """Declare the ions and radicals, see `packed`."""
        self.lab = jnp.asarray(packed(self.Z, labels))

    # programs: the label array is an argument
    def _programs(self):
        """
        Compile the energy function and the start of the neighbor list. The labels are an argument.
        """
        eng = self.eng
        if self._builds == eng.builds:
            return
        self._builds = eng.builds
        zL = eng.z

        def one(R, L, lab):
            with self._with(lab):
                return eng._energy_forces(R, L)

        def init(R, L, lab):
            rc, K, nc = eng._skin_layout(self.skin)
            perm, Rs, z, el = (
                eng.cuda_kernels.slab_sort(R, L, zL, lab)
                if eng.sort_atoms
                else (jnp.arange(eng.n, dtype=jnp.int32), R, zL, lab)
            )
            nb, cnt = eng.cuda_kernels.build_skin(eng._pos3(Rs), rc, K, nc, L)
            return Rs.astype(jnp.float64), perm, z, el, nb, cnt, L.astype(jnp.float64)

        self.p_one, self.p_init, self.p_loop = jax.jit(one), jax.jit(init), {}

    @contextlib.contextmanager
    def _with(self, lab):
        """Use the label array `lab` inside a with block."""
        keep = self.eng.elem
        self.eng.elem = lab
        try:
            yield
        finally:
            self.eng.elem = keep

    def energy_forces(self, pos: NDArray) -> tuple[float, NDArray]:
        """Energy in eV and forces in eV/A."""
        R = jnp.asarray(np.mod(pos, self.box), self.dtype)
        for _ in range(8):
            self._programs()
            with jax.default_matmul_precision("highest"):
                e, f, over, _ = self.p_one(R, self.eng.box, self.lab)
            if not self.eng._recover(R, int(over)):
                return float(e), np.asarray(f, np.float64)
        raise RuntimeError("tables keep overflowing")

    def charges(self, pos: NDArray) -> NDArray:
        """Partial charge of every atom, in elementary charges."""
        with self._with(self.lab):
            self.eng._stage_cache = None
            q, _, _ = self.eng.observables(jnp.asarray(np.mod(pos, self.box), self.dtype))
            self.eng._stage_cache = None
        q, lab = np.asarray(q, float), np.asarray(self.lab)
        seg, Q = lab // NROW, np.asarray(ROWQ)[lab % NROW]
        n = np.maximum(np.bincount(seg), 1)
        return q + ((np.bincount(seg, Q) / n - np.bincount(seg, q)) / n)[seg]


class Dynamics:
    """Molecular dynamics with SO3LR, with the whole time loop compiled for the GPU.

    The interface is `base.Engine`, and the method is that of `base.Verlet`.

    Parameters
    ----------
    so3 : So3
        The potential.
    pos, vel : NDArray
        Positions in A and velocities in A/fs, (N, 3).
    T : float, default 90.0
        Temperature of the bath, K.
    dt_max, dt_min : float
        Limits of the time step, fs.
    dx_max : float, default 0.05
        Largest motion of one atom in one step, A.
    gamma : float, default 0.02
        Friction of the bath, 1/fs.
    seed : int, default 0
        Seed of the thermal noise.
    """

    def __init__(
        self,
        so3: So3,
        pos: NDArray,
        vel: NDArray,
        T: float = 90.0,
        dt_max: float = 0.5,
        dt_min: float = 0.02,
        dx_max: float = 0.05,
        gamma: float = 0.02,
        seed: int = 0,
    ):
        self.s = so3
        n = len(so3.Z)
        self.mass = jnp.asarray([MASS[int(z)] for z in so3.Z], jnp.float32)[:, None]
        self.pos, self.vel = jnp.asarray(pos, jnp.float64), jnp.asarray(vel, jnp.float32)
        self.free, self.bath = jnp.ones((n, 1), jnp.float32), jnp.ones((n, 1), jnp.float32)
        self.T, self.gamma = T, gamma
        self.lim = (dt_max, dt_min, dx_max)
        self.key = jax.random.PRNGKey(seed)
        self.f = self.vl = None
        self.e, self.time, self.steps = 0.0, 0.0, 0
        self.p_h, self.p_near = jax.jit(self._h_atoms), jax.jit(self._h_neighbors)
        self.hx = (jnp.full(NH, -1, jnp.int32), jnp.full(n, 2, jnp.int32))

    def set_labels(self, labels: list[tuple[str, list[int]]]) -> None:
        """Declare the ions and radicals.

        This also sets the atoms between which the correction for free H atoms acts, see
        scripts/fit_h_atom.py.
        """
        self.s.set_labels(labels)
        h = [at[0] for n, at in labels if n == "H"]
        size = len(self.hx[0])  # grows as needed and never shrinks, since each size is compiled
        while size < len(h):
            size *= 2
        cls = np.where(self.s.Z == 1, 1, 0)
        for _, at in labels:
            cls[np.asarray(at, int)] = 2
        self.hx = (
            jnp.asarray(np.array(h + [-1] * (size - len(h)), np.int32)),
            jnp.asarray(cls.astype(np.int32)),
        )

    def set_state(self, pos: NDArray, vel: NDArray) -> None:
        """Set positions and velocities."""
        self.pos, self.vel = jnp.asarray(pos, jnp.float64), jnp.asarray(vel, jnp.float32)
        self.restart()

    def set_velocity(self, vel: NDArray) -> None:
        """Set velocities only."""
        self.vel = jnp.asarray(vel, jnp.float32)

    def set_bath(self, mask: NDArray | None = None) -> None:
        """Couple some atoms to the bath, or all if `mask` is None."""
        self.bath = jnp.asarray(np.ones(len(self.s.Z)) if mask is None else mask, jnp.float32)[
            :, None
        ]

    def set_free(self, mask: NDArray | None = None) -> None:
        """Let some atoms move, or all if `mask` is None."""
        self.free = jnp.asarray(np.ones(len(self.s.Z)) if mask is None else mask, jnp.float32)[
            :, None
        ]
        self.vel = self.vel * self.free

    def _h_neighbors(self, R, hx):
        """Atoms within the cutoff plus SKIN_H of every free H atom, filled up with -1, (NH, NEAR_H)."""
        if self.s.h_corr is None:
            return jnp.zeros((1, 1), jnp.int32)
        idx, cls = hx
        L = self.s.eng.box.astype(jnp.float32)
        R = jnp.mod(R, self.s.eng.box).astype(jnp.float32)
        reach = (self.s.h_corr["rc"] + SKIN_H) ** 2

        def search(i):
            d = R - R[i]
            d = d - L * jnp.round(d / L)
            on = (cls < 2) & ((d * d).sum(-1) < reach)
            return jnp.nonzero(on, size=NEAR_H, fill_value=-1)[0].astype(jnp.int32)

        none = jnp.full(NEAR_H, -1, jnp.int32)
        return jax.lax.map(lambda i: jax.lax.cond(i >= 0, search, lambda _: none, i), idx)

    def _h_atoms(self, R, hx, near):
        """Energy and forces of the correction between free H atoms and atoms without a label."""
        c = self.s.h_corr
        if c is None:
            return 0.0, 0.0
        idx, cls = hx
        L = self.s.eng.box.astype(jnp.float32)
        R = jnp.mod(R, self.s.eng.box).astype(jnp.float32)
        co = jnp.where(cls[near][..., None] == 0, c["cO"], c["cH"])

        def phi(r2):  # energy of every pair
            r = jnp.sqrt(r2)[..., None]
            b = jnp.exp(-0.5 * ((jnp.maximum(r, 0.8) - c["cen"]) / c["wid"]) ** 2)
            return (b * co).sum(-1) * (1 - r2 / c["rc"] ** 2) ** 2

        d = R[near] - R[idx][:, None]
        d = d - L * jnp.round(d / L)
        r2 = (d * d).sum(-1)
        on = (idx[:, None] >= 0) & (near >= 0) & (r2 < c["rc"] ** 2)
        r2 = jnp.where(on, r2, 1.0)
        e, de = jax.jvp(phi, (r2,), (jnp.ones_like(r2),))
        g = jnp.where(on, -2 * de, 0.0)[..., None] * d
        f = jnp.zeros_like(R).at[near.ravel()].add(g.reshape(-1, 3)).at[idx].add(-g.sum(1))
        return jnp.where(on, e, 0.0).sum(), f

    def _force(self, R, lab, vl, hx, near):
        e, f, o, vl = self._engine_force(R, lab, vl)
        e1, f1 = self._h_atoms(R, hx, near)
        return e + e1, f + f1, o, vl

    def _engine_force(self, R, lab, vl):
        eng = self.s.eng
        L = eng.box
        if vl is None:
            with self.s._with(lab):
                e, f, o, _ = eng._energy_forces(jnp.mod(R, L), L)
            return e, f, o, None
        with self.s._with(lab):
            e, f, o, _, vl = eng._eval_verlet(jnp.mod(R, L), L, vl, skin=self.s.skin)
        return e, f, o, vl

    def _loop(self, k):
        """Compiled loop of at most `k` time steps."""
        s = self.s
        s._programs()
        if k in s.p_loop:
            return s.p_loop[k]
        m = self.mass
        dt_max, dt_min, dx_max = self.lim

        def step(c, hl, hx, lab, free, bath, T, gamma, t_stop):
            R, V, F, t, e, vl, key, over = c
            v = jnp.sqrt((V * V).sum(1))
            a = jnp.sqrt((F * F).sum(1)) / m[:, 0] * ACC * free[:, 0]
            dt = (2 * dx_max / (v + jnp.sqrt(v * v + 2 * a * dx_max) + 1e-12)).min()
            dt = jnp.clip(dt, dt_min, dt_max)
            go = (t < t_stop) & (over == 0)
            dt = jnp.where(go, jnp.minimum(dt, (t_stop - t).astype(jnp.float32)), 0.0).astype(
                jnp.float32
            )
            V1 = V + 0.5 * dt * ACC * F / m * free
            R1 = R + (dt * V1).astype(jnp.float64)
            near, R0 = hl
            far = ((R1 - R0) ** 2).sum(1).max() > (SKIN_H / 2) ** 2
            near, R0 = jax.lax.cond(
                far, lambda: (self._h_neighbors(R1, hx), R1), lambda: (near, R0)
            )
            e1, F1, o, vl1 = self._force(R1, lab, vl, hx, near)
            F1 = F1.astype(jnp.float32)
            V1 = V1 + 0.5 * dt * ACC * F1 / m * free
            key, sub = jax.random.split(key)
            c1 = jnp.exp(-gamma * bath * dt)
            V1 = (
                c1 * V1
                + jnp.sqrt((1 - c1 * c1) * KB * T * ACC / m)
                * jax.random.normal(sub, V.shape, jnp.float32)
            ) * free
            bad = (o != 0) | ~go
            pick = lambda x, y: jax.tree.map(lambda p, q: jnp.where(bad, p, q), x, y)  # noqa: E731
            R, V, F = pick(R, R1), pick(V, V1), pick(F, F1)
            t, e = jnp.where(bad, t, t + dt), jnp.where(bad, e, e1)
            return (R, V, F, t, e, vl1, key, jnp.where(go, o, over)), (near, R0)

        def loop(c, hx, lab, free, bath, T, gamma, t_stop):
            go = lambda s: (s[1] < k) & (s[0][3] < t_stop) & (s[0][7] == 0)  # noqa: E731

            def body(s):
                c, hl = step(s[0], s[2], hx, lab, free, bath, T, gamma, t_stop)
                return c, s[1] + 1, hl

            c, n, _ = jax.lax.while_loop(
                go,
                body,
                (c, 0, (self._h_neighbors(c[0], hx), c[0])),
            )
            return c, n

        s.p_loop[k] = jax.jit(loop)
        return s.p_loop[k]

    def restart(self) -> None:
        """
        Calculate forces and neighbors again, after a change of positions, labels, or table sizes.
        """
        s = self.s
        for _ in range(8):
            s._programs()
            R = jnp.mod(self.pos, s.eng.box)
            with jax.default_matmul_precision("highest"):
                e, f, o, _ = s.p_one(R, s.eng.box, s.lab)
                self.vl = s.p_init(R, s.eng.box, s.lab) if s.use_skin else None
            if not s.eng._recover(R, int(o)):
                e1, f1 = self.p_h(self.pos, self.hx, self.p_near(self.pos, self.hx))
                self.e, self.f = e + e1, (f + f1).astype(jnp.float32)
                return
        raise RuntimeError("tables keep overflowing")

    def run(self, t_stop: float, chunk: int = 500) -> None:
        """Advance to the time `t_stop`, fs.

        Raises
        ------
        FloatingPointError
            If positions are no longer finite.
        """
        if self.f is None:
            self.restart()
        while self.time < t_stop - 1e-6:
            fn = self._loop(chunk)
            c = (
                self.pos,
                self.vel,
                self.f,
                jnp.asarray(self.time),
                jnp.asarray(self.e, jnp.float64),
                self.vl,
                self.key,
                jnp.zeros((), jnp.int32),
            )
            with jax.default_matmul_precision("highest"):
                c, done = fn(
                    c,
                    self.hx,
                    self.s.lab,
                    self.free,
                    self.bath,
                    jnp.float32(self.T),
                    jnp.float32(self.gamma),
                    jnp.asarray(float(t_stop)),
                )
            self.pos, self.vel, self.f, t, self.e, self.vl, self.key, over = c
            self.time = float(t)
            self.steps += int(done)
            if int(over):
                self.s.eng._recover(jnp.mod(self.pos, self.s.eng.box), int(over))
                self.restart()
            if not bool(jnp.isfinite(self.pos).all()):
                raise FloatingPointError("positions are not finite")

    def kinetic(self) -> float:
        """Kinetic energy, eV."""
        return float((0.5 * self.mass * self.vel.astype(jnp.float64) ** 2).sum() / ACC)

    def temperature(self) -> float:
        """Temperature of the atoms that may move, K."""
        return 2 * self.kinetic() / (3 * float(self.free.sum()) * KB)
