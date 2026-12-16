"""SO3LR Tauri on the GPU with a charge and spin label on every fragment, and its MD loop.

SO3LR's fast engine gives each atom an embedding row that depends on its element and on the total
charge and spin of the whole system. Here the table of rows is extended with one row per element of
each fragment in FRAGMENTS, computed as if the fragment were the whole system. An atom then carries
row + NROW * segment in one integer, which follows the engine's own spatial sorting. Segment 0 is
everything without a label. The final charge correction, which makes predicted charges add up, is done
inside each segment, so an ion keeps its charge and a radical stays neutral.

No weights change, and relabeling needs no recompile: the label array is an argument.
"""
from __future__ import annotations

import contextlib

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from ..units import ACC, KB, MASS, data_root  # noqa: E402

NROW, NSEG, NH = 32, 4096, 48
ELEMENTS = (1, 6, 7, 8, 16)
# name: ({Z: count}, charge, unpaired electrons). At most 16 rows in all, the limit of the engine's tables.
FRAGMENTS = {
    "OH": ({1: 1, 8: 1}, 0, 1),
    "H": ({1: 1}, 0, 1),
    "H3O+": ({1: 3, 8: 1}, 1, 0),
    "OH-": ({1: 1, 8: 1}, -1, 0),
    "H2O+": ({1: 2, 8: 1}, 1, 1),
    "C*": ({1: 2, 6: 1}, 0, 1),           # carbon radical, CH2 group
}
ROW = {("", z): i for i, z in enumerate(ELEMENTS)}
ROWQ = [0.0] * len(ELEMENTS)
for _k, (_c, _q, _s) in FRAGMENTS.items():
    for _z in sorted(_c):
        ROW[(_k, _z)] = len(ROWQ)
        ROWQ.append(float(_q))


def _patch(E):
    C = E.FlashSO3LR
    if getattr(C, "_emdamage", False):
        return
    embed = C._embed_table

    def table(self, zu, counts, Q, S):
        dt = self.dtype
        rows = [embed(self, jnp.asarray(ELEMENTS), jnp.ones(len(ELEMENTS), dt), 0.0, 0.0)]
        for c, q, s in FRAGMENTS.values():
            z = sorted(c)
            rows.append(embed(self, jnp.asarray(z), jnp.asarray([c[k] for k in z], dt), float(q), float(s)))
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
        if self.seg is None:                         # outside the program: So3.charges does it
            return raw_q
        acc = jnp.float64
        n = jnp.maximum(seg_sum(self, jnp.ones_like(raw_q)), 1)
        Q = seg_sum(self, jnp.asarray(ROWQ, raw_q.dtype)[self.elem]) / n
        miss = ((Q.astype(acc) - seg_sum(self, raw_q.astype(acc))) / n.astype(acc)).astype(raw_q.dtype)
        return raw_q + miss[self.seg]

    def head_tail(self, x, e_atom, gq, ga0, gc6, pos3):
        acc = jnp.float64
        n = jnp.maximum(seg_sum(self, jnp.ones_like(gq)), 1)
        mean = (seg_sum(self, gq.astype(acc)) / n).astype(gq.dtype)
        return e_atom.astype(acc).sum(), self._head_backward(x, gq - mean[self.seg], ga0, gc6)

    C._embed_table, C._atoms, C._equilibrated, C._head_tail = table, atoms, equilibrated, head_tail
    C._emdamage = True


def packed(Z, labels=()):
    """Label array for atoms Z. labels: list of (fragment name, atom indices)."""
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
    """SO3LR engine for a fixed list of atoms in a periodic orthorhombic box."""

    def __init__(self, Z, pos, box, model="so3lr-tauri-m", precision="mixed", kernels="nvt", lr_cutoff=12.0, skin=0.8):
        from ase import Atoms
        from so3lr import kspace_defaults as K
        from so3lr.flash import engine as E
        from so3lr.flash.md import SinglePoints, build_engine
        _patch(E)
        box = np.asarray(box, float)
        at = Atoms(numbers=Z, positions=np.mod(pos, box), cell=np.diag(box), pbc=True)
        st = dict(model_path=model, lr_cutoff=lr_cutoff, dispersion_damping=2.0, precision=precision, engine="flash",
                  kspace_electrostatics="pme", kspace_smearing=K.DEFAULT_KSPACE_SMEARING, kspace_spacing=K.DEFAULT_KSPACE_SPACING,
                  flash_mode="fast", flash_kernels="cuda")
        sp = SinglePoints(st, task="ase")
        self.Z, self.box, self.skin, self.dtype = np.asarray(Z), box, skin, sp.position_dtype
        self.eng, staged = build_engine(at, dict(st, ensemble=kernels, total_charge=0, num_unpaired_electrons=0,
                                                 kspace_remove_net_force=False), sp.dtype)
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
        f = data_root() / "models" / f"h_atom_{model[-1]}.npz"        # optional, made by scripts/fit_h_atom.py
        if f.exists():
            d = np.load(f)
            self.h_corr = dict(cO=jnp.asarray(d["cO"], jnp.float32), cH=jnp.asarray(d["cH"], jnp.float32),
                               cen=jnp.asarray(d["centers"], jnp.float32), wid=float(d["width"]), rc=float(d["rc"]))

    def set_labels(self, labels):
        self.lab = jnp.asarray(packed(self.Z, labels))

    # programs: the label array is an argument
    def _programs(self):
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
            perm, Rs, z, el = eng.cuda_kernels.slab_sort(R, L, zL, lab) if eng.sort_atoms else (
                jnp.arange(eng.n, dtype=jnp.int32), R, zL, lab)
            nb, cnt = eng.cuda_kernels.build_skin(eng._pos3(Rs), rc, K, nc, L)
            return Rs.astype(jnp.float64), perm, z, el, nb, cnt, L.astype(jnp.float64)

        self.p_one, self.p_init, self.p_loop = jax.jit(one), jax.jit(init), {}

    @contextlib.contextmanager
    def _with(self, lab):
        keep = self.eng.elem
        self.eng.elem = lab
        try:
            yield
        finally:
            self.eng.elem = keep

    def energy_forces(self, pos):
        R = jnp.asarray(np.mod(pos, self.box), self.dtype)
        for _ in range(8):
            self._programs()
            with jax.default_matmul_precision("highest"):
                e, f, over, _ = self.p_one(R, self.eng.box, self.lab)
            if not self.eng._recover(R, int(over)):
                return float(e), np.asarray(f, np.float64)
        raise RuntimeError("tables keep overflowing")

    def charges(self, pos):
        with self._with(self.lab):
            self.eng._stage_cache = None
            q, _, _ = self.eng.observables(jnp.asarray(np.mod(pos, self.box), self.dtype))
            self.eng._stage_cache = None
        q, lab = np.asarray(q, float), np.asarray(self.lab)
        seg, Q = lab // NROW, np.asarray(ROWQ)[lab % NROW]
        n = np.maximum(np.bincount(seg), 1)
        return q + ((np.bincount(seg, Q) / n - np.bincount(seg, q)) / n)[seg]


class Dynamics:
    """The Engine interface of potentials.base, with the whole time loop compiled for the GPU."""

    def __init__(self, so3: So3, pos, vel, T=90.0, dt_max=0.5, dt_min=0.02, dx_max=0.05, gamma=0.02, seed=0):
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
        self.p_h = jax.jit(self._h_atoms)
        self.hx = (jnp.full(NH, -1, jnp.int32), jnp.full(n, 2, jnp.int32))

    def set_labels(self, labels):
        """Fragment labels, and the pair correction for free H atoms (scripts/fit_h_atom.py), which acts
        on atoms without a label."""
        self.s.set_labels(labels)
        h = [at[0] for n, at in labels if n == "H"][:NH]
        cls = np.where(self.s.Z == 1, 1, 0)
        for _, at in labels:
            cls[np.asarray(at, int)] = 2
        self.hx = (jnp.asarray(np.array(h + [-1] * (NH - len(h)), np.int32)), jnp.asarray(cls.astype(np.int32)))

    def set_state(self, pos, vel):
        self.pos, self.vel = jnp.asarray(pos, jnp.float64), jnp.asarray(vel, jnp.float32)
        self.restart()

    def set_velocity(self, vel):
        self.vel = jnp.asarray(vel, jnp.float32)

    def set_bath(self, mask=None):
        self.bath = jnp.asarray(np.ones(len(self.s.Z)) if mask is None else mask, jnp.float32)[:, None]

    def set_free(self, mask=None):
        self.free = jnp.asarray(np.ones(len(self.s.Z)) if mask is None else mask, jnp.float32)[:, None]
        self.vel = self.vel * self.free

    def _h_atoms(self, R, hx):
        """Energy and forces of the correction between free H atoms and unlabeled atoms."""
        c = self.s.h_corr
        if c is None:
            return 0.0, 0.0
        L = self.s.eng.box
        idx, cls = hx

        def e(R):
            d = R[None] - R[jnp.maximum(idx, 0)][:, None]
            d = (d - L * jnp.round(d / L)).astype(jnp.float32)
            r2 = (d * d).sum(-1)
            on = (idx[:, None] >= 0) & (cls[None] < 2) & (r2 < c["rc"] ** 2)
            r = jnp.sqrt(jnp.where(on, r2, 1.0))[..., None]
            b = jnp.exp(-0.5 * ((jnp.maximum(r, 0.8) - c["cen"]) / c["wid"]) ** 2)
            co = jnp.where(cls[None, :, None] == 0, c["cO"], c["cH"])
            return jnp.where(on, (b * co).sum(-1) * (1 - r2 / c["rc"] ** 2) ** 2, 0.0).sum()
        v, g = jax.value_and_grad(e)(R)
        return v, -g.astype(jnp.float32)

    def _force(self, R, lab, vl, hx):
        e, f, o, vl = self._engine_force(R, lab, vl)
        e1, f1 = self._h_atoms(R, hx)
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
        s = self.s
        s._programs()
        if k in s.p_loop:
            return s.p_loop[k]
        m = self.mass
        dt_max, dt_min, dx_max = self.lim

        def step(c, hx, lab, free, bath, T, gamma, t_stop):
            R, V, F, t, e, vl, key, over = c
            v = jnp.sqrt((V * V).sum(1))
            a = jnp.sqrt((F * F).sum(1)) / m[:, 0] * ACC * free[:, 0]
            dt = (2 * dx_max / (v + jnp.sqrt(v * v + 2 * a * dx_max) + 1e-12)).min()
            dt = jnp.clip(dt, dt_min, dt_max)
            go = (t < t_stop) & (over == 0)
            dt = jnp.where(go, jnp.minimum(dt, (t_stop - t).astype(jnp.float32)), 0.0).astype(jnp.float32)
            V1 = V + 0.5 * dt * ACC * F / m * free
            R1 = R + (dt * V1).astype(jnp.float64)
            e1, F1, o, vl1 = self._force(R1, lab, vl, hx)
            F1 = F1.astype(jnp.float32)
            V1 = V1 + 0.5 * dt * ACC * F1 / m * free
            key, sub = jax.random.split(key)
            c1 = jnp.exp(-gamma * bath * dt)
            V1 = (c1 * V1 + jnp.sqrt((1 - c1 * c1) * KB * T * ACC / m) * jax.random.normal(sub, V.shape, jnp.float32)) * free
            bad = (o != 0) | ~go
            pick = lambda x, y: jax.tree.map(lambda p, q: jnp.where(bad, p, q), x, y)  # noqa: E731
            R, V, F = pick(R, R1), pick(V, V1), pick(F, F1)
            t, e = jnp.where(bad, t, t + dt), jnp.where(bad, e, e1)
            return (R, V, F, t, e, vl1, key, jnp.where(go, o, over)), dt

        def loop(c, hx, lab, free, bath, T, gamma, t_stop):
            go = lambda s: (s[1] < k) & (s[0][3] < t_stop) & (s[0][7] == 0)  # noqa: E731
            return jax.lax.while_loop(go, lambda s: (step(s[0], hx, lab, free, bath, T, gamma, t_stop)[0], s[1] + 1), (c, 0))

        s.p_loop[k] = jax.jit(loop)
        return s.p_loop[k]

    def restart(self):
        """After changing positions, labels or the engine's tables."""
        s = self.s
        for _ in range(8):
            s._programs()
            R = jnp.mod(self.pos, s.eng.box)
            with jax.default_matmul_precision("highest"):
                e, f, o, _ = s.p_one(R, s.eng.box, s.lab)
                self.vl = s.p_init(R, s.eng.box, s.lab) if s.use_skin else None
            if not s.eng._recover(R, int(o)):
                e1, f1 = self.p_h(self.pos, self.hx)
                self.e, self.f = e + e1, (f + f1).astype(jnp.float32)
                return
        raise RuntimeError("tables keep overflowing")

    def run(self, t_stop, chunk=500):
        """Advance to t_stop (fs)."""
        if self.f is None:
            self.restart()
        while self.time < t_stop - 1e-6:
            fn = self._loop(chunk)
            c = (self.pos, self.vel, self.f, jnp.asarray(self.time), jnp.asarray(self.e, jnp.float64), self.vl, self.key,
                 jnp.zeros((), jnp.int32))
            with jax.default_matmul_precision("highest"):
                c, done = fn(c, self.hx, self.s.lab, self.free, self.bath, jnp.float32(self.T), jnp.float32(self.gamma),
                            jnp.asarray(float(t_stop)))
            self.pos, self.vel, self.f, t, self.e, self.vl, self.key, over = c
            self.time = float(t)
            self.steps += int(done)
            if int(over):
                self.s.eng._recover(jnp.mod(self.pos, self.s.eng.box), int(over))
                self.restart()
            if not bool(jnp.isfinite(self.pos).all()):
                raise FloatingPointError("positions are not finite")

    def kinetic(self):
        return float((0.5 * self.mass * self.vel.astype(jnp.float64) ** 2).sum() / ACC)

    def temperature(self):
        return 2 * self.kinetic() / (3 * float(self.free.sum()) * KB)
