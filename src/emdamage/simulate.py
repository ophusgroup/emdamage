"""Main loop: draw events, change atoms, energy, and charges at once, relax, save, and repeat.

Real losses in a small volume are milliseconds apart. Each one therefore relaxes alone, and the
specimen is cold again before the next. Losses far apart do not influence each other, such that one
round can relax as many at the same time as fit at a distance of at least `dsep`.
"""

from __future__ import annotations

import copy
import json
import pickle
import time
from collections import Counter
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .chemistry import TRAPPED, Chemistry
from .events import HeatOnly, LossType, Queue
from .scene import Recorder, Scene
from .species import census
from .units import ACC


class BeamDamage:
    """Beam damage of a scene up to a given dose.

    In each round we take the next units of work, place the products of all their sites, and relax
    for `hot` fs with the thermostat acting only away from the sites. Electrons return to their
    ions after `ion_fs`, and radicals that meet are bonded. We then cool for `cool` fs and let slow
    H atoms, radicals, and ion pairs react, which stands for the long time between losses.

    Parameters
    ----------
    scene : Scene
        The atoms and their engine.
    loss_types : list of LossType
        Kinds of energy loss, see `events.losses`.
    dose : float
        Dose of the whole run, e/A^2.
    out : str or Path
        Run file to write.
    seed : int, default 0
        Seed for losses, tracks, and reactions.
    hot, cool : float
        Time of the two relaxation steps, fs.
    ion_fs : float, default 300.0
        Time after which electrons return to positive ions, fs.
    check : float, default 40.0
        Time between searches for radicals that moved or met, fs.
    dsep : float, default 18.0
        Smallest distance between units of work in one round, A.
    ahead : float, default 2.0
        Dose range of the losses that one round may take, e/A^2.
    cold : float, default 400.0
        Time of an extra relaxation at 0 K, which gives positions without thermal motion, fs. Zero
        skips it.
    heat_atoms : int, default 24
        Number of atoms that share the heat in the heat-only baseline.
    free_radius : float, optional
        Atoms farther than this from every site do not move during a round, A. All atoms move if
        not given.
    settle : float, default 1000.0
        Time at the bath temperature before the first round, fs.
    frame_step : float, optional
        Store one relaxed frame per this dose, e/A^2, instead of three frames per round.
    resume : bool, default False
        Continue from the last write of the run file `out`.

    Example
    -------
    >>> scene = Scene("ubq_66", "so3lr-tauri-m", T=90.0)
    >>> sim = BeamDamage(scene, losses("events"), dose=20.0, out="my_run.npz")
    >>> sim.run()
    """

    def __init__(
        self,
        scene: Scene,
        loss_types: list[LossType],
        dose: float,
        out: str | Path,
        seed: int = 0,
        hot: float = 1100.0,
        cool: float = 300.0,
        ion_fs: float = 300.0,
        check: float = 40.0,
        dsep: float = 18.0,
        ahead: float = 2.0,
        cold: float = 400.0,
        heat_atoms: int = 24,
        free_radius: float | None = None,
        settle: float = 1000.0,
        frame_step: float | None = None,
        resume: bool = False,
    ):
        self.sc, self.md, self.dose, self.heat_atoms = scene, scene.md, dose, heat_atoms
        self.hot, self.cool, self.ion_fs, self.check, self.cold, self.free_radius = (
            hot,
            cool,
            ion_fs,
            check,
            cold,
            free_radius,
        )
        self.rng = np.random.default_rng(seed)
        self.ch = Chemistry(scene, self.rng, heat_atoms)
        self.react = not all(
            isinstance(t, HeatOnly) for t in loss_types
        )  # reactions between losses
        self.q = Queue(scene.box, dsep, ahead)
        parts = [t.draw(scene, dose, self.rng) for t in loss_types]
        which = np.concatenate([np.full(len(p[0]), i) for i, p in enumerate(parts)])
        d, x, E, kind = (np.concatenate([p[j] for p in parts]) for j in range(4))
        o = np.argsort(d)
        self.loss = dict(
            loss_dose=d[o], loss_pos=x[o], loss_E=E[o], loss_kind=kind[o].astype("U8")
        )
        self.n_site = 0
        for k, j in enumerate(o):
            tr = loss_types[which[j]].track(scene, x[j], E[j], self.rng)
            self.n_site += len(tr.sites)
            for i, g in enumerate(self._clusters(tr.sites)):
                self.q.add(
                    d[j],
                    [s[0] for s in g],
                    dict(loss=k if i == 0 else -1, sites=g, stops=tr.stops),
                )
        self.frame_step, self.next_frame, self.redone = frame_step, frame_step, 0
        self.n_unit, self.late, self.round = len(self.q.units), [], 0
        self.pending = []  # losses since the last saved frame
        self.steps_E = []  # (time, number, energy released per reaction or move) at each change of labels
        self.rec = Recorder(
            out,
            Z=scene.Z,
            box=scene.box,
            n_protein=scene.n_protein,
            model=scene.potential,
            dose_total=dose,
            E=max([getattr(t, "energy", 0.0) for t in loss_types]),
            **self.loss,
        )
        if resume:
            self._restore()
            return
        scene.md.set_bath()
        if settle:
            scene.md.run(scene.md.time + settle)
        self.p0 = scene.pos()
        self.rec.add(
            self.p0,
            cold=self._cold(),
            dose=0.0,
            t=0.0,
            done=[],
            sites=[],
            unit=[],
            channel=[],
            charges=[],
            labels={},
            co2=0,
        )

    def _clusters(self, sites: list, reach: float = 12.0) -> list[list]:
        """Split the sites of one track into groups. Sites closer than `reach` relax together."""
        out = []
        for s in sites:
            for g in out:
                if min(np.linalg.norm(self.sc.mic(s[0] - h[0])) for h in g) < reach:
                    g.append(s)
                    break
            else:
                out.append([s])
        return out

    # ---- state
    def _apply(self, p: NDArray, v: NDArray) -> None:
        """
        Add the kicks to the velocities, and pass positions, velocities, and labels to the engine.
        """
        for at, E, mode in self.ch.kicks:
            at = np.asarray(at, int)
            if E <= 0 or len(at) == 0:
                continue
            if isinstance(mode, str):
                if len(at) > 1:
                    self.sc.kick(v, at, E, self.rng)
            else:
                v[at[0]] += mode * np.sqrt(2 * E * ACC / self.sc.mass[at[0], 0])
        self.ch.kicks = []
        self.ch.repair()
        self.md.set_labels(self.ch.label_list())
        self.md.set_state(p, v)

    def _merge(self, formed: list[list[int]], p: NDArray) -> None:
        """
        Update the labels after reactions, and turn the released energy into motion of the
        products.

        The released energy is the change of the potential energy when the labels change.
        """
        e0, v = float(self.md.e), self.sc.vel()
        self._apply(p, v)
        dE = (e0 - float(self.md.e)) / len(formed)
        self.steps_E.append((round(self.md.time), len(formed), round(dE, 3)))
        for at in formed:
            at = np.asarray(at)
            ke = 0.5 * (self.sc.mass[at] * v[at] ** 2).sum() / ACC
            if ke > 0.05:
                v[at] *= np.sqrt(max(ke + dE, 0.02) / ke)
        self.md.set_velocity(v)

    def _cold(self) -> NDArray | None:
        """Positions after a short relaxation at 0 K. The state of the run does not change."""
        if not self.cold:
            return None
        md = self.md
        p, v, T, g, t = self.sc.pos(), self.sc.vel(), md.T, md.gamma, md.time
        md.T, md.gamma = 0.0, 0.02
        md.set_bath()
        md.run(t + self.cold)
        q = self.sc.pos()
        md.T, md.gamma, md.time = T, g, t
        md.set_state(p, v)
        return q

    def charges(self, p: NDArray) -> list[list[float]]:
        """Ions and trapped electrons, as rows of x, y, z in A and the charge."""
        q = {"H3O+": 1, "H2O+": 1, "OH-": -1}
        out = [
            [*np.round(self.sc.wrap(p[at[0]]), 2).tolist(), q[n]]
            for n, at in self.ch.labels.values()
            if n in q
        ]
        return out + [[*np.round(e, 2).tolist(), -1] for e in self.ch.electrons]

    @property
    def dose_done(self) -> float:
        """
        Dose that corresponds to the share of the work done, e/A^2. Units are taken out of order.
        """
        return self.dose * (1 - len(self.q.units) / max(self.n_unit, 1))

    # ---- one round
    KEEP = ("labels", "born", "electrons", "log", "carboxyl", "lost_co2", "next")

    def step(self) -> None:
        """
        Simulate one round. If it fails we repeat it with other random numbers and shorter time
        steps.
        """
        us = self.q.take()
        p, v, late = self.sc.pos(), self.sc.vel(), self.late
        was = {k: copy.deepcopy(getattr(self.ch, k)) for k in self.KEEP}
        frames, seen, lim = len(self.rec.frames), list(self.pending), getattr(self.md, "lim", None)
        gamma, T = self.md.gamma, self.md.T
        for again in range(4):
            try:
                self._round(us)
                break
            except (FloatingPointError, ValueError) as err:
                if again == 3:
                    raise
                self.redone += 1
                print(f"round {self.round + 1} failed ({err}), once more", flush=True)
                for k, x in was.items():
                    setattr(self.ch, k, copy.deepcopy(x))
                self.ch.kicks, self.late, self.pending = [], late, list(seen)
                del self.rec.frames[frames:], self.rec.rows[frames:]
                self.md.gamma, self.md.T = gamma, T
                if lim and isinstance(err, FloatingPointError):
                    self.md.lim = (lim[0] / 2, lim[1] / 4, lim[2] / 2)
                    self.md.s.p_loop = {}
                self.md.set_bath()
                self.md.set_free()
                self._apply(p.copy(), v.copy())
        if lim and self.md.lim != lim:
            self.md.lim = lim
            self.md.s.p_loop = {}

    def _round(self, us: list) -> None:
        """Place, relax, and react the units `us`."""
        sc, md, ch, rng = self.sc, self.md, self.ch, self.rng
        p, v = sc.pos(), sc.vel()
        ch.scan(p)
        late, self.late = self.late, []
        for at, _, E in late:
            ch.kicks.append((at, E, "heat"))
        sites = np.concatenate([u[1] for u in us] + [[c] for _, c, _ in late])
        unit = [i for i, u in enumerate(us) for _ in u[1]] + [
            len(us) + i for i in range(len(late))
        ]
        chan = [(s[1], round(s[2], 1)) for u in us for s in u[2]["sites"]] + [
            ("late heat", E) for _, _, E in late
        ]
        ions, ch.now = [], md.time
        if self.react and ch.electrons:
            ch.release(p, sites)
            ch.scan(p)
        for u in us:
            for x, name, E in u[2]["sites"]:
                for k in ch.site(p, x, name, E):
                    if rng.random() < TRAPPED and u[2]["stops"]:
                        ch.electrons.append(u[2]["stops"][int(rng.integers(len(u[2]["stops"])))])
                        ch.log.append(("electron trapped", x))
                    else:
                        ions.append(k)
        self._apply(p, v)
        far = sc.dist(p, sites)
        md.set_bath(far > 9.0)
        md.set_free(None if self.free_radius is None else far < self.free_radius)
        gamma, md.gamma = md.gamma, 0.02
        t0, t, dose = md.time, 0.0, self.dose_done
        done = [u[2]["loss"] for u in us if u[2]["loss"] >= 0]
        self.pending += done

        def snap(t, cold=None):
            q = sc.pos()
            self.rec.add(
                q,
                cold=cold,
                dose=dose,
                t=t,
                done=done,
                sites=sites.round(2).tolist(),
                unit=unit,
                channel=chan,
                charges=self.charges(q),
                labels=dict(Counter(n for n, _ in ch.labels.values())),
                co2=ch.lost_co2,
            )

        marks, back = [60.0, self.ion_fs + 60.0], False
        while t < self.hot - 1e-6:
            a, t = t, min([t + self.check, self.hot] + [m for m in marks if m > t])
            if not back and a < self.ion_fs < t:
                t = self.ion_fs
            md.run(t0 + t)
            if marks and t >= marks[0]:
                if not self.frame_step:
                    snap(t)
                marks.pop(0)
            p = sc.pos()
            if not back and t >= self.ion_fs:
                back = True
                ions = [k for k in ions if k in ch.labels]
                if ions:
                    for k in ions:
                        ch.recombine(p, k)
                    self._apply(p, sc.vel())
            ch.now = t0 + t
            moved = ch.follow(p) if self.react else []
            got = ch.meet(p) + ch.abstract(p)
            if got or moved:
                self._merge(got + moved, p)
        md.set_bath()
        md.gamma = 0.03
        md.run(t0 + self.hot + self.cool)
        p = sc.pos()
        if self.react:
            ch.follow(p)
            ch.claim(p)
            near = ch.slow_pairs(p)
            self.late = [(at, c, 0.6 if len(at) == 3 else 2.0) for at, c in near] + [
                (at, c, 4.5) for at, c in ch.slow_h(p)
            ]
            self.late += [(at, c, 1.5) for at, c in ch.proton_return(p)]
        if self.late:
            self._apply(p, sc.vel())
        md.set_free()
        if not self.frame_step:
            snap(self.hot + self.cool, self._cold())
        elif dose >= self.next_frame - 1e-9 or not self.q.units:
            # one relaxed frame per step of dose: positions at 0 K, all losses since the last frame
            q = self._cold() if self.cold else sc.pos()
            self.rec.add(
                q,
                dose=dose,
                t=self.hot + self.cool,
                settled=True,
                done=self.pending,
                sites=[],
                unit=[],
                channel=[],
                charges=self.charges(q),
                labels=dict(Counter(n for n, _ in ch.labels.values())),
                co2=ch.lost_co2,
            )
            self.pending = []
            self.next_frame = self.frame_step * (int(dose / self.frame_step + 1e-9) + 1)
        md.gamma = gamma
        self.round += 1

    STATE = (
        "late",
        "round",
        "pending",
        "steps_E",
        "next_frame",
        "redone",
        "n_unit",
        "n_site",
        "p0",
    )

    def _restore(self) -> None:
        """
        Load frames from the run file and everything else from the file next to it with the ending
        .state.
        """
        f, path = np.load(self.rec.path, allow_pickle=True), self.rec.path.with_suffix(".state")
        s = pickle.loads(path.read_bytes())
        n, c = s["n_frames"], s["n_cold"]
        self.rec.frames, self.rec.rows = list(f["frames"][:n]), json.loads(str(f["rows"]))[:n]
        self.rec.cold, self.rec.cold_row = list(f["cold"][:c]), f["cold_row"][:c].tolist()
        for k in self.STATE:
            setattr(self, k, s[k])
        for k in self.KEEP:
            setattr(self.ch, k, s["chemistry"][k])
        self.q.units, self.rng.bit_generator.state, self.md.time = s["units"], s["rng"], s["time"]
        self.md.set_bath()
        self._apply(s["pos"], s["vel"])

    def save(self) -> None:
        """Write the run file, and a .state file from which `resume` continues."""
        self.rec.save(
            vel=self.sc.vel(),
            reactions=json.dumps([(s, np.round(c, 1).tolist()) for s, c in self.ch.log]),
            released=json.dumps(self.steps_E),
            end_labels=json.dumps([(n, at) for n, at in self.ch.labels.values()]),
        )
        state = {k: getattr(self, k) for k in self.STATE}
        state |= dict(
            chemistry={k: getattr(self.ch, k) for k in self.KEEP},
            units=self.q.units,
            rng=self.rng.bit_generator.state,
            time=float(self.md.time),
            pos=self.sc.pos(),
            vel=self.sc.vel(),
            n_frames=len(self.rec.frames),
            n_cold=len(self.rec.cold),
        )
        tmp = self.rec.path.with_suffix(".state.tmp")
        tmp.write_bytes(pickle.dumps(state))
        tmp.replace(self.rec.path.with_suffix(".state"))

    def report(self, t0: float, s0: int) -> str:
        """One line about the progress, for a run that started at the wall time `t0` and step `s0`."""
        sc, p = self.sc, self.sc.pos()
        i = np.arange(len(sc.Z))
        O, prot = (sc.Z == 8) & (i >= sc.n_protein), (sc.Z > 1) & (i < sc.n_protein)
        u = p - self.p0
        u = u - u[O].mean(0)
        d = max(self.dose_done, 1e-9)
        m = (u[O] ** 2).sum(1).mean()
        s = f"round {self.round}, {len(self.q.units)} units left, {d:.2f} e/A^2, {self.md.temperature():.0f} K, water moved {m:.2f} A^2 ({m / d:.2f} per e/A^2)"
        if sc.n_protein:
            s += f", protein heavy atoms {np.sqrt((u[prot] ** 2).sum(1).mean()):.2f} A rms, {self.ch.lost_co2} of {self.ch.n_carboxyl0} CO2 lost"
        w = time.time() - t0
        s += f", labels {dict(Counter(n for n, _ in self.ch.labels.values()))}, seen {census(p, sc.Z, sc.box)}"
        return s + f", {w:.0f} s, {(self.md.steps - s0) / w:.0f} steps/s"

    def run(self, max_rounds: int | None = None, say: int = 5, save: int = 10) -> BeamDamage:
        """Simulate until the dose is reached.

        Parameters
        ----------
        max_rounds : int, optional
            Stop after this many rounds.
        say, save : int
            Rounds between printed lines, and between writes of the run file.

        Returns
        -------
        BeamDamage
            This object.
        """
        t0, s0 = time.time(), self.md.steps
        while self.q.units and (max_rounds is None or self.round < max_rounds):
            self.step()
            end = not self.q.units or self.round == max_rounds
            if self.round % say == 0 or end:
                print(self.report(t0, s0), flush=True)
            if self.round % save == 0 or end:
                self.save()
        return self
