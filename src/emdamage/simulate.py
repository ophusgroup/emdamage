"""The main loop: draw events, change atoms, energy and charges at once, relax, save, repeat.

Real losses in a small volume are milliseconds apart, so each one relaxes alone and the box is cold again
before the next. Losses far apart do not influence each other, so one round relaxes as many at the same
time as fit at least `dsep` apart. A round: place the products of all its sites, run `hot` fs with the
thermostat only away from the sites, let electrons return after `ion_fs`, join radicals that meet, cool
for `cool` fs, then let slow H atoms and ion pairs react before the next round.
"""
from __future__ import annotations

import copy
import json
import time
from collections import Counter

import numpy as np

from .chemistry import TRAPPED, Chemistry
from .events import HeatOnly, Queue
from .scene import Recorder, Scene
from .species import census
from .units import ACC


class BeamDamage:
    def __init__(self, scene: Scene, loss_types, dose, out, seed=0, hot=1100.0, cool=300.0, ion_fs=300.0, check=40.0, dsep=18.0,
                 ahead=2.0, cold=400.0, heat_atoms=24, free_radius=None, settle=1000.0, frame_step=None):
        """dose: e/A^2. out: path of the run file. Times in fs, lengths in A. cold: time of the extra relaxation at 0 K
        that gives positions without thermal motion (0 turns it off). free_radius: atoms farther than this from
        every site stand still during a round (all move if None). frame_step: save only one relaxed frame per this dose
        (e/A^2), instead of three frames per round."""
        self.sc, self.md, self.dose, self.heat_atoms = scene, scene.md, dose, heat_atoms
        self.hot, self.cool, self.ion_fs, self.check, self.cold, self.free_radius = hot, cool, ion_fs, check, cold, free_radius
        self.rng = np.random.default_rng(seed)
        self.ch = Chemistry(scene, self.rng, heat_atoms)
        self.react = not all(isinstance(t, HeatOnly) for t in loss_types)        # reactions between losses
        self.q = Queue(scene.box, dsep, ahead)
        parts = [t.draw(scene, dose, self.rng) for t in loss_types]
        which = np.concatenate([np.full(len(p[0]), i) for i, p in enumerate(parts)])
        d, x, E, kind = (np.concatenate([p[j] for p in parts]) for j in range(4))
        o = np.argsort(d)
        self.loss = dict(loss_dose=d[o], loss_pos=x[o], loss_E=E[o], loss_kind=kind[o].astype("U8"))
        self.n_site = 0
        for k, j in enumerate(o):
            tr = loss_types[which[j]].track(scene, x[j], E[j], self.rng)
            self.n_site += len(tr.sites)
            for i, g in enumerate(self._clusters(tr.sites)):
                self.q.add(d[j], [s[0] for s in g], dict(loss=k if i == 0 else -1, sites=g, stops=tr.stops))
        self.frame_step, self.next_frame, self.redone = frame_step, frame_step, 0
        self.n_unit, self.late, self.round = len(self.q.units), [], 0
        self.pending = []                  # losses since the last saved frame
        self.steps_E = []                  # (time, number, energy released per reaction or move) at each change of labels
        scene.md.set_bath()
        if settle:
            scene.md.run(scene.md.time + settle)
        self.rec = Recorder(out, Z=scene.Z, box=scene.box, n_protein=scene.n_protein, model=scene.potential, dose_total=dose,
                            E=max([getattr(t, "energy", 0.0) for t in loss_types]), **self.loss)
        self.p0 = scene.pos()
        self.rec.add(self.p0, cold=self._cold(), dose=0.0, t=0.0, done=[], sites=[], unit=[], channel=[], charges=[], labels={}, co2=0)

    def _clusters(self, sites, reach=12.0):
        """Sites of one track closer than `reach` relax together."""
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
    def _apply(self, p, v):
        """New positions, velocities and labels, then the kicks."""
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
        self.md.set_labels(self.ch.label_list())
        self.md.set_state(p, v)

    def _merge(self, formed, p):
        """Radicals met: the closed-shell energy is lower, and the difference becomes motion of the product."""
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

    def _cold(self):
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

    def charges(self, p):
        """[x, y, z, charge] of ions and trapped electrons."""
        q = {"H3O+": 1, "H2O+": 1, "OH-": -1}
        out = [[*np.round(self.sc.wrap(p[at[0]]), 2).tolist(), q[n]] for n, at in self.ch.labels.values() if n in q]
        return out + [[*np.round(e, 2).tolist(), -1] for e in self.ch.electrons]

    @property
    def dose_done(self):
        """Share of the work done, as units are taken out of order."""
        return self.dose * (1 - len(self.q.units) / max(self.n_unit, 1))

    # ---- one round
    KEEP = ("labels", "born", "electrons", "log", "carboxyl", "lost_co2", "next")

    def step(self):
        """One round. If the motion blows up, go back and do it again with other random numbers and shorter time steps."""
        us = self.q.take()
        p, v, late = self.sc.pos(), self.sc.vel(), self.late
        was = {k: copy.deepcopy(getattr(self.ch, k)) for k in self.KEEP}
        frames, seen, lim = len(self.rec.frames), list(self.pending), getattr(self.md, "lim", None)
        gamma, T = self.md.gamma, self.md.T
        for again in range(4):
            try:
                self._round(us)
                break
            except FloatingPointError:
                if again == 3:
                    raise
                self.redone += 1
                print(f"round {self.round + 1} blew up, once more", flush=True)
                for k, x in was.items():
                    setattr(self.ch, k, copy.deepcopy(x))
                self.ch.kicks, self.late, self.pending = [], late, list(seen)
                del self.rec.frames[frames:], self.rec.rows[frames:]
                self.md.gamma, self.md.T = gamma, T
                if lim:
                    self.md.lim = (lim[0] / 2, lim[1] / 4, lim[2] / 2)
                    self.md.s.p_loop = {}
                self.md.set_bath()
                self.md.set_free()
                self._apply(p.copy(), v.copy())
        if lim and self.md.lim != lim:
            self.md.lim = lim
            self.md.s.p_loop = {}

    def _round(self, us):
        sc, md, ch, rng = self.sc, self.md, self.ch, self.rng
        p, v = sc.pos(), sc.vel()
        ch.scan(p)
        late, self.late = self.late, []
        for at, _, E in late:
            ch.kicks.append((at, E, "heat"))
        sites = np.concatenate([u[1] for u in us] + [[c] for _, c, _ in late])
        unit = [i for i, u in enumerate(us) for _ in u[1]] + [len(us) + i for i in range(len(late))]
        chan = [(s[1], round(s[2], 1)) for u in us for s in u[2]["sites"]] + [("late heat", E) for _, _, E in late]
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
            self.rec.add(q, cold=cold, dose=dose, t=t, done=done, sites=sites.round(2).tolist(), unit=unit, channel=chan,
                         charges=self.charges(q), labels=dict(Counter(n for n, _ in ch.labels.values())), co2=ch.lost_co2)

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
            self.late = [(at, c, 0.6 if len(at) == 3 else 2.0) for at, c in near] + [(at, c, 4.5) for at, c in ch.slow_h(p)]
            self.late += [(at, c, 1.5) for at, c in ch.proton_return(p)]
        if self.late:
            self._apply(p, sc.vel())
        md.set_free()
        if not self.frame_step:
            snap(self.hot + self.cool, self._cold())
        elif dose >= self.next_frame - 1e-9 or not self.q.units:
            # one relaxed frame per step of dose: positions at 0 K, all losses since the last frame
            q = self._cold() if self.cold else sc.pos()
            self.rec.add(q, dose=dose, t=self.hot + self.cool, settled=True, done=self.pending, sites=[], unit=[], channel=[],
                         charges=self.charges(q), labels=dict(Counter(n for n, _ in ch.labels.values())), co2=ch.lost_co2)
            self.pending = []
            self.next_frame = self.frame_step * (int(dose / self.frame_step + 1e-9) + 1)
        md.gamma = gamma
        self.round += 1

    def save(self):
        self.rec.save(vel=self.sc.vel(), reactions=json.dumps([(s, np.round(c, 1).tolist()) for s, c in self.ch.log]),
                      released=json.dumps(self.steps_E),
                      end_labels=json.dumps([(n, at) for n, at in self.ch.labels.values()]))

    def report(self, t0, s0):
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

    def run(self, max_rounds=None, say=5, save=10):
        t0, s0 = time.time(), self.md.steps
        while self.q.units and (max_rounds is None or self.round < max_rounds):
            self.step()
            end = not self.q.units or self.round == max_rounds
            if self.round % say == 0 or end:
                print(self.report(t0, s0), flush=True)
            if self.round % save == 0 or end:
                self.save()
        return self
