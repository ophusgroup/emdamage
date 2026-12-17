"""What an ionization or excitation does to the atoms, as changes of structure and labels.

We place the products of each site by hand, label the ions and radicals, and give the released
energy to the atoms as motion. Molecular dynamics then does the rest. The numbers come from these
sources:

- Branching of excited water: Shin et al. (2021), Table 1, fitted to yields in liquid water.
- Recoil of H atoms: 1.1 to 1.9 eV for the first absorption band of ice.
- Share of freed electrons that stay trapped: a yield of 0.1 per 100 eV at 77 K over the ionization
  yield.

We assume the split of energy between products, all branching in protein, the capture distances of
radicals, and that every H atom finds a radical before the next loss nearby. Constants marked
(assumed) have no measurement behind them. Energies are in eV and lengths in A.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from .events import KnockOn
from .scene import Scene
from .species import NICE, molecules
from .units import MASS, SYMBOL

TRAPPED = 0.03  # share of electrons that do not return to a positive ion
HOLE0 = 10.0  # ionization threshold used in tracks.py
PROTON_TRANSFER = 1.0  # released by H2O+ + H2O -> H3O+ + OH
BOND = 5.2  # O-H bond energy
BOND_CH = 4.3  # C-H bond energy
P_CARBOXYL = 0.3  # ionization of protein within 8 A of a carboxylate removes CO2 (assumed)
REACH = 3.0  # A, distance at which a diffusing H atom reacts with a radical (assumed)
REACH_H2 = 4.0  # A, OH takes an H from H2 this close between losses: OH + H2 -> H2O + H (assumed)
REACH_OH = 3.2  # A between the oxygens of two OH that react between losses (assumed)
REACH_TRAP = 6.0  # A, a loss this close to a trapped electron or its ion frees it (assumed)
MIN_AGE = 60.0  # fs a new radical flies before it can bond, so that it can leave its partner
CAPTURE = {
    ("H", "OH"): 2.0,
    ("H", "H"): 1.6,
    ("OH", "OH"): 2.2,
    ("C*", "H"): 1.9,
    ("C*", "OH"): 2.0,
    ("C*", "C*"): 1.75,
}
# number of H and O atoms of each ion and radical
COMPOSITION = {"OH": (1, 1), "H": (1, 0), "H3O+": (3, 1), "OH-": (1, 1), "H2O+": (2, 1)}


class Chemistry:
    """Ions, radicals, and trapped electrons of a run, and the reactions between them.

    Methods change positions in place, update the labels, and store kinetic energy to add in
    `kicks`. The simulation then passes positions, labels, and kicks to the potential.

    Parameters
    ----------
    scene : Scene
        The atoms.
    rng : np.random.Generator
        Source of random numbers.
    heat_atoms : int, default 24
        Number of atoms that share the heat in the heat-only baseline.

    Attributes
    ----------
    labels : dict
        Name and atoms of every ion and radical. The first atom is the O or C atom, or the H atom
        itself.
    electrons : list
        Positions of trapped electrons.
    carboxyl : dict
        Parent carbon and the C, O, O atoms of each carboxylate that is still intact.
    kicks : list of tuple
        (atoms, energy in eV, direction or "heat") to add with the next change of state.
    log : list of tuple
        Name and position of each reaction.
    """

    def __init__(self, scene: Scene, rng: np.random.Generator, heat_atoms: int = 24):
        self.sc, self.rng, self.heat_atoms = scene, rng, heat_atoms
        self.labels: dict[int, tuple[str, list[int]]] = {}
        self.next, self.now, self.born = 1, 0.0, {}
        self.electrons = []  # trapped: x, y, z
        self.log = []  # (what, position) of each reaction
        self.kicks = []  # (atoms, energy, mode) to apply with the next relabel
        n = scene.n_protein
        self.carboxyl = {}
        if n:
            m = scene.meta
            for c in np.unique(m["chain"]):
                for r in np.unique(m["res_id"][m["chain"] == c]):
                    k = np.flatnonzero((m["chain"] == c) & (m["res_id"] == r))
                    g = {str(m["name"][i]): int(i) for i in k}
                    res = str(m["res"][k[0]])
                    for want, parent, oo in (
                        ("ASP", "CB", ("CG", "OD1", "OD2")),
                        ("GLU", "CG", ("CD", "OE1", "OE2")),
                    ):
                        if res == want:
                            self.carboxyl[(int(c), int(r), res)] = (g[parent], [g[x] for x in oo])
                    if "OXT" in g:
                        self.carboxyl[(int(c), int(r), "CTERM")] = (
                            g["CA"],
                            [g["C"], g["O"], g["OXT"]],
                        )
        self.n_carboxyl0 = len(self.carboxyl)
        self.lost_co2 = 0

    # ---- bookkeeping
    def put(self, name: str, atoms: Sequence[int]) -> int:
        """Label atoms as one ion or radical and return the key of the label."""
        self.labels[self.next] = (name, [int(a) for a in atoms])
        self.born[self.next] = self.now
        self.next += 1
        return self.next - 1

    def label_list(self) -> list[tuple[str, list[int]]]:
        """All labels, in the form that `Engine.set_labels` takes."""
        return list(self.labels.values())

    def repair(self) -> int:
        """Drop labels that share an atom with another one, or that do not have the right atoms.

        This can happen when several radicals are in contact and pass H atoms on. `claim` finds
        the radical again at the end of the round. Returns the number of labels dropped.
        """
        seen, bad = set(), []
        for k, (n, at) in self.labels.items():
            Z = self.sc.Z[at]
            right = (
                Z[0] == 6
                if n == "C*"
                else ((Z == 1).sum(), (Z == 8).sum()) == COMPOSITION[n]
                and len(Z) == sum(COMPOSITION[n])
            )
            if right and not seen & set(at):
                seen |= set(at)
            else:
                bad.append(k)
        for k in bad:
            self.log.append((f"label {self.labels.pop(k)[0]} dropped", np.zeros(3)))
        return len(bad)

    def scan(self, p: NDArray) -> None:
        """Find the molecule of every atom, and the intact water molecules that can react."""
        sc = self.sc
        self.ids, names = molecules(p, sc.Z, sc.box)
        self.names = np.array([NICE.get(x, x) for x in names])
        self.labeled = np.zeros(len(sc.Z), bool)
        for _, at in self.labels.values():
            self.labeled[at] = True
        # intact free water: O with its two H
        order = np.argsort(self.ids, kind="stable")
        start = np.searchsorted(self.ids[order], np.arange(len(names) + 1))
        self.atoms_of = lambda m: order[start[m] : start[m + 1]]
        free = np.bincount(self.ids, self.labeled, len(names)) == 0
        self.is_water = (sc.Z == 8) & ((self.names == "H2O") & free)[self.ids]
        self.water_O = np.flatnonzero(self.is_water)
        self.used = set()

    def within(self, p: NDArray, x: NDArray, r: float) -> tuple[NDArray, NDArray]:
        """Atoms closer than `r` to the point `x`, as indices and vectors from `x`, A."""
        L = self.sc.box
        u = p[:, 0] - x[0]
        i = np.flatnonzero(np.abs(u - L[0] * np.round(u / L[0])) < r)
        d = self.sc.mic(p[i] - x)
        k = (d * d).sum(1) < r * r
        return i[k], d[k]

    def nearest(
        self, p: NDArray, x: NDArray, among: NDArray, n: int = 1, r: float = 6.0
    ) -> NDArray:
        """The `n` atoms of the mask `among` nearest to the point `x`, the nearest one first.

        The search starts inside the radius `r` and doubles it until there are enough atoms.
        """
        while True:
            i, d = self.within(p, x, r)
            k = among[i]
            if k.sum() >= n or r > self.sc.box.max():
                i, d = i[k], np.linalg.norm(d[k], axis=1)
                return i[np.argsort(d, kind="stable")[:n]]
            r *= 2

    def nearest_water(self, p: NDArray, x: NDArray, skip: Sequence[int] = ()) -> int | None:
        """Oxygen of the nearest water molecule that is intact and was not used in this round."""
        for n in (8, 40):
            for o in self.nearest(p, x, self.is_water, n):
                if int(o) not in self.used and int(o) not in skip:
                    return int(o)
        return None

    def water_atoms(self, o: int) -> list[int]:
        """The atoms of the water molecule with oxygen `o`, oxygen first."""
        a = self.atoms_of(self.ids[o])
        return [o] + [int(i) for i in a if i != o]

    def acceptor(self, p: NDArray, o: int) -> tuple[int, int] | None:
        """Nearest free water to one of the H atoms of water `o`, as (oxygen, H atom)."""
        best = None
        for h in self.water_atoms(o)[1:]:
            a = self.nearest_water(p, p[h], skip=(o,))
            if a is None:
                continue
            d = np.linalg.norm(self.sc.mic(p[a] - p[h]))
            if best is None or d < best[0]:
                best = (d, a, h)
        return None if best is None else best[1:]

    def unit(self, v: NDArray) -> NDArray:
        """Vector of length one along `v`."""
        return v / max(np.linalg.norm(v), 1e-9)

    # ---- primary processes. Each returns True if it happened
    def ionize_water(self, p: NDArray, o: int, heat: float) -> int | bool:
        """
        H2O -> H2O+ + e-, then H2O+ + H2O -> H3O+ + OH. Returns the label of H3O+, or False if no
        water is near.
        """
        ac = self.acceptor(p, o)
        if ac is None:
            return False
        a, h = ac
        w, b = self.water_atoms(o), self.water_atoms(a)
        self.used |= {o, a}
        p[h] = p[a] + self.sc.mic(p[a] + self.unit(self.sc.mic(p[h] - p[a])) * 1.0 - p[a])
        oh = [i for i in w if i != h]
        self.put("OH", oh)
        ion = self.put("H3O+", b + [h])
        self.kicks.append((w + b, heat, "heat"))
        self.log.append(("ionization", p[o].copy()))
        return ion

    def split_water(self, p: NDArray, o: int, E: float, name: str = "excitation") -> bool:
        """H2O -> H + OH, with a total energy of `E` eV above the ground state."""
        w = self.water_atoms(o)
        self.used.add(o)
        h = w[1 + int(self.rng.integers(2))]
        u = self.unit(self.sc.mic(p[h] - p[o]))
        p[h] = p[o] + 1.6 * u
        self.put("OH", [i for i in w if i != h])
        self.put("H", [h])
        left = max(E - BOND, 0.3)
        self.kicks.append(([h], 0.5 * left, u))
        self.kicks.append(([i for i in w if i != h], 0.5 * left, "heat"))
        self.log.append((name, p[o].copy()))
        return True

    def molecular_h2(self, p: NDArray, o: int, E: float) -> bool:
        """H2O* + H2O -> H2 + 2 OH. The O atom that is left takes an H atom from a neighbor."""
        w = self.water_atoms(o)
        a = self.nearest_water(p, p[o], skip=(o,))
        if a is None:
            return False
        b = self.water_atoms(a)
        self.used |= {o, a}
        h = min(b[1:], key=lambda i: np.linalg.norm(self.sc.mic(p[i] - p[o])))
        mid = self.unit(self.sc.mic(p[w[1]] - p[o]) + self.sc.mic(p[w[2]] - p[o]))
        side = self.unit(self.sc.mic(p[w[1]] - p[w[2]]))
        p[w[1]], p[w[2]] = p[o] + 1.7 * mid + 0.37 * side, p[o] + 1.7 * mid - 0.37 * side
        p[h] = p[o] + self.unit(self.sc.mic(p[a] - p[o])) * 0.98
        self.put("OH", [o, h])
        self.put("OH", [i for i in b if i != h])
        self.kicks.append((w + b, max(E - 5.8, 0.3), "heat"))
        self.log.append(("H2 from excitation", p[o].copy()))
        return True

    def lose_co2(self, p: NDArray, key: tuple, heat: float) -> bool:
        """R-COO -> R* + CO2 for the carboxylate `key`."""
        parent, (c, o1, o2) = self.carboxyl.pop(key)
        if self.labeled[[parent, c, o1, o2]].any():
            return False
        u = self.unit(self.sc.mic(p[c] - p[parent]))
        c0 = p[c].copy()
        p[c] = p[parent] + 2.4 * u
        s = self.unit(np.cross(u, np.cross(self.sc.mic(p[o1] - c0), u)))
        p[o1], p[o2] = p[c] + 1.18 * s, p[c] - 1.18 * s
        self.put("C*", [parent] + self.h_on(p, parent))
        self.labeled[[parent, c, o1, o2]] = True
        self.kicks.append(([parent, c, o1, o2], heat, "heat"))
        self.log.append(("CO2 from " + key[2], c0))
        self.lost_co2 += 1
        return True

    def h_on(self, p: NDArray, i: int) -> list[int]:
        """H atoms bonded to atom `i` that do not belong to an ion or radical."""
        near, _ = self.within(p, p[i], 1.25)
        near = near[self.sc.Z[near] == 1]
        if len(near) == 0:
            return []
        taken = {j for _, at in self.labels.values() for j in at}
        return [int(j) for j in near if j not in taken]

    def lose_h(self, p: NDArray, x: NDArray, E: float) -> bool:
        """C-H -> C* + H at the carbon atom nearest to `x`."""
        carbon = (self.sc.Z == 6) & ~self.labeled
        carbon[self.sc.n_protein :] = False
        for i in self.nearest(p, x, carbon, 8):
            hs = self.h_on(p, i)
            if hs:
                h = hs[int(self.rng.integers(len(hs)))]
                u = self.unit(self.sc.mic(p[h] - p[i]))
                p[h] = p[i] + 1.7 * u
                at = [int(i)] + [j for j in hs if j != h]
                self.put("C*", at)
                self.put("H", [h])
                self.labeled[at + [h]] = True
                left = max(E - BOND_CH, 0.3)
                self.kicks += [([h], 0.5 * left, u), (at, 0.5 * left, "heat")]
                self.log.append(("H from carbon", p[i].copy()))
                return True
        return False

    def site(self, p: NDArray, x: NDArray, channel: str, E: float) -> list[int]:
        """Apply the handler of one ionized, excited, or heated site.

        Parameters
        ----------
        p : NDArray
            Positions, (N, 3), A, changed in place.
        x : NDArray
            Position of the site, (3,), A.
        channel : str
            Key of HANDLERS.
        E : float
            Energy of the site, eV.

        Returns
        -------
        list of int
            Labels of the positive ions that wait for an electron.
        """
        return HANDLERS[channel](self, p, x, channel, E) or []

    def in_protein(self, p: NDArray, x: NDArray) -> bool:
        """True if the heavy atom nearest to `x` belongs to the protein."""
        if not self.sc.n_protein:
            return False
        return bool(self.nearest(p, x, self.sc.Z > 1)[0] < self.sc.n_protein)

    def warm(self, p: NDArray, x: NDArray, E: float, n: int) -> None:
        """Give `E` eV of heat to the `n` atoms nearest to `x`."""
        at = self.nearest(p, x, np.ones(len(p), bool), n)
        at = [int(i) for i in at if i not in self.used]
        self.used |= set(at)
        self.kicks.append((at, E, "heat"))

    def recombine(self, p: NDArray, k: int) -> None:
        """H3O+ + e- -> H2O + H. The stored energy of about 3.9 eV becomes motion."""
        name, at = self.labels.pop(k)
        o, hs = at[0], at[1:]
        h = hs[int(self.rng.integers(3))]
        u = self.unit(self.sc.mic(p[h] - p[o]))
        p[h] = p[o] + 1.6 * u
        self.put("H", [h])
        self.kicks += [([h], 1.7, u), ([i for i in at if i != h], 1.7, "heat")]
        self.log.append(("electron return", p[o].copy()))

    # ---- radicals and protons that moved
    def follow(self, p: NDArray) -> list[list[int]]:
        """Move labels along with radicals and protons that hop.

        OH, H, and H3O+ can pass their state to a neighbor by taking or giving one H atom. We find
        the new owner from distances: the nearest molecule of the right kind without a label.

        Returns
        -------
        list of list of int
            Atoms involved in each move.
        """
        Z, mic = self.sc.Z, self.sc.mic
        ids, names = molecules(p, Z, self.sc.box)
        nm = np.array([NICE.get(x, x) for x in names])[ids]
        lab = np.zeros(len(Z), bool)
        for _, at in self.labels.values():
            lab[at] = True
        lead = {"OH": (nm == "OH") & (Z == 8), "H": nm == "H", "H3O+": (nm == "H3O") & (Z == 8)}
        kind, moved = {"OH": "OH", "H": "H", "H3O+": "H3O"}, []

        def members(i):
            return [int(i)] + [int(j) for j in np.flatnonzero(ids == ids[i]) if j != i]

        def owner(new, x, reach=5.5):
            c = np.flatnonzero(lead[new])
            c = c[~np.isin(ids[c], ids[lab])]  # no part of it may belong to another label
            if len(c) == 0:
                return None
            d = np.linalg.norm(mic(p[c] - x), axis=1)
            return int(c[d.argmin()]) if d.min() < reach else None

        for k, (n, at) in list(self.labels.items()):
            if n not in kind:
                continue
            i, me = at[0], members(at[0])
            shared = any(lab[j] for j in me if j not in at)  # another radical is in contact
            if nm[i] == kind[n]:
                if set(me) != set(at) and not shared:  # same molecule, another H
                    lab[at], lab[me] = False, True
                    self.labels[k] = (n, me)
                    moved.append(sorted(set(me) | set(at)))
                continue
            if shared:
                continue  # meet() decides
            new, what = n, f"{n} moves"
            if n == "H" and nm[i] == "H2":
                new, what = "OH", "H takes H from water"
            elif nm[i] != "H2O":
                continue
            c = owner(new, p[i])
            if c is None:
                if n == "H" and nm[i] == "H2" and self.sc.n_protein:
                    q = np.flatnonzero((Z[: self.sc.n_protein] == 6) & ~lab[: self.sc.n_protein])
                    d = np.linalg.norm(mic(p[q] - p[i]), axis=1)
                    if d.min() < 4.0:
                        c, new, what = int(q[d.argmin()]), "C*", "H takes H from carbon"
                if c is None:
                    continue
            lab[at] = False
            to = members(c) if new != "C*" else [c] + self.h_on(p, c)
            to = [c] + [j for j in to if j != c and not lab[j]]
            lab[to] = True
            self.labels[k] = (new, to)
            moved.append(sorted(set(me) | set(to)))
            self.log.append((what, p[c].copy()))
        return moved

    def claim(self, p: NDArray) -> None:
        """Label H atoms and OH that the motion produced without a label.

        An OH that can be paired with an H3O without a label is the other half of an ion pair,
        which `proton_return` joins. It gets no label.
        """
        sc = self.sc
        self.scan(p)
        nm = self.names[self.ids]
        minus = [int(i) for i in np.flatnonzero((nm == "OH") & (sc.Z == 8) & ~self.labeled)]
        for i in np.flatnonzero((nm == "H3O") & (sc.Z == 8) & ~self.labeled):
            if minus:
                minus.pop(int(np.linalg.norm(sc.mic(p[minus] - p[i]), axis=1).argmin()))
        for n, at in [("OH", minus), ("H", np.flatnonzero((nm == "H") & ~self.labeled))]:
            for i in at:
                me = [int(i)] + [int(j) for j in self.atoms_of(self.ids[i]) if j != i]
                if self.labeled[me].any():
                    continue
                self.put(n, me)
                self.log.append((f"{n} found without label", p[i].copy()))

    # ---- radicals that meet
    def meet(self, p: NDArray) -> list[list[int]]:
        """Bond pairs of radicals that are closer than CAPTURE. Returns the atoms of each product."""
        got = []
        k = [(i, n, at) for i, (n, at) in self.labels.items() if n in ("H", "OH", "C*")]
        if len(k) < 2:
            return got
        x = np.array([p[at[0]] for _, _, at in k])
        d = np.linalg.norm(self.sc.mic(x[:, None] - x[None]), axis=2)
        gone = set()
        for i, j in zip(*np.where(np.triu(d < 2.3, 1))):
            a, b = k[i], k[j]
            if (
                a[0] in gone
                or b[0] in gone
                or self.now - max(self.born[a[0]], self.born[b[0]]) < MIN_AGE
            ):
                continue
            c = CAPTURE.get(tuple(sorted((a[1], b[1]))))
            if c and d[i, j] < c:
                gone |= {a[0], b[0]}
                del self.labels[a[0]], self.labels[b[0]]
                for m, q in (
                    (a, b),
                    (b, a),
                ):  # the H lands on its partner, so that the bond forms there
                    if m[1] == "H":
                        self.attach(
                            p,
                            m[2][0],
                            q[2][0],
                            q[2][1:],
                            {"OH": 0.97, "H": 0.75, "C*": 1.09}[q[1]],
                        )
                        break
                got.append(a[2] + b[2])
                self.log.append((f"{min(a[1], b[1])} + {max(a[1], b[1])}", p[a[2][0]].copy()))
        return got

    def abstract(self, p: NDArray) -> list[list[int]]:
        """OH + H-C -> H2O + C*, if the H atom is within 1.9 A. Returns the atoms of each product."""
        sc, got = self.sc, []
        if not sc.n_protein:
            return got
        oh = [(k, at) for k, (n, at) in self.labels.items() if n == "OH"]
        taken = {j for _, at in self.labels.values() for j in at}
        carbon = np.flatnonzero(sc.Z[: sc.n_protein] == 6)
        hs = np.flatnonzero(sc.Z == 1)
        hs = hs[cKDTree(sc.wrap(p[carbon]), boxsize=sc.box).query(sc.wrap(p[hs]))[0] < 1.3]
        if not oh or len(hs) == 0:
            return got
        near = cKDTree(sc.wrap(p[hs]), boxsize=sc.box).query_ball_point(
            sc.wrap(p[[at[0] for _, at in oh]]), 1.9
        )
        for (k, at), found in zip(oh, near):
            for h in hs[sorted(found)]:
                if int(h) in taken:
                    continue
                c = int(self.nearest(p, p[h], sc.Z > 1, r=2.0)[0])
                if c < sc.n_protein and sc.Z[c] == 6 and not self.labeled[c]:
                    del self.labels[k]
                    p[h] = p[at[0]] + self.unit(sc.mic(p[h] - p[at[0]])) * 0.98
                    cs = [c] + [j for j in self.h_on(p, c) if j != h]
                    self.put("C*", cs)
                    self.labeled[cs] = True
                    taken |= {int(h), *cs}
                    self.log.append(("OH takes H from carbon", p[c].copy()))
                    got.append(at + [int(h)])
                    break
        return got

    def release(self, p: NDArray, sites: NDArray) -> None:
        """Free trapped electrons near a new loss, or whose ion is near one.

        Each of them goes to the nearest H3O+. Without this reaction the trapped charge would grow
        with dose without limit.
        """
        for e in list(self.electrons):
            ions = [(k, at[0]) for k, (n, at) in self.labels.items() if n == "H3O+"]
            if not ions:
                return
            d = np.linalg.norm(self.sc.mic(p[[i for _, i in ions]] - e), axis=1)
            k, i = ions[int(d.argmin())]
            near = min(
                np.linalg.norm(self.sc.mic(sites - e), axis=1).min(),
                np.linalg.norm(self.sc.mic(sites - p[i]), axis=1).min(),
            )
            if near < REACH_TRAP:
                self.electrons = [x for x in self.electrons if x is not e]
                self.recombine(p, k)
                self.log[-1] = ("trapped electron returns", p[i].copy())

    def slow_pairs(self, p: NDArray) -> list[tuple[list[int], NDArray]]:
        """Reactions between losses of radicals that sit next to each other.

        These are OH + H2 -> H2O + H, whose H atom then moves on in `slow_h`, and OH + OH -> H2O2.
        They limit the number of radicals at high dose.

        Returns
        -------
        list of tuple
            Atoms and position of each product.
        """
        self.scan(p)
        out, nm = [], self.names[self.ids]
        h2 = [int(i) for i in np.flatnonzero((nm == "H2") & ~self.labeled)]
        for k, (n, at) in list(self.labels.items()):
            if n != "OH" or not h2:
                continue
            d = np.linalg.norm(self.sc.mic(p[h2] - p[at[0]]), axis=1)
            if d.min() > REACH_H2:
                continue
            a = h2[int(d.argmin())]
            b = next(int(j) for j in self.atoms_of(self.ids[a]) if j != a)
            h2 = [i for i in h2 if i not in (a, b)]
            del self.labels[k]
            self.attach(p, a, at[0], at[1:], 0.97)
            self.put("H", [b])
            out.append((at + [a], p[at[0]].copy()))
            self.log.append(("OH + H2", p[at[0]].copy()))
        oh = [(k, at) for k, (n, at) in self.labels.items() if n == "OH"]
        if len(oh) > 1:
            x = p[[at[0] for _, at in oh]]
            d = np.linalg.norm(self.sc.mic(x[:, None] - x[None]), axis=2) + 99 * np.eye(len(oh))
            gone = set()
            for i, j in zip(*np.unravel_index(np.argsort(d, axis=None), d.shape)):
                if d[i, j] > REACH_OH:
                    break
                if i < j and not {i, j} & gone:
                    gone |= {i, j}
                    (ka, a), (kb, b) = oh[i], oh[j]
                    u = self.sc.mic(p[b[0]] - p[a[0]])
                    step = (
                        0.5 * (np.linalg.norm(u) - 1.46) * self.unit(u)
                    )  # both oxygens move to the O-O bond length
                    p[a] += step
                    p[b] -= step
                    del self.labels[ka], self.labels[kb]
                    out.append((a + b, p[a[0]].copy()))
                    self.log.append(("slow OH + OH", p[a[0]].copy()))
        return out

    def slow_h(self, p: NDArray) -> list[tuple[list[int], NDArray]]:
        """Let every free H atom diffuse to a radical between losses.

        A random walk that starts at a distance d from a trap of radius R hits it with probability
        R / d. We use this rule for the nearest radical, and choose among the others by the inverse
        of their distance.

        Returns
        -------
        list of tuple
            Atoms and position of each product. Their heat belongs to the next round.
        """
        out = []
        while True:
            hs = [(i, at[0]) for i, (n, at) in self.labels.items() if n == "H"]
            if not hs:
                return out
            i, h = hs[int(self.rng.integers(len(hs)))]
            rad = [
                (j, n, at)
                for j, (n, at) in self.labels.items()
                if j != i and n in ("H", "OH", "C*")
            ]
            if not rad:
                return out
            x = np.array([p[at[0]] for _, _, at in rad])
            d = np.linalg.norm(self.sc.mic(x - p[h]), axis=1)
            # a walker that starts at distance d from a trap of radius R hits it with probability R / d,
            # otherwise it finds one of the others, again more likely a near one
            k = int(d.argmin())
            if len(d) > 1 and self.rng.random() > REACH / max(d[k], REACH):
                w = 1 / np.maximum(d, REACH)
                w[k] = 0
                k = int(self.rng.choice(len(d), p=w / w.sum()))
            j, n, at = rad[k]
            c, b = at[0], {"H": 0.75, "OH": 0.97, "C*": 1.09}[n]
            self.attach(p, h, c, at[1:], b)
            del self.labels[i], self.labels[j]
            out.append((at + [h], p[c].copy()))
            self.log.append((f"slow H + {n}", p[c].copy()))

    def proton_return(self, p: NDArray) -> list[tuple[list[int], NDArray]]:
        """Join pairs of H3O+ and OH- that hot water made without a label.

        The proton hops along the shortest chain of hydrogen bonds.

        Returns
        -------
        list of tuple
            Atoms and position of each product.
        """
        sc, out = self.sc, []
        self.scan(p)
        nm = self.names[self.ids]
        O = (sc.Z == 8) & ~self.labeled
        plus = [int(i) for i in np.flatnonzero(O & (nm == "H3O"))]
        minus = {int(i) for i in np.flatnonzero(O & (nm == "OH"))}
        if not plus or not minus:
            return out
        wat = np.concatenate([self.water_O, plus, list(minus)]).astype(int)
        hyd = np.flatnonzero(sc.Z == 1)
        pr = cKDTree(sc.wrap(p[wat]), boxsize=sc.box).query_pairs(3.4, output_type="ndarray")
        pr = wat[np.concatenate([pr, pr[:, ::-1]])]
        # H atoms of each molecule, and the neighbors that one of them points to
        own = cKDTree(sc.wrap(p[wat]), boxsize=sc.box).sparse_distance_matrix(
            cKDTree(sc.wrap(p[hyd]), boxsize=sc.box), 1.3, output_type="coo_matrix"
        )
        hs = np.full((len(p), 6), -1)
        count = np.zeros(len(p), int)
        for i, h in zip(wat[own.row].tolist(), hyd[own.col].tolist()):
            if count[i] < hs.shape[1]:
                hs[i, count[i]] = h
                count[i] += 1
        d = np.linalg.norm(sc.mic(p[hs[pr[:, 0]]] - p[pr[:, 1]][:, None]), axis=2)
        points = np.where(hs[pr[:, 0]] >= 0, d, 99).min(1) < 2.4
        near, along = {int(i): [] for i in wat}, {int(i): [] for i in wat}
        for (i, j), on in zip(pr.tolist(), points.tolist()):
            near[i].append(j)
            if on:
                along[i].append(j)
        gone = set()
        for a in plus:
            prev, front, hit = {a: None}, [a], None
            while front and hit is None:
                new = []
                for i in front:
                    for j in along[i]:
                        if j in prev or j in gone:
                            continue
                        prev[j] = i
                        if j in minus:
                            hit = j
                            break
                        new.append(j)
                    if hit is not None:
                        break
                front = new
            if hit is None:
                continue
            path = [hit]
            while prev[path[-1]] is not None:
                path.append(prev[path[-1]])
            path = path[::-1]
            for i, j in zip(path[:-1], path[1:]):
                h = min(
                    (int(h) for h in self.h_near(p, i)),
                    key=lambda q: np.linalg.norm(sc.mic(p[q] - p[j])),
                )
                self.attach(p, h, j, [int(q) for q in self.h_near(p, j) if q != h], 0.98)
            minus.discard(hit)
            gone |= {a, hit}
            for i in path:  # their H atoms point elsewhere now
                x = p[self.h_near(p, i)]
                along[i] = [
                    j for j in near[i] if np.linalg.norm(sc.mic(x - p[j]), axis=1).min() < 2.4
                ]
            at = [hit] + [int(h) for h in self.h_near(p, hit)]
            out.append((at, p[hit].copy()))
            self.log.append((f"proton return over {len(path) - 1} hops", p[hit].copy()))
        return out

    def attach(self, p: NDArray, h: int, c: int, own: Sequence[int], b: float) -> None:
        """Bond the H atom `h` to the atom `c`.

        We keep the direction that the H atom comes from as far as the atoms nearby allow.

        Parameters
        ----------
        p : NDArray
            Positions, (N, 3), A, changed in place.
        h, c : int
            Indices of the H atom and of its new partner.
        own : sequence of int
            Atoms already bonded to `c`.
        b : float
            Bond length, A.
        """
        v = self.unit(self.sc.mic(p[h] - p[c]))
        o, near = self.within(p, p[c], 5.0)
        k = (o != h) & (o != c)
        o, near = o[k], near[k]
        u = np.vstack(
            [
                v,
                self.unit_rows(
                    v + self.rng.normal(size=(600, 3)) * np.linspace(0.1, 2.0, 600)[:, None]
                ),
            ]
        )
        gap = np.linalg.norm(near[None] - b * u[:, None], axis=2)
        mine = np.isin(o, own)
        heavy = self.sc.Z[o] > 1
        bad = (
            np.maximum(1.5 - np.where(heavy | mine, 9, gap), 0).sum(1)
            + np.maximum(1.45 - np.where(mine & ~heavy, gap, 9), 0).sum(1)
            + np.maximum(1.6 - np.where(heavy & ~mine, gap, 9), 0).sum(1)
        )
        p[h] = p[c] + b * u[(3 * bad - u @ v).argmin()]

    def unit_rows(self, v: NDArray) -> NDArray:
        """Rows of `v` scaled to length one."""
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def h_near(self, p: NDArray, i: int) -> NDArray:
        """All H atoms within 1.3 A of atom `i`."""
        near, _ = self.within(p, p[i], 1.3)
        return near[self.sc.Z[near] == 1]


# What each channel does. Add one with @handler("name"): f(chemistry, p, x, channel, E) changes p in
# place, sets labels, adds kicks, and returns ids of ions that wait for an electron (or nothing).
HANDLERS = {}
HOLE = {
    "1b1": 10.0,
    "3a1": 13.0,
    "1b2": 17.0,
    "2a1": 32.0,
    "K": 30.0,
}  # energy left as a hole, K after Auger decay


def handler(*names: str) -> Callable:
    """Register a function as the handler of one or more channels.

    The function takes (chemistry, p, x, channel, E). It changes the positions `p` in place, sets
    labels, adds kicks, and returns the labels of ions that wait for an electron, or nothing.
    """

    def put(f):
        HANDLERS.update(dict.fromkeys(names, f))
        return f

    return put


@handler("heat")
def heat(ch: Chemistry, p: NDArray, x: NDArray, channel: str, E: float) -> None:
    """Heat-only baseline: all energy becomes motion of the atoms nearest to the site."""
    ch.warm(p, x, E, ch.heat_atoms)


@handler("none")
def nothing(ch: Chemistry, p: NDArray, x: NDArray, channel: str, E: float) -> None:
    """Control: the same rounds without energy."""


@handler("1b1", "3a1", "1b2", "2a1", "K")
def ionization(ch: Chemistry, p: NDArray, x: NDArray, channel: str, E: float) -> list[int]:
    """An electron leaves a molecule, and the hole relaxes.

    In water this gives H3O+ and OH. Holes in the 2a1 and K shells decay by emitting an electron
    from a neighbor or by the Auger effect, and leave two such pairs. Protein loses CO2 if a
    carboxylate is near, with the probability P_CARBOXYL, and an H atom from carbon otherwise.
    """
    if ch.in_protein(p, x):
        B = min(HOLE[channel] - HOLE0, 7.0)
        keys = list(ch.carboxyl)
        if keys and ch.rng.random() < P_CARBOXYL:
            c = [ch.carboxyl[k][1][0] for k in keys]
            d = np.linalg.norm(ch.sc.mic(p[c] - x), axis=1)
            if d.min() < 8 and ch.lose_co2(p, keys[int(d.argmin())], B + 1.0):
                return []
        ch.lose_h(p, x, 10.0 + B)
        return []
    o = ch.nearest_water(p, x)
    if o is None:
        return []
    if channel in ("2a1", "K"):  # a second hole on a neighbor: 2a1 by intermolecular decay
        extra = 10.0 if channel == "K" else 2.0
        k1 = ch.ionize_water(p, o, PROTON_TRANSFER + extra / 2)
        o2 = ch.nearest_water(p, p[o])
        k2 = ch.ionize_water(p, o2, PROTON_TRANSFER + extra / 2) if o2 is not None else False
        return [k for k in (k1, k2) if k]
    k = ch.ionize_water(p, o, {"1b1": 0.0, "3a1": 3.0, "1b2": 7.0}[channel] + PROTON_TRANSFER)
    return [k] if k else []


@handler("A1B1", "B1A1", "RydA", "RydC", "Diff")
def excitation(ch: Chemistry, p: NDArray, x: NDArray, channel: str, E: float) -> list[int]:
    """A molecule is excited without losing an electron.

    Water splits into H and OH, ionizes itself, forms H2, or relaxes to heat, with probabilities
    that depend on the channel. Protein loses an H atom from carbon in half of the cases and
    relaxes to heat otherwise (assumed).
    """
    r = ch.rng.random()
    if ch.in_protein(p, x):
        if r < 0.5:
            ch.lose_h(p, x, E)
        else:
            ch.warm(p, x, E, 8)
        return []
    o = ch.nearest_water(p, x)
    if o is None:
        return []
    if channel == "A1B1":
        what = "split" if r < 0.65 else "relax"
    elif channel == "B1A1":
        what = "ion" if r < 0.50 else "split" if r < 0.7925 else "H2" if r < 0.825 else "relax"
    else:
        what = "ion" if r < 0.5 else "relax"
    if what == "split":
        ch.split_water(p, o, E)
    elif what == "H2":
        ch.molecular_h2(p, o, E)
    elif what == "relax":
        ch.used.add(o)
        ch.kicks.append((ch.water_atoms(o), E, "heat"))
        ch.log.append(("relaxation to heat", p[o].copy()))
    else:
        k = ch.ionize_water(p, o, max(E - HOLE0, 0) + PROTON_TRANSFER)
        return [k] if k else []
    return []


BEAM_AXIS = np.array([0.0, 0.0, 1.0])  # the beam travels along +z


@handler(*(f"knock-on {s}" for s in SYMBOL.values()))
def knock_on(ch: Chemistry, p: NDArray, x: NDArray, channel: str, E: float) -> None:
    """A beam electron hits the nucleus of one atom, which receives `E` eV as kinetic energy.

    An H atom that receives more than the energy of its bond to O or C leaves its molecule as a
    radical, and keeps the rest of the energy. All other atoms only receive the velocity. Whether
    they break bonds is then up to molecular dynamics.
    """
    Z = next(z for z, s in SYMBOL.items() if channel.endswith(" " + s))
    d = np.where(ch.sc.Z == Z, np.linalg.norm(ch.sc.mic(p - x), axis=1), np.inf)
    i = int(d.argmin())
    c = np.sqrt(min(E / KnockOn(Z).E_max, 1.0))
    a = 2 * np.pi * ch.rng.random()
    u = np.array([np.cos(a), np.sin(a), 0.0]) * np.sqrt(1 - c * c) + c * BEAM_AXIS
    ch.log.append((channel, p[i].copy()))
    if Z == 1 and not ch.labeled[i]:
        r = np.where(ch.sc.Z > 1, np.linalg.norm(ch.sc.mic(p - p[i]), axis=1), np.inf)
        o = int(r.argmin())
        water = o in ch.water_O and o not in ch.used
        carbon = o < ch.sc.n_protein and ch.sc.Z[o] == 6 and not ch.labeled[o]
        left = E - (1 + MASS[1] / MASS[int(ch.sc.Z[o])]) * (BOND if water else BOND_CH)
        if left > 0 and (water or carbon):
            b = ch.sc.mic(p[i] - p[o])
            if u @ b < 0 and np.linalg.norm(b - (u @ b) * u) < 0.6:  # it bounces off its partner
                u = u - 2 * (u @ ch.unit(b)) * ch.unit(b)
            s = -(u @ b) + np.sqrt(max((u @ b) ** 2 - b @ b + 1.7**2, 0.0))
            p[i] = p[i] + s * u  # straight flight to a distance of 1.7 A from the partner
            rest = (
                [k for k in ch.water_atoms(o) if k != i]
                if water
                else [o] + [k for k in ch.h_on(p, o) if k != i]
            )
            ch.put("OH" if water else "C*", rest)
            ch.put("H", [i])
            ch.labeled[rest + [i]] = True
            ch.used |= {o}
            ch.log.append(("H knocked out", p[o].copy()))
            E = left
    ch.kicks.append(([i], E, u))
