"""The main loop with cheap potentials, so that the tests need neither a GPU nor SO3LR."""

import json

import numpy as np
import pytest
import torch

from emdamage import potentials
from emdamage.analysis import Run, fade_rate
from emdamage.chemistry import HANDLERS, Chemistry, handler
from emdamage.events import CoreK, HeatOnly, KnockOn, LossType, Queue, Track, Valence, losses
from emdamage.icebox import protons_on_network, water_block
from emdamage.potentials.base import Verlet
from emdamage.potentials.spcfw import pairs_bruteforce, pairs_cells
from emdamage.scene import Scene
from emdamage.simulate import BeamDamage
from emdamage.species import census
from emdamage.tracks import LossTables, simulate_event, sites_per_loss


class Still(Verlet):
    """No forces and no motion: shows what the event model itself does to atoms and labels."""

    def __init__(self, Z, pos, vel, box, name, **kw):
        super().__init__(lambda p: (0.0, np.zeros_like(p)), Z, pos, vel, box, **kw)

    def run(self, t_stop):
        self.time = float(t_stop)


potentials.ENGINES["still"] = Still


def water(L=20.0, seed=0):
    p = water_block([L] * 3, seed=seed)
    return dict(pos=p, Z=np.tile([8, 1, 1], len(p) // 3), box=np.array([L] * 3))


@pytest.fixture(scope="module")
def table():
    return LossTables()


def test_spectrum(table):
    assert 3000 < table.mfp < 4000  # measured 3950 A
    assert 18 < table.E[table.spec.argmax()] < 23  # measured peak 20.4 eV
    sc = Scene(water(), "still")
    d, x, E, kind = Valence(table).draw(sc, 500.0, np.random.default_rng(0))
    want = 500 * 20.0**3 / table.mfp
    assert abs(len(d) - want) < 4 * np.sqrt(want) and set(kind) == {"ice"} and (d < 500).all()
    assert (
        len(CoreK(6, 284.0, table).draw(sc, 500.0, np.random.default_rng(0))[0]) == 0
    )  # no carbon in water


def test_queue_separates():
    rng = np.random.default_rng(0)
    q = Queue([60.0] * 3, 18.0, ahead=10)
    for k in range(60):
        q.add(k * 0.01, rng.random(3) * 60, k)
    n = 0
    while q.units:
        s = np.concatenate([u[1] for u in q.take()])
        d = s[:, None] - s[None]
        r = np.linalg.norm(d - 60 * np.round(d / 60), axis=2) + 99 * np.eye(len(s))
        assert r.min() >= 18
        n += len(s)
    assert n == 60


def test_event_bookkeeping(tmp_path, table, monkeypatch):
    """
    Labels stay consistent with their atoms, every file entry belongs to a frame, and atoms are
    conserved.
    """
    monkeypatch.setenv("EMDAMAGE_DATA", str(tmp_path))
    (tmp_path / "runs").mkdir()
    sc = Scene(water(), "still", seed=1)
    sim = BeamDamage(
        sc, [Valence(table)], 8.0, tmp_path / "runs" / "x.npz", seed=2, dsep=9.0, settle=0
    ).run(say=99)
    r = np.load(tmp_path / "runs" / "x.npz")
    rows = json.loads(str(r["rows"]))
    assert len(rows) == len(r["frames"]) and len(r["cold"]) == sim.round + 1 == len(r["cold_row"])
    assert abs(rows[-1]["dose"] - 8.0) < 1e-9
    assert sorted(i for x in rows if x["t"] == 1400 for i in x["done"]) == list(
        range(len(r["loss_E"]))
    )
    assert Run("x").losses() == {"ice": len(r["loss_E"])}
    log = {s for s, _ in sim.ch.log}
    assert "ionization" in log and "electron return" in log
    atoms = [i for _, at in sim.ch.labels.values() for i in at]
    assert len(atoms) == len(set(atoms))
    want = {"OH": [1, 8], "H": [1], "H3O+": [1, 1, 1, 8]}
    for n, at in sim.ch.labels.values():
        assert sorted(sc.Z[at]) == want[n]
    assert (
        not any(n == "H" for n, _ in sim.ch.labels.values()) or len(sim.ch.labels) < 3
    )  # free H finds a radical


def test_heat_moves_water(tmp_path):
    """
    SPC/Fw water through the plain numpy engine: energy goes in, atoms move, and the thermostat
    cools the box.
    """
    pytest.importorskip("torch")
    sc = Scene(water(15.0), "spcfw")
    sc.md.gamma = 0.5
    sc.md.run(300.0)
    sc.md.gamma = 0.02
    sim = BeamDamage(
        sc,
        [HeatOnly(Valence(), 30.0)],
        6.0,
        tmp_path / "h.npz",
        hot=100,
        cool=50,
        cold=50,
        settle=0,
        seed=1,
    )
    sim.run(max_rounds=2, say=99)
    u = np.linalg.norm(sc.pos() - sim.p0, axis=1)
    assert 0.5 < u.max() < 12 and census(sc.pos(), sc.Z, sc.box) == {}


def test_verlet_conserves_energy():
    pytest.importorskip("torch")
    w = water(15.0)
    sc = Scene(w, "spcfw")
    sc.md.gamma = 1.0
    sc.md.run(200.0)
    sc.md.gamma = 0.0
    e0 = sc.md.e + sc.md.kinetic()
    sc.md.run(400.0)
    assert abs(sc.md.e + sc.md.kinetic() - e0) / len(w["Z"]) < 1e-3


def test_new_event_type(tmp_path):
    """Adding a kind of damage: one class for how often and where, one function for what it does."""

    @handler("push")
    def push(ch, p, x, channel, E):
        p[int(np.linalg.norm(ch.sc.mic(p - x), axis=1).argmin())] += 0.5

    class Push(LossType):
        name = "push"

        def draw(self, scene, dose, rng):
            return (
                np.array([0.1, 0.2]),
                rng.random((2, 3)) * scene.box,
                np.array([5.0, 5.0]),
                np.full(2, "push"),
            )

        def track(self, scene, x, energy, rng):
            return Track([[x, "push", energy]])

    sc = Scene(water(), "still")
    sim = BeamDamage(sc, [Push()], 1.0, tmp_path / "p.npz", settle=0, dsep=5.0).run(say=99)
    assert (np.abs(sc.pos() - sim.p0).max(1) > 0.4).sum() >= 1
    del HANDLERS["push"]


def test_models():
    names = [t.name for t in losses("events")]
    assert names[:3] == ["valence", "CK", "NK"] and names[3] == "knock-on H"
    assert len(losses("events", knock_on=False)) == 3
    assert losses("control")[0].track(None, np.zeros(3), 20.0, None).sites[0][1] == "none"


def test_ice_rules():
    """Diamond-like network of 64 oxygens: one H on every bond, two on every O."""
    a = 6.4
    f = np.array([[0, 0, 0], [0, 2, 2], [2, 0, 2], [2, 2, 0]]) / 4
    cell = np.concatenate([f, f + 0.25])
    o = (
        np.concatenate([cell + [i, j, k] for i in range(2) for j in range(2) for k in range(2)])
        * a
    )
    d = o[:, None] - o[None]
    d -= 2 * a * np.round(d / (2 * a))
    nb = np.argsort(np.linalg.norm(d, axis=2) + 99 * np.eye(64), axis=1)[:, :4]
    p = protons_on_network(o, nb, [2 * a] * 3).reshape(-1, 3, 3)
    h = p[:, 1:].reshape(-1, 3)
    e = h[:, None] - o[None]
    r = np.sort(np.linalg.norm(e - 2 * a * np.round(e / (2 * a)), axis=2), axis=1)
    assert np.allclose(r[:, 0], 0.9572) and np.allclose(
        r[:, 1], a * 3**0.5 / 4 - 0.9572
    )  # along a bond
    mid = np.sort(np.round(np.mod(h - 1e-9, 2 * a), 6).view("f8,f8,f8"), axis=0)
    assert len(np.unique(mid)) == 128


def test_sites_per_loss(table):
    """The average over energy ranges agrees with a plain average over 60,000 losses."""
    rng = np.random.default_rng(5)
    n = np.array([len(simulate_event(table, rng).sites) for _ in range(60000)])
    assert abs(sites_per_loss(table) - n.mean()) < 4 * n.std() / len(n) ** 0.5


def test_labels_follow_radicals():
    """
    An OH that takes an H from a neighbor, an H that takes one from water, and an OH that never had
    a label.
    """
    sc = Scene(water(), "still")
    ch, rng = Chemistry(sc, np.random.default_rng(0)), np.random.default_rng(1)
    p = sc.pos()
    ch.scan(p)
    a = int(ch.water_O[0])
    b = ch.nearest_water(p, p[a], skip=(a,))
    apart = np.linalg.norm(sc.mic(p[ch.water_O] - p[a]), axis=1)
    c, e = (int(ch.water_O[i]) for i in np.argsort(apart)[[-1, len(apart) // 2]])
    (ha, ga), (hb, gb), (hc, gc), (he, ge) = (ch.water_atoms(i)[1:] for i in (a, b, c, e))

    def gap(x, reach):
        """The emptiest spot near x."""
        q = x + rng.uniform(-reach, reach, (4000, 3))
        return q[np.array([np.linalg.norm(sc.mic(p - y), axis=1).min() for y in q]).argmax()]

    k1, k2 = ch.put("OH", [a, ga]), ch.put("H", [ha])
    ch.attach(p, hb, a, [ga], 0.97)  # b gives an H to a, so b is the radical now
    p[ha] = gap(p[c], 3.0)  # the free H takes one from c
    p[hc] = p[ha] + [0.0, 0.0, 0.74]
    ch.follow(p)
    assert ch.labels == {k1: ("OH", [b, gb]), k2: ("OH", [c, gc])}
    p[he] = gap(p[e], 3.0)  # e loses an H without notice
    ch.claim(p)
    assert sorted(ch.label_list()) == sorted(
        [("OH", [b, gb]), ("OH", [c, gc]), ("OH", [e, ge]), ("H", [he])]
    )


def test_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("EMDAMAGE_DATA", str(tmp_path))
    (tmp_path / "runs").mkdir()

    def make(name, **kw):
        return BeamDamage(
            Scene(water(), "still"),
            losses("events"),
            60.0,
            tmp_path / "runs" / f"{name}.npz",
            frame_step=10.0,
            cold=0,
            dsep=12.0,
            **kw,
        )

    whole = make("whole").run(save=1)
    assert whole.round > 4
    make("parts").run(max_rounds=3)
    again = make("parts", resume=True).run()
    assert again.round == whole.round and not again.q.units
    a, b = Run("whole"), Run("parts")
    assert np.array_equal(a.dose, b.dose) and np.allclose(a.pos, b.pos)
    assert len(a.dose) >= 4 and (np.diff(a.dose) > 0).all()
    assert sorted(i for x in b.rows for i in x["done"]) == list(range(len(b.file["loss_E"])))


def test_knock_on_cross_section():
    k, rng = KnockOn(8), np.random.default_rng(0)
    assert abs(k.E_max - 53.2) < 0.1
    T = k.sample(200000, rng)
    assert T.min() >= 1 and T.max() <= k.E_max
    for E in (5, 20):  # the samples follow the integrated cross section
        want = k.cross_section(E) / k.cross_section()
        assert abs((T > E).mean() - want) < 5 * np.sqrt(want / len(T))
    # carbon above 20 eV, integrated numerically from the same formula
    k = KnockOn(6)
    t = np.linspace(20 / k.E_max, 1, 200001)
    a = np.pi * 6 / 137.036 * np.sqrt(k.b2)
    f = (1 - k.b2 * t + a * (np.sqrt(t) - t)) / t**2
    pre = np.pi * (6 * 2.8179403e-5) ** 2 * (1 - k.b2) / k.b2**2
    assert abs(k.cross_section(20) / (pre * np.trapezoid(f, t)) - 1) < 1e-4


@pytest.mark.parametrize("E, labels", [(3.0, []), (25.0, ["H", "OH"])])
def test_knock_on_hydrogen(E, labels):
    sc = Scene(water(), "still")
    for seed in range(20):
        ch = Chemistry(sc, np.random.default_rng(seed))
        p = sc.pos()
        ch.scan(p)
        ch.site(p, p[31].copy(), "knock-on H", E)
        assert sorted(n for n, _ in ch.labels.values()) == labels
        ((at, left, u),) = ch.kicks
        assert at == [31] and abs(np.linalg.norm(u) - 1) < 1e-9
        assert abs(left - (E if not labels else E - 5.2 * (1 + 1.008 / 15.999))) < 1e-9
        r = np.linalg.norm(sc.mic(p[31] - p[30]))
        assert abs(r - 1.7) < 1e-6 if labels else r < 1.1


def test_knock_on_oxygen_recoils_by_its_angle():
    sc = Scene(water(), "still")
    ch = Chemistry(sc, np.random.default_rng(0))
    p = sc.pos()
    ch.scan(p)
    ch.site(p, p[30].copy(), "knock-on O", 13.3)
    ((at, left, u),) = ch.kicks
    assert at == [30] and left == 13.3 and not ch.labels
    assert abs(u[2] ** 2 - 13.3 / KnockOn(8).E_max) < 1e-9


def test_knock_on_in_a_run(tmp_path):
    sc = Scene(water(), "still")
    sim = BeamDamage(
        sc, [KnockOn(1), KnockOn(8)], dose=2e5, out=tmp_path / "k.npz", hot=200.0, cool=50.0
    )
    n = len(sim.loss["loss_E"])
    want = 2e5 * sum(KnockOn(z).cross_section() * (sc.Z == z).sum() for z in (1, 8))
    assert set(sim.loss["loss_kind"]) == {"knock-on"} and abs(n - want) < 5 * np.sqrt(want)
    sim.run(max_rounds=3)
    assert any(s.startswith("knock-on") for s, _ in sim.ch.log)


def test_repair_drops_wrong_labels():
    ch = Chemistry(Scene(water(), "still"), np.random.default_rng(0))
    good = ch.put("OH", [0, 1])
    ch.put("H3O+", [3, 4, 5])  # one H is missing
    ch.put("H", [1])  # belongs to the OH
    assert ch.repair() == 2 and list(ch.labels) == [good]


def test_nearest_atoms():
    """The local search finds the same atoms as a search over the whole box."""
    sc = Scene(water(), "still")
    ch, p = Chemistry(sc, np.random.default_rng(0)), sc.pos()
    ch.scan(p)
    for x in np.random.default_rng(1).random((20, 3)) * sc.box:
        d = np.linalg.norm(sc.mic(p - x), axis=1)
        for among in (sc.Z > 1, np.ones(len(p), bool)):
            c = np.flatnonzero(among)
            assert (ch.nearest(p, x, among, 30, r=2.0) == c[np.argsort(d[c])[:30]]).all()


def test_proton_return():
    """H3O+ and OH- at the two ends of a chain of five molecules become water."""
    x = 2.75 * np.arange(5)[:, None] * [1.0, 0, 0]
    h = np.concatenate([x[:4] + [0.98, 0, 0], x + [-0.3, 0.9, 0], x[:1] + [-0.3, -0.5, 0.8]])
    box = dict(pos=np.r_[x, h] + 3.0, Z=np.r_[[8] * 5, [1] * len(h)], box=np.array([20.0] * 3))
    sc = Scene(box, "still")
    ch, p = Chemistry(sc, np.random.default_rng(0)), sc.pos()
    ch.scan(p)
    assert sorted(ch.names) == ["H2O", "H2O", "H2O", "H3O", "OH"]
    assert len(ch.proton_return(p)) == 1 and ch.log[-1][0] == "proton return over 4 hops"
    ch.scan(p)
    assert set(ch.names) == {"H2O"}


def test_fade_rate_leaves_out_noise():
    d = np.arange(101.0)
    kept = 0.9 * np.exp(-0.3 * d) + 0.02 * np.sin(d)
    assert abs(fade_rate(d, kept) - 0.3) < 0.03


def test_pairs_from_cells():
    rng = np.random.default_rng(3)
    L = np.array([31.0, 35.0, 44.0])
    x, box = torch.tensor(rng.normal(size=(3000, 3)) * 20), torch.tensor(L)
    found = []
    for f in (pairs_bruteforce, pairs_cells):
        i, j, shift = f(x, box, 10.0)
        r = (x[j] - x[i] + shift * box).norm(dim=1)
        assert r.max() < 10.0
        found.append(np.sort((i * len(x) + j).numpy()))
    assert np.array_equal(*found)


def test_thiol_keeps_its_hydrogen():
    x = np.array([[0.0, 0, 0], [1.34, 0, 0], [-0.6, 1.7, 0], [6.0, 0, 0]]) + 5.0
    assert census(x, np.array([16, 1, 6, 1]), np.array([20.0] * 3)) == {"C1S1H1": 1, "H": 1}
