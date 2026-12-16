"""Write the event library of a run: what each event did to the atoms near it.

The format is described in docs/event-library.md.
"""

import argparse
import json
from collections import Counter

import numpy as np

from emdamage.analysis import Run
from emdamage.species import NICE, molecules
from emdamage.tracks import LossTables, sites_per_loss
from emdamage.units import data_root

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument(
    "--moved",
    type=float,
    help="keep atoms that moved more than this (A); default 0.1 for relaxed positions, else 0.7",
)
ap.add_argument(
    "--radius",
    type=float,
    help="and lie within this distance (A) of a site; default 15 for relaxed positions, else 9",
)
a = ap.parse_args()
r = Run(a.run)
moved, radius = a.moved or (0.1 if r.still else 0.7), a.radius or (15.0 if r.still else 9.0)
Z, npr, mic = r.Z, r.n_protein, r.mic


def names(p):
    ids, nm = molecules(p, Z, r.box)
    return ids, np.array([NICE.get(x, x) for x in nm])


def new_charges(now, old):
    """Charges of `now` that have no partner of the same sign within 1.5 A in `old`."""
    return [
        x
        for x in now
        if not any(
            x[3] == y[3] and np.linalg.norm(mic(np.array(x[:3]) - y[:3])) < 1.5 for y in old
        )
    ]


ev, start, zz, bb, aa, kk = [], [0], [], [], [], []
prev = names(r.pos[0].astype(float))
for k in range(1, len(r.k)):
    p, q, row = r.pos[k - 1].astype(float), r.pos[k].astype(float), r.row[k]
    now = names(q)
    sites = np.array(row["sites"]).reshape(-1, 3)
    if len(sites) == 0:
        continue
    unit = np.array(row.get("unit") or range(len(sites)))
    chan = row.get("channel") or [
        ("heat", float(r.file["E"]) if "E" in r.file.files else 0)
    ] * len(sites)
    drift = np.median(mic(q - p), axis=0)
    u = np.linalg.norm(mic(q - p - drift), axis=1)
    # every atom belongs to the site nearest to it, so no atom is listed twice in a round
    dist = np.array(
        [
            np.minimum(np.linalg.norm(mic(p - x), axis=1), np.linalg.norm(mic(q - x), axis=1))
            for x in sites
        ]
    )
    owner = np.where(dist.min(0) < radius, unit[dist.argmin(0)], -1)
    c0, c1 = r.row[k - 1].get("charges", []), row.get("charges", [])
    born, gone = new_charges(c1, c0), new_charges(c0, c1)
    for n in np.unique(unit):
        s, near = sites[unit == n], owner == n
        c = s[0]
        i = np.flatnonzero(near & (u > moved))
        s0, s1 = (Counter(np.array(nm)[np.unique(ids[near])].tolist()) for ids, nm in (prev, now))
        diff = {
            x: s1[x] - s0[x]
            for x in sorted(set(s0) | set(s1))
            if s1[x] != s0[x] and len(x) < 12 and x != "H2O"
        }

        def here(qs):
            out = []
            for x in qs:
                d = np.linalg.norm(mic(sites - np.array(x[:3])), axis=1)
                if d.min() < radius and unit[d.argmin()] == n:
                    out.append([*mic(np.array(x[:3]) - c).round(2).tolist(), x[3]])
            return out

        close = near & (dist[unit == n].min(0) < 9.0)
        share = close[:npr][Z[:npr] > 1].sum() / max((close & (Z > 1)).sum(), 1)
        ev.append(
            dict(
                dose=row["dose"],
                round=k,
                medium="protein" if share > 0.5 else "boundary" if close[:npr].any() else "ice",
                sites=mic(s - c).round(2).tolist(),
                channels=[chan[j] for j in np.flatnonzero(unit == n)],
                n_moved=len(i),
                sum_sq_O=float((u[near & (Z == 8)] ** 2).sum()),
                species=diff,
                charges=here(c1),
                charges_new=here(born),
                charges_gone=here(gone),
            )
        )
        zz.append(Z[i])
        bb.append(mic(p[i] - c))
        aa.append(mic(p[i] - c) + mic(q[i] - p[i] - drift))
        kk.append(i)
        start.append(start[-1] + len(i))
    prev = now
out = data_root() / "events" / f"{a.run}.npz"
out.parent.mkdir(exist_ok=True)
per_loss = 1.0 if r.one_site else sites_per_loss(LossTables())
np.savez_compressed(
    out,
    events=json.dumps(ev),
    losses=json.dumps(r.losses()),
    sites_per_loss=per_loss,
    start=np.array(start),
    Z=np.concatenate(zz).astype(np.int8),
    before=np.concatenate(bb).astype(np.float32),
    after=np.concatenate(aa).astype(np.float32),
    atom=np.concatenate(kk).astype(np.int32),
    moved=moved,
    radius=radius,
    still=r.still,
    run=a.run,
    box=r.box,
    dose=r.dose[-1],
)
ice = [e["sum_sq_O"] for e in ev if e["medium"] == "ice"]
print(
    f"{out} {len(ev)} events {dict(Counter(e['medium'] for e in ev))} from losses {r.losses()}, {out.stat().st_size / 1e6:.1f} MB"
)
print(
    f"atoms listed per event {np.mean([e['n_moved'] for e in ev]):.0f}, summed squared motion of O per event in ice {np.mean(ice) if ice else 0:.0f} A^2, "
    f"sites per loss on average {per_loss:.2f}"
)
