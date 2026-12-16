"""Make a movie of a beam run, or still images at some doses. See `emdamage.movie.DamageMovie`."""

import argparse

from emdamage.movie import DamageMovie
from emdamage.units import data_root


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run")
    ap.add_argument("--title", default="")
    ap.add_argument("--defocus", type=float, default=20000.0, help="underfocus, A")
    ap.add_argument("--res", type=float, default=7.0, help="resolution of the images, A")
    ap.add_argument("--ice", default="ice_50_s0", help="box of ice around the cell")
    ap.add_argument("--no_charges", action="store_true", help="leave out fields of charges")
    ap.add_argument("--max_dose", type=float, help="e/A^2")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--hold", type=int, default=5, help="frames per step of dose")
    ap.add_argument("--stills", type=float, nargs="*", help="write PNGs at these doses instead")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out")
    a = ap.parse_args()
    last = max(a.stills) + 0.5 if a.stills and a.max_dose is None else a.max_dose
    m = DamageMovie(a.run, a.defocus, a.res, a.ice, not a.no_charges, title=a.title, max_dose=last)
    m.compute(a.workers)
    out = data_root() / "movies"
    out.mkdir(parents=True, exist_ok=True)
    name = a.out or a.run
    for d in a.stills or []:
        m.save_still(out / f"{name}_{d:g}.png", d)
    if not a.stills:
        m.save(out / f"{name}.mp4", a.fps, a.hold)
    print(f"{out / name}: {len(m.k)} steps to {m.dose[-1]:.2f} e/A^2")


if __name__ == "__main__":
    main()
