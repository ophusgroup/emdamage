"""Print cross sections and rates of knock-on collisions, in ice and per atom.

The damage simulation uses the same class, see `emdamage.events.KnockOn`.
"""

from emdamage.events import KnockOn
from emdamage.tracks import LossTables
from emdamage.units import SYMBOL, water_per_A3


def main():
    """Print the tables."""
    hit = {Z: KnockOn(Z) for Z in SYMBOL}
    energies = (1, 2, 5, 10, 20, 50)
    print("element, largest transfer (eV), cross sections above", energies, "eV in barn")
    for Z, k in hit.items():
        s = " ".join(f"{1e8 * k.cross_section(E):8.3g}" for E in energies)
        print(f"{SYMBOL[Z]:2s} {k.E_max:7.1f} {s}")
    loss = 1 / LossTables().mfp
    for E in energies:
        r = water_per_A3() * (2 * hit[1].cross_section(E) + hit[8].cross_section(E))
        print(
            f"ice, above {E} eV: {1000 * r:.2e} per nm^3 per e/A^2, one per {loss / r:.0f} inelastic events"
        )


if __name__ == "__main__":
    main()
