"""Units and constants.

Lengths are in A, times in fs, energies in eV, masses in atomic mass units, and charges in units of
the elementary charge. Spatial frequencies are in 1/A without a factor of 2 pi.
"""

from __future__ import annotations

import os
from pathlib import Path

ACC = 9.64853321e-3  # A/fs^2 per (eV/A)/amu
KB = 8.617333262e-5  # eV/K
COUL = 14.39964548  # e^2 / (4 pi eps0) in eV A
A0 = 0.529177210903  # Bohr radius, A
RY = 13.605693  # Rydberg energy, eV
MC2 = 510998.95  # electron rest energy, eV
AMU = 931.49410e6  # atomic mass unit, eV
R_E = 2.8179403e-5  # classical electron radius, A
ALPHA = 1 / 137.035999  # fine-structure constant
MASS = {1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999, 16: 32.06}
SYMBOL = {1: "H", 6: "C", 7: "N", 8: "O", 16: "S"}
ICE_DENSITY = 0.94  # g/cm^3, low-density amorphous ice


def water_per_A3(density: float = ICE_DENSITY) -> float:
    """Number of water molecules per A^3 at a density in g/cm^3."""
    return density / 18.01528 * 0.602214076


def data_root() -> Path:
    """Folder that holds all data: boxes, proteins, models, runs, events, and movies.

    Set the environment variable EMDAMAGE_DATA to choose it. The default is ~/data/emdamage.

    Returns
    -------
    Path
        The data folder, which may not exist yet.
    """
    return Path(os.environ.get("EMDAMAGE_DATA", "~/data/emdamage")).expanduser()
