"""Knock-on rates at 300 kV from the McKinley-Feshbach cross section.

We print cross sections for collisions above a given energy transfer, and the rate of such
collisions in ice. The damage simulation does not include them.
"""

import numpy as np

T0, MC2, AMU = 300e3, 510998.95, 931.494e6
g = 1 + T0 / MC2
b2 = 1 - 1 / g**2
b = np.sqrt(b2)
EL = {"H": (1, 1.008), "C": (6, 12.011), "N": (7, 14.007), "O": (8, 15.999), "S": (16, 32.06)}
r_e = 2.8179403e-5  # classical electron radius, A


def tmax(A):
    return 2 * T0 * (T0 + 2 * MC2) / (A * AMU)


def sigma(Z, A, Ed):
    """Cross section for an energy transfer above Ed, in barn."""
    Tm = tmax(A)
    if Ed >= Tm:
        return 0.0
    x = Tm / Ed
    al = Z / 137.036
    # integral over transfer T of (pi Z^2 r_e^2 (1-b^2)/b^4) Tm/T^2 [1 - b^2 T/Tm + pi al b (sqrt(T/Tm) - T/Tm)]
    pre = np.pi * (Z * r_e) ** 2 * (1 - b2) / b2**2
    s = pre * ((x - 1) - b2 * np.log(x) + np.pi * al * b * (2 * np.sqrt(x) - 2 - np.log(x)))
    return s * 1e8


print("largest transfer (eV):", {k: round(tmax(A), 1) for k, (Z, A) in EL.items()})
n_w = 0.94 / 18.01528 * 602.214  # molecules per nm^3
for k, (Z, A) in EL.items():
    print(k, " ".join(f">{E:g} eV: {sigma(Z, A, E):.3g} b" for E in (5, 10, 20, 30, 50)))
for E in (5, 10, 20):
    r = n_w * (2 * sigma(1, 1.008, E) + sigma(8, 15.999, E)) * 1e-8
    print(
        f"ice, transfers above {E} eV: {r:.2e} per nm^3 per e/A^2, {r / 0.25:.2e} per inelastic event; "
        f"over 123 e/A^2 {r * 123 / n_w:.1e} per molecule"
    )
