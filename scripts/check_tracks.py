"""Compare the energy-loss model with measured and tabulated values."""

import numpy as np

from emdamage.tracks import EP2, IS_ION, N_WATER, NAMES, LossTables, simulate_event

t = LossTables()
E, dE = t.E, t.dE
n_eff = 10 * 2 / np.pi * (t.elf.sum(0) * E * dE).sum() / EP2
print(
    f"sum rule: effective electrons per molecule {n_eff:.2f} (expect 10 less the part above 20 keV)"
)
print(
    f"loss function peak at {E[np.argmax(t.elf.sum(0))]:.1f} eV (amorphous ice measured 20.4, Dickerson 2025)"
)
print(
    f"mean free path {t.mfp / 10:.0f} nm (measured 395); dipole only {1 / (t.dip.sum(0) * dE).sum() / 10:.0f} nm"
)
print(
    f"stopping {t.stop:.4f} eV/A (NIST 0.0221 at 0.94 g/cm3, all losses up to 150 keV); up to 20 keV here"
)
m = E < 100
print(
    f"mean loss {t.stop * t.mfp:.0f} eV; median {np.interp(0.5, t.cdf, E):.1f} eV; share of events above 100 eV "
    f"{1 - np.interp(100, E, t.cdf):.3f}, their share of the energy {(t.spec * E * dE)[~m].sum() / t.stop:.2f}"
)
for T in (20, 50, 100, 200, 500, 1000):
    print(
        f"electron {T} eV: inelastic mean free path {1 / np.interp(T, t.T, t.linv) / 10:.2f} nm",
        end="; ",
    )
print()
rng = np.random.default_rng(0)
ev = [simulate_event(t, rng) for _ in range(1500)]
loss = np.array([e.loss for e in ev])
ions = np.array(
    [sum(s[3] in [n for n, i in zip(NAMES, IS_ION) if i] for s in e.sites) for e in ev]
)
exc = np.array([len(e.sites) for e in ev]) - ions
print(
    f"per loss: {ions.mean():.2f} ionizations, {exc.mean():.2f} excitations; energy per ionization {loss.sum() / ions.sum():.1f} eV"
)
r_s = np.concatenate(
    [[np.linalg.norm(s[:3]) for s in e.sites[1:]] for e in ev if len(e.sites) > 1]
)
r_e = np.array([np.linalg.norm(q) for e in ev for q in e.electrons])
print(
    f"later sites from the loss: median {np.median(r_s) / 10:.1f} nm, 90% within {np.percentile(r_s, 90) / 10:.0f} nm"
)
print(
    f"electrons stop: median {np.median(r_e) / 10:.1f} nm from the loss, 10% within {np.percentile(r_e, 10) / 10:.1f} nm"
)
n = N_WATER * (0.705 * 0.94 / 0.94)
print(
    f"at 1 e/A^2: {1 / t.mfp * 1000:.2f} losses per nm3, {ions.mean() / t.mfp * 1000:.2f} ionizations per nm3, "
    f"{loss.mean() / t.mfp / N_WATER:.2f} eV per molecule (NIST 0.705)"
)
single = np.mean([len(e.sites) == 1 for e in ev])
print(f"events with a single site: {single:.2f}")
