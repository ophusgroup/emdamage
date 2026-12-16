# EMDamage

Molecular dynamics of electron beam damage in vitreous ice and protein at 300 kV, and images of the damaged atoms.

Atoms come in. The beam's inelastic events are drawn by probability. Each event changes positions, energy and charges at once. The
structure relaxes with a machine-learned potential, and the next event follows. Images of every frame come from a multislice calculation
with lens aberrations and shot noise.

Early research code. The numbers below say what it gets right and wrong so far.

## Run it

```bash
pip install -e .                                                    # imaging, analysis, movies
python scripts/make_ice.py --L 50                                   # amorphous ice
python scripts/make_cell.py --protein ubiquitin --ice ice_50_s0 --out ubq_66      # protein in ice (GPU)
python scripts/run_beam.py --box ubq_66 --dose 20 --out my_run      # beam damage (GPU)
python scripts/movie.py my_run --title "Ubiquitin in ice"           # seven panels
python scripts/movie.py my_run --layout nine --solvent smooth       # adds images without ice structure
python scripts/analyze.py my_run                                    # compare with measurements
python scripts/make_library.py my_run                               # events for other simulations, see docs/event-library.md
```

Files live in the folder `EMDAMAGE_DATA` (subfolders `boxes`, `proteins`, `models`, `runs`, `events`, `movies`), never in this repository.
The beam runs need [SO3LR](https://github.com/general-molecular-simulations/so3lr) and a CUDA GPU. Tests run on a CPU with `pytest`.

## How it is built

| Module | Job |
|---|---|
| `events.py` | Kinds of inelastic event: how often, how much energy, where. Add a `LossType` for a new one |
| `tracks.py` | Loss spectrum, mean free path and secondary electrons in ice |
| `chemistry.py` | What each channel does to atoms and charges. Add a function with `@handler("name")` for a new one |
| `simulate.py` | Main loop: draw, change, relax, save |
| `potentials/` | Potentials behind one interface, `base.Engine`. Register a new one in `ENGINES` |
| `imaging.py` | Projected potential, multislice, aberrations, defocus, shot noise, smooth or no solvent |
| `analysis.py` | Motion, fading with dose, species |

Three models use the same loop: `--model events` (ionization, excitation, returning and trapped electrons, radicals, CO2 loss), `--model heat`
(every loss becomes heat in one place) and `--model control` (no energy, for the thermal background).

The potential is SO3LR with one addition: every ion and radical carries its own charge and spin label, applied when the program starts.
With one label for the whole box, the charge of an ion spreads over all molecules. No weights are changed.

## What is calculated, assumed and missing

- **Calculated:** loss spectrum and mean free path from a dielectric model, electron tracks, motion after each event, images.
- **Assumed:** 30% chance of CO2 loss when protein is ionized next to a carboxylate, 3% of electrons trapped, energy shared between products, all
  bond breaking in protein, capture distances of radicals, and the repulsion between free H atoms and water.
- **Missing:** recombination of trapped electrons and ions at later dose (they pile up forever now), about 20% of the energy of each loss (electrons too slow to excite water), surfaces and loss of ice, motion of the whole film, and
  charge built up over the illuminated area.

First runs, ice at 90 K. The event model's numbers are scaled to the average number of damaged sites per loss, because one short run draws too few
large electron tracks. The range covers two runs (0.8 and 2 e/Å²).

| | Event model | 30 eV of heat in one molecule | Measured |
|---|---|---|---|
| Fading of the field at 3.7 Å, per e/Å² | 0.45 to 0.48 | 0.27 | 0.53, from the ice ring |
| Water motion, Å² per e/Å², summed over axes | 1.7 to 2.4 | 1.05 | 1.11, derived from the ring for a random walk |

The ring is the direct measurement. In the models about 10% of the molecules hold half or more of the mean square displacement, so it is
not a random walk with equal steps, and the two rows need not agree with each other.
