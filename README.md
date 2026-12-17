# emdamage

`emdamage` simulates the damage that a 300 kV electron beam causes in vitreous ice and proteins, and calculates HRTEM images of the damaged structure. We draw each inelastic event of the beam from the energy-loss spectrum, update the positions, energies, and charges of the atoms at that event, and then relax the structure with molecular dynamics using a machine-learned potential. The code is under active development.

## Capabilities

- **Inelastic events**: energy losses from a dielectric model of amorphous ice, K-shell losses of C, N, and O, and tracks of the secondary electrons released by each loss.
- **Radiation chemistry**: ionization and excitation of water and protein, electrons that return to ions or stay trapped, loss of CO<sub>2</sub> from carboxylates, and reactions between OH, H, and carbon radicals.
- **Knock-on**: elastic collisions of the beam with single atoms, followed by molecular dynamics.
- **Molecular dynamics**: relaxation after each event with [SO3LR](https://github.com/general-molecular-simulations/so3lr) (Kabylda, Frank, and coworkers), using a separate charge and spin for each ion and radical. Other potentials can be added.
- **Imaging**: multislice simulation of plane-wave images with lens aberrations, defocus, shot noise, and CTF correction, with or without solvent.
- **Movies and analysis**: integrated images as a function of dose, atomic displacements, fading of diffraction, and counts of each chemical species.

## Installation

We use [uv](https://docs.astral.sh/uv/) to manage the package, which requires Python 3.12 or 3.13:

```bash
git clone https://github.com/ophusgroup/emdamage.git
cd emdamage
uv sync
```

This installs everything needed for imaging, analysis, and movies on a laptop. Writing movies also requires [ffmpeg](https://ffmpeg.org/).

The damage simulations use SO3LR and require Linux with a CUDA GPU:

```bash
GIT_LFS_SKIP_SMUDGE=1 uv sync --extra so3lr
```

The variable skips a file of a dependency that is missing from its git server and is not needed here. Note that the SO3LR model weights are distributed under the CC BY-NC 4.0 license, which does not allow commercial use.

## Getting started

Set `EMDAMAGE_DATA` to a folder for simulation boxes, runs, and movies. The following commands build a box of amorphous ice, place a protein in it, simulate the damage up to 20 e/Å<sup>2</sup>, and make a movie:

```bash
export EMDAMAGE_DATA=~/data/emdamage
mkdir -p $EMDAMAGE_DATA/proteins
curl -o 1ubq.cif.gz https://files.rcsb.org/download/1UBQ.cif.gz
uv run --extra protein scripts/protonate.py 1ubq.cif.gz $EMDAMAGE_DATA/proteins/ubiquitin.npz
uv run scripts/make_ice.py --L 50
uv run --extra so3lr scripts/make_cell.py --protein ubiquitin --ice ice_50_s0 --L 66 66 66 --out ubq_66
uv run --extra so3lr scripts/run_beam.py --box ubq_66 --dose 20 --frame_step 1 --out ubq_20
uv run scripts/make_movie.py ubq_20 --title "Ubiquitin in ice"
uv run scripts/make_movie.py ubq_20 --title "Ubiquitin in ice" --close_up --fps 20 --hold 1
```

The second movie shows the protein in two large panels at a higher speed, which makes the motion easier to see.

Protein assemblies work in the same way. For apoferritin, `protonate.py --assembly` writes all 24 chains, `make_cell.py --keep_axes` keeps the symmetry axis along the beam, and `make_movie.py --slab 30` draws only the atoms in a 30 Å slab through the middle, such that the ring is visible. A box of 240,000 atoms needs about 13 GB of GPU memory.

A run can be stopped at any time and continued by adding `--resume`. Each script prints its options with `--help`.

The same steps are available in Python:

```python
from emdamage.events import losses
from emdamage.movie import DamageMovie
from emdamage.scene import Scene
from emdamage.simulate import BeamDamage

scene = Scene("ubq_66", potential="so3lr-tauri-m", T=90.0)
sim = BeamDamage(scene, losses("events"), dose=20.0, out="ubq_20.npz", frame_step=1.0)
sim.run()
```

To add a new kind of damage, define a `LossType` in `events.py`, a handler in `chemistry.py`, or both. `scripts/make_library.py` exports the atomic displacements around each event for use in other simulations, in the format described in [docs/event-library.md](docs/event-library.md).

## Physics

The page [docs/physics.md](docs/physics.md) describes each effect in the model: its probability or energy barrier, what it does to the atoms, how we implemented it, and its limitations. The simulations currently include:

- **Plasmon and valence losses** from a dielectric model of amorphous ice, and core losses of C, N, and O.
- **Secondary and Auger electrons**, followed until they can no longer excite water.
- **Ionization and excitation** of water and protein, which produce ions, radicals, H<sub>2</sub>, and CO<sub>2</sub>.
- **Electron return**, with a small share of electrons that stay trapped in the ice.
- **Radical reactions**, both during the molecular dynamics and between losses.
- **Knock-on collisions** that give energy directly to a nucleus. These are rare, with one collision above 5 eV for approximately 4000 inelastic losses in ice at 300 kV.
- **Heat and motion** of water and protein, from molecular dynamics at 90 K.

We have not yet included mass loss at surfaces, bubbles, motion of the whole film, charging of the illuminated area, the energy of electrons below 7.2 eV, or the dependence on temperature and dose rate. Several probabilities for reactions in protein are assumed, for example that ionization within 8 Å of a carboxylate removes CO<sub>2</sub> in 30% of cases. Results that depend on these numbers should be treated as qualitative, since we have not yet validated the simulated damage against measurements as a function of dose.

## Contributing

Bug reports and pull requests are welcome. Please run the tests and the linter before opening a pull request:

```bash
uv run pytest
uv run ruff check .
```

## License

`emdamage` is available under the [MIT license](LICENSE). The SO3LR model weights have their own license, see [Installation](#installation).
