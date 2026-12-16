# Event library

`scripts/make_library.py <run>` writes `events/<run>.npz`: what each event of a run did to the atoms near it. Lengths in Å, energies in eV,
dose in e/Å². Read it with numpy.

| key | shape | meaning |
|---|---|---|
| `events` | JSON text | list of N events, fields below |
| `losses` | JSON text | beam losses behind these events, for example `{"ice": 75, "protein": 4}`. For an unfinished event run: share of the work done times all its losses |
| `sites_per_loss` | scalar | average number of sites per beam loss in ice, from the track model, over many losses. 1 for heat-only and control runs |
| `start` | N + 1 | event k owns rows `start[k]:start[k+1]` of the arrays below |
| `Z` | M | atomic number |
| `before`, `after` | M × 3 | positions relative to the first site of the event |
| `atom` | M | index of the atom in the run. No atom appears twice in one round |
| `moved`, `radius` | scalars | an atom is listed if it moved more than `moved` and lies within `radius` of a site |
| `still` | bool | true if positions were relaxed at 0 K, so that they hold no thermal motion |
| `box`, `dose` | 3, scalar | size of the box and dose of the whole run |

Fields of one event:

- `dose`, `round`: when it happened. All events of one round ran at the same time, far apart.
- `medium`: `ice`, `protein` (most heavy atoms nearby are protein) or `boundary`.
- `channels`: list of [name, energy], one per site. `1b1`, `3a1`, `1b2`, `2a1` and `K` are ionized shells of water (the energy is that of
  the hole). `A1B1`, `B1A1`, `RydA`, `RydC` and `Diff` are excitations. `late heat` is a reaction between losses. `heat` and `none` come
  from the heat-only and control models.
- `sites`: positions of these sites relative to the first one.
- `n_moved`, `sum_sq_O`: atoms listed, and summed squared displacement of all O atoms that belong to the event.
- `species`: change in the number of each fragment nearby, for example `{"OH": 2, "H2": 1}`.
- `charges`: [x, y, z, charge] of ions and trapped electrons nearby after the event. `charges_new` and `charges_gone` list only changes.

One beam loss can give several events, because distant sites of secondary electrons and reactions between losses count separately. Use
`losses` for rates.

A few losses in a thousand make hundreds of sites, so the number of sites in a short run can be far from the average. To correct for this,
count the sites in `channels` (without `late heat`), divide by the number of losses, and compare with `sites_per_loss`.

Dose counts finished work: the share of all clusters of sites that were simulated, times the dose of the whole run. Rounds take work out of
order, so some losses with a lower planned dose may still wait, and others with a higher one may be done.
