# Physics included in emdamage

This page describes each effect in the model: how often it happens, what it does to the atoms, how we implemented it, and what its limits are. The list of physics that we have not yet included follows at the end.

Three labels show where a number comes from. **Measured** and **calculated** numbers come from the cited sources or from our own calculations. **Assumed** numbers are our choice, and results that depend on them should be treated as qualitative. Energies are in eV, lengths in Å, and doses in e/Å<sup>2</sup>. All numbers are for a 300 kV beam and ice with a density of 0.94 g/cm<sup>3</sup>.

| Effect | Condition or barrier | Result |
|---|---|---|
| [Plasmon and valence losses](#plasmon-and-valence-losses) | one per 3340 Å of ice | 2.6 ionized or excited sites on average |
| [Core losses](#core-losses) | loss above 284 (C), 401 (N), 540 eV (O) | many sites within nanometers |
| [Secondary electrons](#secondary-electrons) | energy above 7.2 eV | further ionization and excitation |
| [Ionization of water](#ionization-of-water) | 10, 13, 17, 32, or 540 eV | H<sub>3</sub>O<sup>+</sup> + OH + electron |
| [Excitation of water](#excitation-of-water) | 7 eV | H + OH, H<sub>2</sub> + 2 OH, ionization, or heat |
| [Ionization and excitation of protein](#ionization-and-excitation-of-protein) | as in water | loss of H or CO<sub>2</sub>, or heat |
| [Electron return and trapping](#electron-return-and-trapping) | 97% return, 3% stay trapped | H<sub>2</sub>O + H, or a fixed charge |
| [Radical reactions](#radical-reactions) | contact distance, no barrier | H<sub>2</sub>O, H<sub>2</sub>, H<sub>2</sub>O<sub>2</sub>, damaged side chains |
| [Knock-on collisions](#knock-on-collisions) | bond energy, 5.5 eV for H in water | fast atom, H + OH |
| [Heat and molecular dynamics](#heat-and-molecular-dynamics) | forces from SO3LR | motion of water and protein |
| [Gas products](#gas-products) | none | H<sub>2</sub> and CO<sub>2</sub> stay in the ice |
| [Trapped charge in images](#trapped-charge-in-images) | none | extra phase shift of the beam |

## Plasmon and valence losses

**Probability.** A beam electron loses the energy $E$ with a probability per path length of

$$\frac{d^2P}{dE\,dz} = \frac{1}{\pi a_0 m v^2}\,\mathrm{Im}\left[\frac{-1}{\varepsilon(E)}\right]\ln\left[1+\left(\frac{\theta_c}{\theta_E}\right)^2\right] + \text{close collisions}$$

where $a_0$ is the Bohr radius, $v$ the speed of the electron, $\theta_E$ the characteristic angle of the loss, and $\theta_c$ the angle of the Bethe ridge. The dielectric function $\varepsilon(E)$ of amorphous ice is a sum of Drude terms with the parameters tabulated by [Yoffe and coworkers](https://arxiv.org/abs/2604.01927). We add the Møller cross section for close collisions with nearly free electrons above 60 eV. The calculated mean free path is 3340 Å, compared with 3950 Å measured by Rice and coworkers (2018). The mean loss is 61 eV and the median is 28 eV. The number of losses in the box follows a Poisson distribution, with positions drawn at random. In protein the rate per volume is 1.61 times higher, which we converted from the rates per mass measured by Leapman and Sun (1995).

**Effect on the structure.** A loss does not move atoms directly. It ionizes or excites a molecule, and all later damage follows from this.

**Implementation.** Each loss is assigned to one ionization or excitation channel, with a probability given by the share of that channel in the energy-loss function at the energy $E$. An ionized molecule keeps the binding energy $B$, and the remaining energy $E - B$ goes to a secondary electron.

**Limitations.** The whole loss is placed at one point, while a plasmon is spread over nanometers before it decays. Protein uses the energy spectrum of ice. Our calculated rate for ice is 18% higher than the measured one.

## Core losses

**Probability.** The O K shell of ice is part of the dielectric function above. For C and N atoms in protein we use the Bethe cross section

$$\sigma_K = \frac{4\pi a_0^2 R^2}{T E_K}\,2b\,\ln\left(\frac{4cT}{E_K}\right), \qquad T = \frac{mv^2}{2}$$

where $R$ is the Rydberg energy, and $E_K$ is the edge energy of 284 eV for C and 401 eV for N. This gives approximately 19 and 13 kilobarn. The parameters $b = 0.9$ and $c = 0.65$ are assumed.

**Effect on the structure.** One core loss ionizes many molecules within a few nanometers, and therefore produces the strongest local damage.

**Implementation.** The loss energy above the edge is drawn from a spectrum that falls as $E^{-3.5}$ (assumed). An O K hole emits one Auger electron of 500 eV, which we follow like any other secondary electron. The molecule with the hole and one neighbor are both ionized, and 10 eV of extra heat is shared between them (assumed).

**Limitations.** For C and N losses we do not place a hole in the K shell or emit an Auger electron. The energy is instead divided in the same way as a valence loss in ice. S K-shell losses are not included.

## Secondary electrons

**Probability.** An electron with the energy $T$ travels a distance drawn from an exponential distribution until its next loss. Its mean free path comes from the same dielectric function in the optical approximation of Ashley,

$$\lambda^{-1}(T) = \frac{1}{2\pi a_0 T}\int \mathrm{Im}\left[\frac{-1}{\varepsilon(E)}\right] L\left(\frac{E}{T}\right) dE$$

where $L$ includes the exchange between the two electrons. The mean free path is approximately 16 Å at 100 eV, 25 Å at 50 eV, and 450 Å at 20 eV. The calculated average is 2.6 damaged sites for each beam loss, while 72% of the losses make a single site.

**Effect on the structure.** Secondary electrons spread the damage from one point over several nanometers.

**Implementation.** We follow every electron until its energy is below 7.2 eV, the lowest energy that can excite water. Elastic scattering randomizes its direction over a distance of 10 Å below 150 eV, which increases as $T^{1.5}$ at higher energies (assumed). The electron then comes to rest at a distance drawn from a published fit for amorphous ice (Meesungnoen and coworkers, as coded in Geant4).

**Limitations.** Below 7.2 eV an electron still loses energy to molecular vibrations, and can attach to a molecule and break it. Neither process is included. These slow electrons carry 32% of the energy of an average loss, which we do not convert to heat. The distance that they travel is also uncertain, since fits for ice and for liquid water differ by a factor of ten or more.

## Ionization of water

**Probability.** The thresholds of the ionization channels are 10 eV (1b<sub>1</sub>), 13 eV (3a<sub>1</sub>), 17 eV (1b<sub>2</sub>), 32 eV (2a<sub>1</sub>), and 540 eV (O K). Approximately 77% of all damaged sites in ice are ionizations.

**Effect on the structure.** The ionized molecule gives a proton to a neighbor:

$$\mathrm{H_2O^+ + H_2O \rightarrow H_3O^+ + OH}$$

**Implementation.** We move the H atom to the nearest water molecule, and label H<sub>3</sub>O<sup>+</sup> and OH with their charge and spin for SO3LR. The proton transfer releases 1 eV as motion of both molecules. Deeper holes add heat of 3 eV (3a<sub>1</sub>) or 7 eV (1b<sub>2</sub>). A 2a<sub>1</sub> hole ionizes a second molecule and adds 2 eV. These energies are assumed.

**Limitations.** The proton transfer is instantaneous. H<sub>2</sub>O<sup>+</sup> does not migrate through the ice, and it does not oxidize protein nearby.

## Excitation of water

**Probability.** An excited molecule chooses between the following outcomes. The probabilities are those of [Shin and coworkers (2021)](https://escholarship.org/uc/item/7np880f2), which were fitted to measured yields in liquid water.

| Excitation | H + OH | H<sub>2</sub> + 2 OH | Ionization | Heat only |
|---|---|---|---|---|
| A<sup>1</sup>B<sub>1</sub> | 65% | 0 | 0 | 35% |
| B<sup>1</sup>A<sub>1</sub> | 29.25% | 3.25% | 50% | 17.5% |
| Rydberg and diffuse bands | 0 | 0 | 50% | 50% |

**Effect on the structure.** The molecule splits into radicals, or turns its energy into heat.

**Implementation.** Splitting uses the O–H bond energy of 5.2 eV. Half of the remaining energy becomes motion of the H atom away from the OH, and the other half heats the OH. For the H<sub>2</sub> channel we place H<sub>2</sub> next to the O atom, which takes an H atom from a neighbor, and the energy above 5.8 eV becomes heat. In a self-ionization, the energy above 10 eV becomes heat and the rest follows the ionization above.

**Limitations.** The probabilities are for liquid water and may differ in ice at 90 K. The equal split of the energy is assumed.

## Ionization and excitation of protein

**Probability.** The sites come from the same tracks as in water. An ionization removes CO<sub>2</sub> with a probability of 30% if a carboxylate (Asp, Glu, or the C terminus) is within 8 Å, and an H atom from carbon otherwise. An excitation removes an H atom from carbon in 50% of cases, and heats the 8 nearest atoms otherwise. All of these probabilities and distances are assumed.

The loss of CO<sub>2</sub> has two steps. First, the positive charge must reach a carboxylate, which becomes a radical:

$$\mathrm{R{-}COO^- \rightarrow R{-}COO^{\bullet} + e^-, \qquad R{-}COO^{\bullet} \rightarrow R^{\bullet} + CO_2}$$

With SO3LR we calculate a barrier of 0.54 eV for the second step in acetate, compared with more than 2.3 eV for the intact ion. Thermal energy cannot cross this barrier at 90 K, so CO<sub>2</sub> can leave only while the site is still hot from the ionization.

**Effect on the structure.** The protein is left with a carbon radical, and with a free H atom or a CO<sub>2</sub> molecule next to it.

**Implementation.** We place the products by hand, with CO<sub>2</sub> at a distance of 2.4 Å from the carbon atom that it leaves. A C–H bond takes 4.3 eV, and half of the remaining energy becomes motion of the H atom. The ejected electron and the proton are assumed to combine, so that a damaged protein site is neutral.

**Limitations.** The probability of 30% is a guess for both steps together. We plan to replace it by the calculated barrier and a probability for the charge transfer that is fitted to measured CO<sub>2</sub> loss. We have not compared the barrier from SO3LR with a more accurate method. Disulfide bonds, peptide bonds, and aromatic rings have no reactions of their own, and damage does not depend on the type of residue apart from the carboxylates.

## Electron return and trapping

**Probability.** Each freed electron returns to a positive ion with a probability of 97%, and stays trapped with a probability of 3%. We chose this value from the yield of trapped electrons in crystalline D<sub>2</sub>O ice at 77 K, 0.1 per 100 eV (Kawabata, Buxton, and Salmon, 1979).

**Effect on the structure.** The return of an electron splits the ion into water and an H atom:

$$\mathrm{H_3O^+ + e^- \rightarrow H_2O + H}$$

**Implementation.** Electrons return 300 fs after the ionization. Of the stored energy, 3.4 eV becomes motion, divided equally between the H atom and the water molecule. A trapped electron is a fixed negative charge at the point where its track ends, and its H<sub>3</sub>O<sup>+</sup> remains in the ice. When a later loss comes within 6 Å of the electron or the ion, the electron is released and returns to the nearest H<sub>3</sub>O<sup>+</sup> (assumed).

**Limitations.** The delay of 300 fs is assumed. Trapped electrons enter the images, but they do not exert forces on the atoms. Attachment of electrons to protein is not included.

## Radical reactions

**Probability.** Radicals react when they are closer than a capture distance. All distances are assumed, and no reaction has a barrier.

| Reaction | Condition | When |
|---|---|---|
| H + OH → H<sub>2</sub>O | 2.0 Å | during motion |
| H + H → H<sub>2</sub> | 1.6 Å | during motion |
| OH + OH → H<sub>2</sub>O<sub>2</sub> | 2.2 Å, or 3.2 Å between losses | both |
| C<sup>•</sup> + H, OH, or C<sup>•</sup> | 1.9, 2.0, and 1.75 Å | during motion |
| OH + H–C → H<sub>2</sub>O + C<sup>•</sup> | 1.9 Å from O to H | during motion |
| OH + H<sub>2</sub> → H<sub>2</sub>O + H | 4.0 Å | between losses |
| H<sub>3</sub>O<sup>+</sup> + OH<sup>−</sup> → 2 H<sub>2</sub>O | connected hydrogen bonds | between losses |

**Effect on the structure.** Most radicals recombine to water. The others leave H<sub>2</sub>, H<sub>2</sub>O<sub>2</sub>, and protein with missing H atoms or with bonds to new groups.

**Implementation.** During the molecular dynamics we look for radicals in contact every 40 fs, and remove their labels so that SO3LR forms the bond. The change of the potential energy becomes motion of the product. Losses in a small volume are milliseconds or more apart, which is too long to simulate. We therefore let every free H atom find a radical before the next loss. It reacts with the nearest radical at a distance $d$ with the probability $R/d$, where $R = 3$ Å, and otherwise with one of the others, chosen with weights $1/d$. This is the result for a random walk near a spherical trap. The released heat, for example 4.5 eV for H + OH, is added at the start of the next round.

**Limitations.** Reaction rates do not depend on temperature or dose rate. OH radicals move only during the molecular dynamics. We label only H, OH, ions of water, and carbon radicals, so other fragments of protein are treated by SO3LR as molecules with closed shells.

## Knock-on collisions

**Probability.** A beam electron gives the energy $E$ directly to a nucleus with the McKinley–Feshbach cross section

$$\frac{d\sigma}{dE} = \pi Z^2 r_e^2\,\frac{1-\beta^2}{\beta^4}\,\frac{E_{max}}{E^2}\left[1 - \beta^2\frac{E}{E_{max}} + \pi\alpha Z\beta\left(\sqrt{\frac{E}{E_{max}}} - \frac{E}{E_{max}}\right)\right]$$

$$E_{max} = \frac{2E_0(E_0 + 2mc^2)}{Mc^2}$$

where $r_e$ is the classical electron radius, $\beta = v/c$, $\alpha$ the fine-structure constant, $E_0$ the beam energy, and $M$ the mass of the atom.

| Element | $E_{max}$ (eV) | σ above 5 eV (barn) | σ above 20 eV (barn) |
|---|---|---|---|
| H | 845 | 45 | 11 |
| C | 71 | 117 | 18 |
| N | 61 | 133 | 19 |
| O | 53 | 149 | 19 |
| S | 27 | 249 | 11 |

In ice this gives one collision above 5 eV for approximately 4000 inelastic losses. Knock-on is therefore a minor effect at 300 kV.

**Effect on the structure.** The atom recoils. An H atom in water leaves its molecule if it receives more than 5.5 eV, which is the bond energy of 5.2 eV plus the energy of the recoiling OH. An O atom usually takes its H atoms with it, and the molecule collides with its neighbors.

**Implementation.** We draw all collisions above 1 eV, and give the kinetic energy to one atom. Momentum conservation sets the angle between the recoil and the beam, $\cos^2\varphi = E/E_{max}$, such that most atoms recoil almost perpendicular to the beam. An H atom above the bond energy of water (5.2 eV) or of C–H (4.3 eV) is labeled as a radical and keeps the remaining energy. For all other atoms, molecular dynamics decides whether bonds break.

**Limitations.** Screening by the electrons of the atom and collisions below 1 eV are not included. A fast H atom can travel farther than the size of the box. We have not tested SO3LR for such violent collisions, and broken bonds between heavy atoms do not receive radical labels.

## Heat and molecular dynamics

**Conditions.** Every energy listed above as heat or motion is added to the velocities of the atoms at the site, in random directions and without net momentum. All barriers for structural changes, such as breaking hydrogen bonds or moving a water molecule past its neighbors, come from the forces of SO3LR.

**Effect on the structure.** Water molecules near a site melt for a short time and change places, and the protein relaxes into the space that becomes available. Repeated losses move the water by a random walk.

**Implementation.** Each round contains many losses that are at least 18 Å apart, since these do not influence each other. After the products are placed, we run 1.1 ps in which a Langevin bath at 90 K acts only on atoms farther than 9 Å from a site. We then cool all atoms for 0.3 ps, and relax for 0.4 ps at 0 K to obtain positions without thermal motion. The time step changes with the fastest atom, up to 0.5 fs. Ions and radicals have their own charge and spin in SO3LR. We added a repulsion between free H atoms and water, because SO3LR binds them too strongly (the target curve is assumed).

**Limitations.** The volume of the box is fixed, so the ice cannot expand, flow, or lose density. Fast runs with shorter relaxation times or a smaller distance between losses let hot regions overlap, and should be used only for demonstrations. Amorphous ice from a small box also has its first diffraction ring at 3.5 to 3.6 Å, compared with 3.7 Å in measurements.

## Gas products

**Conditions.** H<sub>2</sub>, CO<sub>2</sub>, and H<sub>2</sub>O<sub>2</sub> form in the reactions above.

**Effect on the structure.** These molecules stay where they form, and push water and protein aside.

**Implementation.** They move as ordinary molecules during the molecular dynamics. H<sub>2</sub> can also react with OH between losses.

**Limitations.** The total simulated time is only nanoseconds, so gas molecules do not diffuse far, do not escape, and do not collect into bubbles. Leapman and Sun (1995) observed H<sub>2</sub> bubbles in frozen hydrated organic specimens above approximately 100 e/Å<sup>2</sup>.

## Trapped charge in images

**Conditions.** Images include the fields of H<sub>3</sub>O<sup>+</sup> ions and trapped electrons, see [electron return and trapping](#electron-return-and-trapping).

**Effect on the images.** Each charge adds a smooth phase shift around it, which becomes visible at low resolution.

**Implementation.** The Coulomb potential is divided by a dielectric constant of 3.1 and added to the potential of the atoms in the multislice simulation. The box is neutral as a whole.

**Limitations.** The dielectric constant is one number for ice and protein. Charge that builds up over the illuminated area is not included.

## Physics not yet included

- **Mass loss at surfaces.** The box is periodic. Water, H<sub>2</sub>, and fragments of protein cannot leave the specimen, and the film does not become thinner.
- **Bubbles.** Gas does not diffuse between losses, and the pressure of H<sub>2</sub> does not build up in pockets.
- **Motion of the film.** Doming, buckling, stress release, and flow of the ice over distances larger than the box are missing.
- **Charging of the illuminated area.** Emission of secondary electrons leaves the film positively charged, which deflects the beam and can move the film.
- **Slow electrons.** Energy lost to vibrations below 7.2 eV, and bonds broken by electron attachment, are missing.
- **Charge migration.** Positive charges do not move from water to protein or along the protein.
- **Residue chemistry.** Disulfide bonds, peptide bonds, aromatic side chains, and metal centers have no reactions of their own.
- **Temperature and dose rate.** The reactions between losses have no rates. The simulation therefore cannot predict the difference between liquid nitrogen and liquid helium temperatures.
- **Beam heating.** The average temperature of the specimen does not increase with the dose rate.
- **Ice preparation.** The box does not include stress from vitrification, the air–water interface, or crystalline ice.
