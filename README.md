<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/atomiverse-wordmark-on-dark.svg">
    <img src="docs/assets/brand/atomiverse-wordmark.svg" alt="Atomiverse" width="360">
  </picture>
</h1>

## Vision

A new way to calculate forces should open up new experiments. A researcher
who develops a better model of a material should be able to use it to find
an equilibrium structure, study vibrations or follow atoms in motion.

Atomiverse is an atomistic simulation engine built around that goal. It
lets researchers combine physical models with the algorithms that use them.
To study how a model changes a prediction, keep the system, integrator and
measurements fixed and change the source of the forces.

[User guide](docs/user-guide/index.md) · [Examples](examples/README.md) ·
[Architecture](docs/developer/architecture.md) · [Tutorials](docs/tutorial/index.md)

## From a single point to molecular dynamics

Displace one atom in a silicon crystal by 0.08 Å. What happens when you let
it go? Use [molpy](https://github.com/MolCrafts/molpy) to read the primitive
cell, then run a plane-wave density functional theory (DFT) calculation.
Pass the same method to the dynamics driver and follow the first 1.5 fs of motion.

This example uses the [Python interface](docs/user-guide/python.md) with
the `pw` and `md` modules enabled.

```python
import molpy as mp
import atomiverse as atv
from atomiverse.pw import PW, GthPseudopotential

silicon = mp.io.read_xyz(
    mp.io.Text("""2
Lattice="0 2.715 2.715 2.715 0 2.715 2.715 2.715 0"
Si 0       0       0
Si 1.4375  1.3575  1.3575
""")
)
silicon.meta["units_style"] = "metal"
mp.Element.fill_atomic_numbers(silicon)
mp.Element.fill_masses(silicon)

potential = GthPseudopotential(14, "GTH-PBE-q4")
dft = PW(potentials=[potential], ecut_ry=8.0)
dft.set_convergence(1e-6)
initial = dft.calc_energy(silicon)
assert initial.converged
print(f"Initial energy: {initial.energy_ha:.6f} Ha")

md = atv.md.MD(units="metal")
md.set_evaluator(dft)
md.set_integrator(atv.md.integrator.VelocityVerlet(0.0005))  # 0.5 fs
md.run(silicon, 3)
print(f"Kinetic energy after 3 steps: {silicon.meta['kinetic']:.6f} eV")
```

The atoms start at rest. After three steps, their kinetic energy reaches
about **0.00324 eV** as the crystal releases some of the energy stored in
the displacement. The 8 Ry cutoff and single k-point keep this example
small. For quantitative work, check convergence with respect to both.

## How the method fits into the simulation

The key line is `md.set_evaluator(dft)`. Each time the integrator needs
forces at a new geometry, the method converges the electron density and
computes forces on the nuclei. That nested loop gives you Born–Oppenheimer
molecular dynamics.

- **Compose a calculation.** The dynamics driver schedules force evaluation,
  integration, and observation. A classical pair potential and a full
  electronic-structure method can occupy the same force stage. Each method owns its
  parameters and working memory.
- **Build the execution plan once.** The driver orders the components by
  stage before the first step. Subsequent steps reuse that plan. You can
  add a temperature observer or a trajectory recorder independently of the
  integrator.
- **Choose where the work runs.** CPU and GPU backends share the same
  execution model. Each controls its own memory layout and scheduling,
  so a GPU simulation can keep its working data on the device between steps.

[Execution model](docs/developer/md-execution-model.md) ·
[Writing a component](docs/developer/extending-components.md) ·
[Backend coverage](docs/roadmap/index.md#backends)

## Working with molpy

molpy handles structure preparation, topology, force-field assignment,
and trajectory analysis. Atomiverse runs the calculation and writes the
updated positions, forces, and observables back to the system you passed in.
In the example above, you can inspect `silicon["atoms"]["x"]` immediately
after the run to see how far each atom moved.

For a molecular example, follow the [parameterization workflow](examples/python/gaff_parameterize.py)
to combine atom types assigned by molpy with partial charges calculated by
Atomiverse.

## Documentation and validation

- [Build Atomiverse](docs/user-guide/getting-started.md) · [Python guide](docs/user-guide/python.md) · [API reference](docs/api/index.md)
- [Regressions](regressions) check complete calculations against physical principles such as energy conservation. [Benchmarks](benchmarks) time Atomiverse and check each timed answer.
- [Developer manual](docs/developer/index.md) · [Source](src) · [Tests](tests)

## Speed

<p align="center"><a href="benchmarks/README.md"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks/speed-dark.svg"><img src="docs/assets/benchmarks/speed-light.svg" alt="Speed of Atomiverse next to other programs" width="100%"></picture></a></p>

Each dot is one capability, timed on the same input as the other program, which runs
on the CPU. [Benchmarks](benchmarks/README.md) says what is timed and how.

## Methods

This index groups the method families. Each linked chapter records the
current validation status and backend limits.

<!-- roadmap:start -->

<p align="center"><a href="docs/assets/roadmap/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/card-dark.svg"><img src="docs/assets/roadmap/card-light.svg" alt="Atomiverse roadmap" width="100%"></picture></a></p>

<details>
<summary><b>DFT</b> &nbsp;<sub>11 of 96 done</sub><br><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/dft-dark.svg"><img src="docs/assets/roadmap/dft-light.svg" alt=""></picture></summary>
<br>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-0-dark.svg"><img src="docs/assets/roadmap/state-0-light.svg" alt=""></picture> <b>CPU and CUDA</b> <sub>11</sub></p>
<p><kbd>LSDA (Slater+VWN5)</kbd> <kbd>LibXC 7.2.2 analytic spin PBE endpoints</kbd> <kbd>PBE</kbd> <kbd>Plane-wave DFT</kbd> <kbd>k-point RKS</kbd> <kbd>Periodic LDA / GGA</kbd> <kbd>Monkhorst–Pack k-mesh</kbd> <kbd>Block Davidson</kbd> <kbd>NC-UPF (KB)</kbd> <kbd>Explicit PW FFT grid</kbd> <kbd>FFT Poisson</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-1-dark.svg"><img src="docs/assets/roadmap/state-1-light.svg" alt=""></picture> <b>One backend</b> <sub>65</sub></p>
<p><kbd>RKS / UKS</kbd> <kbd>ROKS</kbd> <kbd>RKS / UKS analytic gradient</kbd> <kbd>UKS ΔKS frozen IMOM</kbd> <kbd>External CPU XC provider</kbd> <kbd>ROKS analytic gradient</kbd> <kbd>RKS / UKS Hessian</kbd> <kbd>RKS / UKS exact exchange override</kbd> <kbd>Molecular D3(BJ) and D3(0) three-body ATM</kbd> <kbd>Molecular PBE RKS Tkatchenko–Scheffler energy</kbd> <kbd>Molecular MBD@rsSCS</kbd> <kbd>Molecular XDM H/O free atoms</kbd> <kbd>Python access to molecular TS volumes and forces with retained RHF</kbd> <kbd>Molecular PBE RKS and UKS with D4 energy and analytic forces</kbd> <kbd>Molecular D3(BJ) through Python Evaluate</kbd> <kbd>PW92 correlation base</kbd> <kbd>PW Slater exchange with PW92 correlation</kbd> <kbd>Molecular PW86PBE</kbd> <kbd>M06-2X molecular energy and gradient</kbd> <kbd>Molecular ωB97X</kbd> <kbd>BLYP</kbd> <kbd>optB88</kbd> <kbd>B3LYP</kbd> <kbd>PBE0</kbd> <kbd>B2PLYP</kbd> <kbd>External scalar NC provider</kbd> <kbd>GPW DFT</kbd> <kbd>Γ-point RKS</kbd> <kbd>Γ / k-point UKS</kbd> <kbd>Periodic RI-MP2 / SCS-MP2 (Γ)</kbd> <kbd>PW signed MP1 forces from an empty minority seed</kbd> <kbd>PW post-force collinear minority eigenvalues and occupations</kbd> <kbd>GPW explicit Gaussian basis and GTH potential</kbd> <kbd>PW PBE fixed empty-spin mesh energy and forces</kbd> <kbd>PW same-element species</kbd> <kbd>PW independent half-step mesh offsets</kbd> <kbd>Frozen GAPW one-center Hartree correction</kbd> <kbd>Frozen GAPW one-center PBE XC correction</kbd> <kbd>Self-consistent GAPW Γ RKS PBE energy</kbd> <kbd>PW BLYP RKS and UKS Fermi–Dirac stress</kbd> <kbd>PW BLYP RKS and UKS fixed, Gaussian and MP1 stress</kbd> <kbd>Periodic UMP2 / multi-k MP2</kbd> <kbd>Charged periodic GPW cells</kbd> <kbd>Periodic GPW Python energy and forces</kbd> <kbd>Isolated GPW XDM energy from restricted PBE H/O orbitals</kbd> <kbd>Periodic analytic forces</kbd> <kbd>Harmonic crystal free energy and heat capacity</kbd> <kbd>Translational acoustic sum rule for supercell IFCs</kbd> <kbd>Directional Γ LO–TO splitting from supplied Born tensors</kbd> <kbd>DFPT</kbd> <kbd>FD phonons / ω(q)</kbd> <kbd>Berry polarization</kbd> <kbd>Phonon dynamical matrices and complex polarizations</kbd> <kbd>MLWF</kbd> <kbd>NLCC (NC core correction)</kbd> <kbd>PW charge density cutoff (ecutrho)</kbd> <kbd>GTH PP</kbd> <kbd>Martyna–Tuckerman Poisson</kbd> <kbd>OT minimizer</kbd> <kbd>Multigrid collocation</kbd> <kbd>Metallic smearing</kbd> <kbd>Bands / DOS post-process</kbd> <kbd>GPW bands / DOS</kbd> <kbd>PW projected bands and Löwdin populations</kbd> <kbd>PW bare Coulomb ions</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-2-dark.svg"><img src="docs/assets/roadmap/state-2-light.svg" alt=""></picture> <b>Partial</b> <sub>17</sub></p>
<p><kbd>RKS molecular energy</kbd> <kbd>RKS molecular gradient</kbd> <kbd>UKS molecular energy</kbd> <kbd>UKS molecular gradient</kbd> <kbd>Molecular DFT+U / ΔSCF-DFT / GKS</kbd> <kbd>PZ81 (Slater + Perdew–Zunger)</kbd> <kbd>PBEsol / revPBE / RPBE</kbd> <kbd>Meta-GGA (TPSS, r2SCAN, …)</kbd> <kbd>ωB97M-V / ωB97M (no VV10)</kbd> <kbd>CAM-B3LYP</kbd> <kbd>HF-3c / PBEh-3c / …</kbd> <kbd>Periodic DFT+U</kbd> <kbd>Periodic dispersion</kbd> <kbd>Periodic dRPA / URPA</kbd> <kbd>Periodic G0W0 / UGW</kbd> <kbd>GAPW / PAW / USPP</kbd> <kbd>Periodic cell stress</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-3-dark.svg"><img src="docs/assets/roadmap/state-3-light.svg" alt=""></picture> <b>Not started</b> <sub>3</sub></p>
<p><kbd>BP86 / other GGA catalog</kbd> <kbd>Other RSH / screened hybrids</kbd> <kbd>Other double hybrids</kbd></p>
</details>

<details>
<summary><b>Post-HF</b> &nbsp;<sub>6 of 35 done</sub><br><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/post-hf-dark.svg"><img src="docs/assets/roadmap/post-hf-light.svg" alt=""></picture></summary>
<br>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-0-dark.svg"><img src="docs/assets/roadmap/state-0-light.svg" alt=""></picture> <b>CPU and CUDA</b> <sub>6</sub></p>
<p><kbd>RMP2</kbd> <kbd>UMP2</kbd> <kbd>Frozen-core MP2</kbd> <kbd>SCS-MP2 / SOS-MP2</kbd> <kbd>FCI (determinant-driven)</kbd> <kbd>UCCSD</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-1-dark.svg"><img src="docs/assets/roadmap/state-1-light.svg" alt=""></picture> <b>One backend</b> <sub>22</sub></p>
<p><kbd>GMP2</kbd> <kbd>ROMP2</kbd> <kbd>RI-MP2</kbd> <kbd>RMP2 / UMP2 analytic gradient</kbd> <kbd>Occupied Slater geminal and Yukawa matrix elements</kbd> <kbd>ROMP2 gradient</kbd> <kbd>Canonical MP2 reduced densities</kbd> <kbd>MP2 Hessian</kbd> <kbd>RMP3</kbd> <kbd>RMP4(SDTQ)</kbd> <kbd>Fixed-orbital CASCI and FCI roots</kbd> <kbd>CC2</kbd> <kbd>CCSD</kbd> <kbd>CCSD(T)</kbd> <kbd>CCSD nuclear gradient</kbd> <kbd>CCSD one- and two-body densities</kbd> <kbd>CASCI</kbd> <kbd>DF-CASCI</kbd> <kbd>CASSCF</kbd> <kbd>SC-NEVPT2</kbd> <kbd>CASSCF analytic gradient</kbd> <kbd>CASCI analytic gradient</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-2-dark.svg"><img src="docs/assets/roadmap/state-2-light.svg" alt=""></picture> <b>Partial</b> <sub>5</sub></p>
<p><kbd>Variational selected CI</kbd> <kbd>CCSD(T) gradient / CCSD Hessian</kbd> <kbd>Open-shell / DF / F12 / local CC</kbd> <kbd>State-averaged CAS / RAS / GAS / DMRG</kbd> <kbd>CASPT2 / PC-NEVPT2 / QD-NEVPT2</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-3-dark.svg"><img src="docs/assets/roadmap/state-3-light.svg" alt=""></picture> <b>Not started</b> <sub>2</sub></p>
<p><kbd>Local / DLPNO / F12 MP2</kbd> <kbd>Heat-bath CI</kbd></p>
</details>

<details>
<summary><b>Excited states</b> &nbsp;<sub>5 of 49 done</sub><br><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/excited-states-dark.svg"><img src="docs/assets/roadmap/excited-states-light.svg" alt=""></picture></summary>
<br>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-0-dark.svg"><img src="docs/assets/roadmap/state-0-light.svg" alt=""></picture> <b>CPU and CUDA</b> <sub>5</sub></p>
<p><kbd>ΔSCF / MOM / IMOM</kbd> <kbd>Spin-conserving CIS / TDA (UHF)</kbd> <kbd>IP-ADC(2)</kbd> <kbd>CVS-IP-ADC(2)</kbd> <kbd>Direct RPA</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-1-dark.svg"><img src="docs/assets/roadmap/state-1-light.svg" alt=""></picture> <b>One backend</b> <sub>37</sub></p>
<p><kbd>CIS / TDA (RHF)</kbd> <kbd>TDHF / RPA (RHF)</kbd> <kbd>CIS(D)</kbd> <kbd>TDA-TDDFT (RKS)</kbd> <kbd>TDA-TDDFT (UKS)</kbd> <kbd>Full LR-TDDFT (RKS)</kbd> <kbd>Full LR-TDDFT (UKS)</kbd> <kbd>Spin-flip TDA / TDDFT</kbd> <kbd>Spin-resolved TDA, TDHF and TDDFT amplitudes</kbd> <kbd>CIS/TDA analytic forces</kbd> <kbd>UKS LSDA TDDFT total forces</kbd> <kbd>TDA NAC vectors</kbd> <kbd>Real-time TDHF (UHF)</kbd> <kbd>CVS TDDFT</kbd> <kbd>REW TDDFT</kbd> <kbd>ADC(2)</kbd> <kbd>ADC(2)-x</kbd> <kbd>IP-ADC(2) ionized-state one-particle densities</kbd> <kbd>CVS-IP-ADC(2)-x</kbd> <kbd>Unrestricted IP-ADC(3) on UHF</kbd> <kbd>Unrestricted CVS-IP-ADC(2)</kbd> <kbd>EA-ADC(2)</kbd> <kbd>EA-ADC(3)</kbd> <kbd>Unrestricted ADC(3) neutral excitations</kbd> <kbd>EOM-EE-CCSD</kbd> <kbd>EOM-IP / EA-CCSD</kbd> <kbd>Unrestricted EOM-EA-CCSD</kbd> <kbd>CVS-EOM-IP-CCSD</kbd> <kbd>Unrestricted EOM-IP-CCSD</kbd> <kbd>EOM-SF-CCSD</kbd> <kbd>EOM-CC2</kbd> <kbd>TD-DFTB</kbd> <kbd>G0W0 (spectral)</kbd> <kbd>G0W0 (contour deformation)</kbd> <kbd>BSE@G0W0</kbd> <kbd>Spin-conserving BSE@G0W0 (UHF)</kbd> <kbd>One-shot GF2</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-2-dark.svg"><img src="docs/assets/roadmap/state-2-light.svg" alt=""></picture> <b>Partial</b> <sub>2</sub></p>
<p><kbd>Real-time TDHF (RHF)</kbd> <kbd>sTDA / sTDDFT / sTDA-xTB</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-3-dark.svg"><img src="docs/assets/roadmap/state-3-light.svg" alt=""></picture> <b>Not started</b> <sub>5</sub></p>
<p><kbd>Real-time TDDFT</kbd> <kbd>ADC(3) / other CVS channels / ADC gradient</kbd> <kbd>EOM-DIP / DEA / other CVS channels / STEOM / gradients</kbd> <kbd>TD-DFTB excited gradient / NAC</kbd> <kbd>Self-consistent GW / RPAX / SOSEX</kbd></p>
</details>

<details>
<summary><b>Semiempirical</b> &nbsp;<sub>18 of 101 done</sub><br><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/semiempirical-dark.svg"><img src="docs/assets/roadmap/semiempirical-light.svg" alt=""></picture></summary>
<br>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-0-dark.svg"><img src="docs/assets/roadmap/state-0-light.svg" alt=""></picture> <b>CPU and CUDA</b> <sub>18</sub></p>
<p><kbd>AM1</kbd> <kbd>RM1</kbd> <kbd>Molecular NDDO SCF convergence</kbd> <kbd>NDDO one-center primitives</kbd> <kbd>NDDO two-center primitives</kbd> <kbd>MNDO</kbd> <kbd>PM3</kbd> <kbd>Nuclear forces (CHNO molecules)</kbd> <kbd>Analytic integral-derivative forces</kbd> <kbd>Evaluate composition</kbd> <kbd>Short BOMD / steepest-descent composition</kbd> <kbd>NVE energy conservation and time-step refinement</kbd> <kbd>Accepted electronic-history transactions</kbd> <kbd>Native Python AM1/RM1/MNDO/PM3</kbd> <kbd>Host edits between MD chunks</kbd> <kbd>Heat of formation (MOPAC-style)</kbd> <kbd>DFTB0</kbd> <kbd>GFN0</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-1-dark.svg"><img src="docs/assets/roadmap/state-1-light.svg" alt=""></picture> <b>One backend</b> <sub>73</sub></p>
<p><kbd>NDDO molecular dipole</kbd> <kbd>FD Hessian via vib::Hessian</kbd> <kbd>CPU NDDO SCF acceleration and input guard</kbd> <kbd>DFTB0 charge</kbd> <kbd>DFTB3 charge</kbd> <kbd>DFTB2 CM5 charges</kbd> <kbd>DFTB2 (SCC)</kbd> <kbd>DFTB3</kbd> <kbd>DFTB3 γ^h (DampXH)</kbd> <kbd>DFTB2 fixed-density band path</kbd> <kbd>DFTB3 Ewald γ</kbd> <kbd>DFTB3 live evaluators</kbd> <kbd>DFTB3 diagonal third order</kbd> <kbd>Collinear spin-DFTB2</kbd> <kbd>Molecular 3ob spin-DFTB2</kbd> <kbd>Molecular 3ob spin-DFTB3</kbd> <kbd>Molecular orbital DFTB+U</kbd> <kbd>Molecular DFTB2 D4</kbd> <kbd>Molecular LC-DFTB</kbd> <kbd>Molecular LC-DFTB forces</kbd> <kbd>Shell-resolved collinear spin</kbd> <kbd>Molecular shell-resolved SCC</kbd> <kbd>DFTB+U</kbd> <kbd>D3 dispersion (mol + Γ-PBC)</kbd> <kbd>DFTB3 D3(BJ) dispersion</kbd> <kbd>DFTB-D3 three-body (ATM)</kbd> <kbd>DFTB-D3 triclinic cell</kbd> <kbd>SK beyond H/C/N/O</kbd> <kbd>On-site correction</kbd> <kbd>Γ-point periodic DFTB2</kbd> <kbd>DFTB0 periodic</kbd> <kbd>Multi-k periodic DFTB2</kbd> <kbd>Multi-k periodic DFTB3</kbd> <kbd>DFTB2 analytic gradient / stress</kbd> <kbd>DFTB+U Γ-point cell stress</kbd> <kbd>DFTB3 k-point stress</kbd> <kbd>DFTB3 3ob phosphorus and sulfur</kbd> <kbd>DFTB3 Gamma stress</kbd> <kbd>TD-DFTB</kbd> <kbd>DFTB2 molecular Fermi filling</kbd> <kbd>DFTB2 molecular GBSA</kbd> <kbd>DFTB3 molecular Fermi filling</kbd> <kbd>DFTB2 molecular SKF import</kbd> <kbd>DFTB0 molecular Fermi filling</kbd> <kbd>DFTB2 molecular electric field</kbd> <kbd>DFTB2 valence electron count</kbd> <kbd>GFN1</kbd> <kbd>GFN1 ALPB</kbd> <kbd>GFN2 ALPB</kbd> <kbd>GFN1 integer open shells</kbd> <kbd>GFN1 Wiberg bond orders</kbd> <kbd>GFN2 static electric field</kbd> <kbd>GFN1 static electric field</kbd> <kbd>GFN2 molecular Fermi filling</kbd> <kbd>GFN2 spin-constrained Fermi filling</kbd> <kbd>GFN1 orbital spectrum</kbd> <kbd>GFN2 orbital spectrum</kbd> <kbd>GFN0 fractional occupations</kbd> <kbd>GFN2 periodic stress</kbd> <kbd>GFN1 periodic stress</kbd> <kbd>GFN2 Wiberg bond orders</kbd> <kbd>GFN1 periodic</kbd> <kbd>GFN2 periodic energy and forces</kbd> <kbd>GFN2 spin polarization</kbd> <kbd>GFN2 CPCM-X in water</kbd> <kbd>GFN0 integer open shells</kbd> <kbd>GFN2</kbd> <kbd>GFN2 GBSA</kbd> <kbd>GFN1 GBSA</kbd> <kbd>GFN2 AES (quadrupole) + self-consistent D4</kbd> <kbd>GFN2 molecular dipole and quadrupole</kbd> <kbd>IPEA-xTB</kbd> <kbd>IPEA-xTB phosphorus and sulfur</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-2-dark.svg"><img src="docs/assets/roadmap/state-2-light.svg" alt=""></picture> <b>Partial</b> <sub>2</sub></p>
<p><kbd>NDDO UHF</kbd> <kbd>Periodic / spin / ALPB / GBSA / CPCM-X / Fermi / sTDA-xTB</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-3-dark.svg"><img src="docs/assets/roadmap/state-3-light.svg" alt=""></picture> <b>Not started</b> <sub>8</sub></p>
<p><kbd>PDDG/MNDO, PDDG/PM3, PDDG/PM3-08</kbd> <kbd>PM3-CARB1 / ZNB / MAIS</kbd> <kbd>AM1/d / MNDO/d</kbd> <kbd>PM6 / PM7</kbd> <kbd>OM3</kbd> <kbd>NDDO COSMO / Γ-PBC</kbd> <kbd>LC-DFTB / Fermi filling / GBSA</kbd> <kbd>GFN-FF</kbd></p>
</details>

<details>
<summary><b>Force fields</b> &nbsp;<sub>43 of 136 done</sub><br><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/force-fields-dark.svg"><img src="docs/assets/roadmap/force-fields-light.svg" alt=""></picture></summary>
<br>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-0-dark.svg"><img src="docs/assets/roadmap/state-0-light.svg" alt=""></picture> <b>CPU and CUDA</b> <sub>43</sub></p>
<p><kbd>Harmonic bond / angle</kbd> <kbd>Fourier angle</kbd> <kbd>FENE bond</kbd> <kbd>Expanded FENE bond (fene/expand)</kbd> <kbd>Cosine angle (Kremer–Grest bending)</kbd> <kbd>Squared cosine angle (cosine/squared)</kbd> <kbd>CHARMM angle with Urey–Bradley coupling</kbd> <kbd>Multi/harmonic torsion (RB)</kbd> <kbd>CHARMM torsion</kbd> <kbd>Fourier torsion (Amber/GAFF multi-term)</kbd> <kbd>Harmonic improper</kbd> <kbd>CVFF improper (Amber/GAFF)</kbd> <kbd>Class2 quartic bond and angle, BondBond and BondAngle</kbd> <kbd>Class2 dihedral with all five cross groups</kbd> <kbd>Class2 improper with AngleAngle</kbd> <kbd>OPLS torsion</kbd> <kbd>PCFF+ LJ 9-6 / long-range Coulomb</kbd> <kbd>LJ 12-6</kbd> <kbd>r⁻⁴ attraction (force-shifted)</kbd> <kbd>Buckingham / Morse</kbd> <kbd>Born (Fumi–Tosi)</kbd> <kbd>WCA / Yukawa</kbd> <kbd>Implicit TIP4P, cutoff LJ and Coulomb</kbd> <kbd>FENE+WCA</kbd> <kbd>DPD</kbd> <kbd>Soft-core LJ / Coulomb</kbd> <kbd>Cut Coulomb</kbd> <kbd>Cut Coulomb special weights</kbd> <kbd>Screened Coulomb special weights</kbd> <kbd>Screened Coulomb weights in Python</kbd> <kbd>Fused LJ + screened Coulomb</kbd> <kbd>Open-z point-charge Ewald</kbd> <kbd>Direct Ewald / PME / SPME</kbd> <kbd>PPPM (Hockney–Eastwood, ik)</kbd> <kbd>Gaussian-charge Coulomb</kbd> <kbd>Steele 10-4-3 wall</kbd> <kbd>Fixed LJ 9-3 and 12-6 walls</kbd> <kbd>Damped shifted force Coulomb</kbd> <kbd>Mie (mie/cut)</kbd> <kbd>Wolf Coulomb</kbd> <kbd>LJ-PME</kbd> <kbd>PIM induced dipoles (SCF)</kbd> <kbd>QEq fluctuating charge</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-1-dark.svg"><img src="docs/assets/roadmap/state-1-light.svg" alt=""></picture> <b>One backend</b> <sub>87</sub></p>
<p><kbd>Hybrid bonded styles</kbd> <kbd>Permanent dipole angle</kbd> <kbd>MM3 anharmonic angle</kbd> <kbd>Anharmonic MM3 bond stretching</kbd> <kbd>Meltable wormlike chain angle (MWLC)</kbd> <kbd>Restrained harmonic bonds</kbd> <kbd>Shifted harmonic bonds with optional truncation</kbd> <kbd>Helical torsion harmonics</kbd> <kbd>Harmonic bond in squared distance</kbd> <kbd>Single Fourier angle with real order</kbd> <kbd>Nonlinear bond</kbd> <kbd>Tabulated bond</kbd> <kbd>Tabulated angle</kbd> <kbd>Gaussian mixture angle</kbd> <kbd>Tabulated dihedral</kbd> <kbd>Angle-tapered tabulated dihedral</kbd> <kbd>Generalized FENE bond (fene/nm)</kbd> <kbd>Gaussian-mixture bond free energies</kbd> <kbd>Morse bond</kbd> <kbd>Distance-dependent improper restraint</kbd> <kbd>Cosine angle with damped Buck6D endpoints</kbd> <kbd>Stretch–stretch and stretch–bend angle (cross)</kbd> <kbd>Periodic cosine angle (cosine/periodic)</kbd> <kbd>Restricted squared-cosine torsion</kbd> <kbd>Restricted squared-cosine bend</kbd> <kbd>Exponential shifted-cosine torsion</kbd> <kbd>Displaced cosine angle (cosine/shift and cosine/delta)</kbd> <kbd>Exponentially shifted cosine angle (cosine/shift/exp)</kbd> <kbd>Carbon nanotube axial stretch from chirality</kbd> <kbd>Carbon nanotube bending and buckling</kbd> <kbd>Quadratic signed torsion</kbd> <kbd>Harmonic inversion improper</kbd> <kbd>Cosine-squared improper</kbd> <kbd>Signed distance harmonic improper</kbd> <kbd>Squared distance harmonic improper</kbd> <kbd>Sixth-order class-II bend with BondBond and BondAngle</kbd> <kbd>Umbrella improper</kbd> <kbd>Spherical coupled torsions</kbd> <kbd>Uhlenbeck–Ford reference fluid</kbd> <kbd>Ewald group interaction energy and force</kbd> <kbd>Direct Ewald per-atom energy and virial</kbd> <kbd>Implicit TIP4P with screened Coulomb and ik PPPM</kbd> <kbd>Solute–solvent soft-core decoupling</kbd> <kbd>Soft-core class-II LJ 9-6</kbd> <kbd>Integrated colloid interactions</kbd> <kbd>ZBL screened nuclear repulsion</kbd> <kbd>PPPM with charge-threshold mesh assignment</kbd> <kbd>Expanded Lennard-Jones (lj/expand)</kbd> <kbd>Cubic Lennard-Jones (lj/cubic)</kbd> <kbd>Pair-specific soft-core Lennard-Jones (lj/cut/soft)</kbd> <kbd>Improved Lennard-Jones (lj/pirani)</kbd> <kbd>Force-smoothed Lennard-Jones (lj/smooth)</kbd> <kbd>Cutoff point dipoles with Lennard-Jones sites</kbd> <kbd>Force-shifted point dipoles with Lennard-Jones sites</kbd> <kbd>Staggered PPPM (ik)</kbd> <kbd>Fixed Morse wall (wall/morse)</kbd> <kbd>Force-shifted Morse (morse/smooth/linear)</kbd> <kbd>Fixed harmonic wall (wall/harmonic)</kbd> <kbd>Short-range Gaussian wells</kbd> <kbd>Cutoff Slater charge distributions</kbd> <kbd>Born–Mayer with Gaussian attraction</kbd> <kbd>Linear tabulated pair (table linear)</kbd> <kbd>Open-boundary multilevel summation for neutral point ions</kbd> <kbd>Cubic spline tabulated pair (table spline)</kbd> <kbd>Periodic FMM as MD KSpace</kbd> <kbd>Geometric and sixth-power mixing for cutoff LJ</kbd> <kbd>Extended-Lagrangian dipoles</kbd> <kbd>AMOEBA buffered 14-7 van der Waals</kbd> <kbd>Shielded QEq for neutral ReaxFF charges</kbd> <kbd>EAM</kbd> <kbd>Stillinger–Weber</kbd> <kbd>Angular-dependent potential (ADP)</kbd> <kbd>One-site concentration-dependent EAM (CD-EAM)</kbd> <kbd>REBO</kbd> <kbd>E3B explicit three-body water correction</kbd> <kbd>ReaxFF corrected bond orders and bond energy</kbd> <kbd>Classical two-body D3 dispersion (PBE)</kbd> <kbd>Tabulated three-body potentials</kbd> <kbd>Type-selective local-density embedding</kbd> <kbd>Tersoff</kbd> <kbd>Modified Tersoff bond order</kbd> <kbd>Modified Tersoff with cutoff-weighted repulsion offset</kbd> <kbd>UF3</kbd> <kbd>SDK 9-6 (lj/spica lj9_6)</kbd> <kbd>SDK angle (SPICA)</kbd> <kbd>SDK mixed 12–4, 12–5 and 12–6 pairs</kbd> <kbd>Elemental AGNI force prediction</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-2-dark.svg"><img src="docs/assets/roadmap/state-2-light.svg" alt=""></picture> <b>Partial</b> <sub>1</sub></p>
<p><kbd>MARTINI / IBI / …</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-3-dark.svg"><img src="docs/assets/roadmap/state-3-light.svg" alt=""></picture> <b>Not started</b> <sub>5</sub></p>
<p><kbd>OPLS / CMAP improper</kbd> <kbd>Reaction-field</kbd> <kbd>Drude / AMOEBA</kbd> <kbd>MEAM / ReaxFF / AIREBO</kbd> <kbd>ML potentials (ANI, MACE, DeepMD, …)</kbd></p>
</details>

<details>
<summary><b>Electrodes</b> &nbsp;<sub>13 of 29 done</sub><br><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/electrodes-dark.svg"><img src="docs/assets/roadmap/electrodes-light.svg" alt=""></picture></summary>
<br>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-0-dark.svg"><img src="docs/assets/roadmap/state-0-light.svg" alt=""></picture> <b>CPU and CUDA</b> <sub>13</sub></p>
<p><kbd>Const-pot BO (Cholesky)</kbd> <kbd>Per-electrode Ψ + η</kbd> <kbd>Constant charge (conq)</kbd> <kbd>Electroneutrality (electrode / global)</kbd> <kbd>Gaussian electrode charge</kbd> <kbd>Electrode atom forces / charging work</kbd> <kbd>QEq (bulk, ≠ electrode)</kbd> <kbd>Displacement D-field</kbd> <kbd>Constant-D polarization feedback</kbd> <kbd>PIM self-consistent dipoles</kbd> <kbd>Electrode Q(t)</kbd> <kbd>Potential profile Ψ(z)</kbd> <kbd>Voronoi volume / classical P</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-1-dark.svg"><img src="docs/assets/roadmap/state-1-light.svg" alt=""></picture> <b>One backend</b> <sub>16</sub></p>
<p><kbd>Const-pot CG</kbd> <kbd>MaZe (symplectic / adiabatic)</kbd> <kbd>Full 2D-PBC Ewald electrochemical cell</kbd> <kbd>Thomas–Fermi metallicity</kbd> <kbd>Charge ASPC predictor</kbd> <kbd>Frozen electrode atoms</kbd> <kbd>MPI charge halo</kbd> <kbd>Piston electrode (P_z)</kbd> <kbd>Finite-field + single electrode</kbd> <kbd>Normal field in open-z Gaussian electrode cells</kbd> <kbd>XL dipoles</kbd> <kbd>Dipole ⊕ electrode joint SCF</kbd> <kbd>AIM / DAIM</kbd> <kbd>Capacitance from ⟨δQ²⟩</kbd> <kbd>Species density profile ρ_s(z)</kbd> <kbd>C_QQ(τ) / elastance</kbd></p>
</details>

<details>
<summary><b>Molecular dynamics</b> &nbsp;<sub>34 of 80 done</sub><br><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/molecular-dynamics-dark.svg"><img src="docs/assets/roadmap/molecular-dynamics-light.svg" alt=""></picture></summary>
<br>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-0-dark.svg"><img src="docs/assets/roadmap/state-0-light.svg" alt=""></picture> <b>CPU and CUDA</b> <sub>34</sub></p>
<p><kbd>Velocity Verlet</kbd> <kbd>Langevin (Schneider–Stoll)</kbd> <kbd>Nosé–Hoover (single chain)</kbd> <kbd>Nosé–Hoover chain (M-chain)</kbd> <kbd>Bussi / CSVR</kbd> <kbd>DPD thermostat</kbd> <kbd>NVELimit</kbd> <kbd>Linear momentum removal (LAMMPS fix momentum N linear 1 1 1)</kbd> <kbd>Fifth-order Gear predictor–corrector</kbd> <kbd>Gaussian isokinetic / flow / transverse thermostats</kbd> <kbd>Configurational Nosé–Hoover thermostat</kbd> <kbd>NVE / NVT / NPT</kbd> <kbd>NPH (LAMMPS fix nph)</kbd> <kbd>MTK NPT (diagonal)</kbd> <kbd>Berendsen barostat</kbd> <kbd>Temperature ramp</kbd> <kbd>SHAKE / RATTLE</kbd> <kbd>SETTLE</kbd> <kbd>Freeze atoms by type</kbd> <kbd>LINCS</kbd> <kbd>Virtual sites</kbd> <kbd>External loads on virtual sites</kbd> <kbd>Oscillating E-field</kbd> <kbd>Constant E-field</kbd> <kbd>Constant-force pull</kbd> <kbd>Constant-velocity pull (prescribed motion)</kbd> <kbd>Uniaxial Deform</kbd> <kbd>Per-atom springs (LAMMPS fix spring/self)</kbd> <kbd>NVT SLLOD xy shear through a box flip</kbd> <kbd>PIMD skeleton</kbd> <kbd>Harmonic-bond FD Hessian and projected normal modes</kbd> <kbd>FD Hessian (cpu::vib::Hessian, cuda::vib::Hessian)</kbd> <kbd>Normal modes</kbd> <kbd>RRHO thermochemistry</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-1-dark.svg"><img src="docs/assets/roadmap/state-1-light.svg" alt=""></picture> <b>One backend</b> <sub>40</sub></p>
<p><kbd>Periodic temperature rescaling (TempRescale)</kbd> <kbd>Brownian dynamics</kbd> <kbd>Adaptive timestep</kbd> <kbd>Linear viscous drag (LAMMPS fix viscous)</kbd> <kbd>Line force projection (LAMMPS fix lineforce)</kbd> <kbd>Plane force projection (LAMMPS fix planeforce)</kbd> <kbd>Constant force replacement (LAMMPS fix setforce)</kbd> <kbd>Recenter an unwrapped center of mass (FixRecenter)</kbd> <kbd>Group force averaging (LAMMPS fix aveforce)</kbd> <kbd>Parrinello–Rahman NPT (full cell)</kbd> <kbd>Surface-tension NPT</kbd> <kbd>Configurational temperature in equilibrium</kbd> <kbd>Fixed specular walls (wall/reflect)</kbd> <kbd>Harmonic sphere and infinite cylinder walls</kbd> <kbd>Linearly moving LJ 9-3 wall</kbd> <kbd>Prescribed rotation about a fixed axis</kbd> <kbd>Sinusoidal cell deformation (wiggle, flip-free)</kbd> <kbd>NVT p-SLLOD (laboratory velocity coupling)</kbd> <kbd>Uniform gravity</kbd> <kbd>NVT SLLOD (fix nvt/sllod + fix deform erate, remap v)</kbd> <kbd>Linear stiffness ramp for per-atom springs</kbd> <kbd>Steered dynamics (LAMMPS fix smd cvel tether)</kbd> <kbd>Steered dynamics (LAMMPS fix smd cvel couple)</kbd> <kbd>Fixed-point center-of-mass spring tether</kbd> <kbd>Coupled group centers of mass with a harmonic spring</kbd> <kbd>HF BOMD</kbd> <kbd>KS BOMD (Gaussian)</kbd> <kbd>GPW BOMD</kbd> <kbd>PW BOMD</kbd> <kbd>AM1 BOMD</kbd> <kbd>CPMD (GPW)</kbd> <kbd>Second-gen CPMD</kbd> <kbd>XL-BOMD</kbd> <kbd>Periodic Lennard-Jones RPMD</kbd> <kbd>RPMD / PILE / contraction</kbd> <kbd>Prescribed-path nonadiabatic state propagation</kbd> <kbd>Fixed-environment partial Hessian and normal modes</kbd> <kbd>Harmonic infrared intensities</kbd> <kbd>Normal-mode reduced masses and harmonic force constants</kbd> <kbd>RRHO heat capacities</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-2-dark.svg"><img src="docs/assets/roadmap/state-2-light.svg" alt=""></picture> <b>Partial</b> <sub>4</sub></p>
<p><kbd>rRESPA (LAMMPS run_style respa)</kbd> <kbd>Langevin (middle scheme)</kbd> <kbd>General rigid bodies</kbd> <kbd>DFTB / xTB MD</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-3-dark.svg"><img src="docs/assets/roadmap/state-3-light.svg" alt=""></picture> <b>Not started</b> <sub>2</sub></p>
<p><kbd>Lees–Edwards / heat flux</kbd> <kbd>FSSH / Ehrenfest</kbd></p>
</details>

<details>
<summary><b>Sampling</b> &nbsp;<sub>8 of 37 done</sub><br><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/sampling-dark.svg"><img src="docs/assets/roadmap/sampling-light.svg" alt=""></picture></summary>
<br>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-0-dark.svg"><img src="docs/assets/roadmap/state-0-light.svg" alt=""></picture> <b>CPU and CUDA</b> <sub>8</sub></p>
<p><kbd>NVT Metropolis with shifted PairLJCut</kbd> <kbd>Translation rollback with shifted PairLJCut</kbd> <kbd>Continuous-time kMC</kbd> <kbd>Umbrella (Distance / Angle)</kbd> <kbd>Umbrella (Dihedral)</kbd> <kbd>Umbrella (aligned RMSD)</kbd> <kbd>FEP (same soft-core path)</kbd> <kbd>Bidirectional endpoint work records</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-1-dark.svg"><img src="docs/assets/roadmap/state-1-light.svg" alt=""></picture> <b>One backend</b> <sub>26</sub></p>
<p><kbd>NPT-MC</kbd> <kbd>GCMC (μVT)</kbd> <kbd>Weighted mover composition</kbd> <kbd>Local polymer rotations, pivot, reptation</kbd> <kbd>CBMC / fixed-endpoint CBMC</kbd> <kbd>ConRot / parallel rotation</kbd> <kbd>Intra-chain / inter-chain concerted rotation for semicrystalline interphases</kbd> <kbd>Generalized reptation</kbd> <kbd>Rigid molecule translations and rotations</kbd> <kbd>Semigrand transmutation</kbd> <kbd>Atom identity exchange</kbd> <kbd>Gibbs</kbd> <kbd>Wang–Landau density of states</kbd> <kbd>Umbrella (smooth coordination number)</kbd> <kbd>Python harmonic windows (distance, angle and signed torsion)</kbd> <kbd>Python harmonic window for aligned RMSD</kbd> <kbd>Flat-bottom and one-sided CV restraints</kbd> <kbd>Well-tempered metaD (1D)</kbd> <kbd>REST2 solute tempering</kbd> <kbd>Multi-CV well-tempered metaD</kbd> <kbd>T-REMD</kbd> <kbd>H-REMD (λ ladder)</kbd> <kbd>Soft-core λ TI (dU/dλ)</kbd> <kbd>Widom insertion</kbd> <kbd>Widom insertion in LJ mixtures</kbd> <kbd>Nonequilibrium switching work</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-2-dark.svg"><img src="docs/assets/roadmap/state-2-light.svg" alt=""></picture> <b>Partial</b> <sub>2</sub></p>
<p><kbd>Multi-walker / OPES / ABF</kbd> <kbd>MBAR / absolute solvation / BAR campaigns</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-3-dark.svg"><img src="docs/assets/roadmap/state-3-light.svg" alt=""></picture> <b>Not started</b> <sub>1</sub></p>
<p><kbd>WHAM (multi-window)</kbd></p>
</details>

<details>
<summary><b>Optimization</b> &nbsp;<sub>12 of 24 done</sub><br><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/optimization-dark.svg"><img src="docs/assets/roadmap/optimization-light.svg" alt=""></picture></summary>
<br>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-0-dark.svg"><img src="docs/assets/roadmap/state-0-light.svg" alt=""></picture> <b>CPU and CUDA</b> <sub>12</sub></p>
<p><kbd>L-BFGS</kbd> <kbd>Polak–Ribière⁺ CG</kbd> <kbd>Fletcher–Reeves CG</kbd> <kbd>FIRE</kbd> <kbd>Steepest descent</kbd> <kbd>Cartesian coordinates</kbd> <kbd>Fixed Cartesian atoms</kbd> <kbd>Internal / redundant internals</kbd> <kbd>Variable-cell (iso / aniso / joint atom+cell)</kbd> <kbd>Replica storage and expansion</kbd> <kbd>Dimer</kbd> <kbd>Fixed-image simplified string</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-1-dark.svg"><img src="docs/assets/roadmap/state-1-light.svg" alt=""></picture> <b>One backend</b> <sub>10</sub></p>
<p><kbd>Fixed Cartesian components</kbd> <kbd>Variable-cell (triclinic)</kbd> <kbd>NEB prescribed initial band</kbd> <kbd>CI-NEB</kbd> <kbd>Growing string</kbd> <kbd>Fixed substrate atoms in NEB and string paths</kbd> <kbd>Fixed Cartesian axes in dimer searches</kbd> <kbd>IRC</kbd> <kbd>Eigenvector-following TS</kbd> <kbd>Basin / minima hopping</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-2-dark.svg"><img src="docs/assets/roadmap/state-2-light.svg" alt=""></picture> <b>Partial</b> <sub>2</sub></p>
<p><kbd>Constrained opt</kbd> <kbd>MECP / conical intersection</kbd></p>
</details>

<details>
<summary><b>Observables</b> &nbsp;<sub>5 of 5 done</sub><br><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/observables-dark.svg"><img src="docs/assets/roadmap/observables-light.svg" alt=""></picture></summary>
<br>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-0-dark.svg"><img src="docs/assets/roadmap/state-0-light.svg" alt=""></picture> <b>CPU and CUDA</b> <sub>5</sub></p>
<p><kbd>Thermo (set_thermo)</kbd> <kbd>XyzRecorder (extxyz via molpy)</kbd> <kbd>MrecRecorder (*.mrec, molpy MrecWriter)</kbd> <kbd>PressureSeries (SLLOD −P*)</kbd> <kbd>Density cube</kbd></p>
</details>

<details>
<summary><b>Multiscale</b> &nbsp;<sub>10 of 42 done</sub><br><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/multiscale-dark.svg"><img src="docs/assets/roadmap/multiscale-light.svg" alt=""></picture></summary>
<br>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-0-dark.svg"><img src="docs/assets/roadmap/state-0-light.svg" alt=""></picture> <b>CPU and CUDA</b> <sub>10</sub></p>
<p><kbd>Mulliken</kbd> <kbd>Merz–Kollman / CHELPG</kbd> <kbd>AM1-BCC (GAFF) / ABCG2 (GAFF2)</kbd> <kbd>NPA</kbd> <kbd>Gasteiger–Marsili (PEOE)</kbd> <kbd>Hirshfeld (Gaussian proatoms)</kbd> <kbd>QEq (population analysis)</kbd> <kbd>OBC-II generalized Born with ACE</kbd> <kbd>OBC-I generalized Born with ACE</kbd> <kbd>Fixed point-charge embedding</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-1-dark.svg"><img src="docs/assets/roadmap/state-1-light.svg" alt=""></picture> <b>One backend</b> <sub>25</sub></p>
<p><kbd>Löwdin charge and spin</kbd> <kbd>Single-stage RESP from supplied potentials</kbd> <kbd>Two-stage RESP with equivalent and frozen sites</kbd> <kbd>C-PCM / COSMO / IEF-PCM</kbd> <kbd>C-PCM free-energy forces</kbd> <kbd>HCT generalized Born with ACE</kbd> <kbd>GBn2 generalized Born with ACE</kbd> <kbd>GBn generalized Born with ACE</kbd> <kbd>Linearized Poisson–Boltzmann reaction in a fixed sphere</kbd> <kbd>Molecular linearized Poisson–Boltzmann polar energy</kbd> <kbd>Vertical nonequilibrium C-PCM free energy</kbd> <kbd>Mechanical embedding</kbd> <kbd>Three-layer mechanical ONIOM</kbd> <kbd>Electrostatic embedding</kbd> <kbd>Polarizable embedding</kbd> <kbd>Two-layer ONIOM (subtractive)</kbd> <kbd>Link atoms</kbd> <kbd>QM/MM MD</kbd> <kbd>QM/MM geometry opt</kbd> <kbd>Uniform external E-field</kbd> <kbd>ECP</kbd> <kbd>x2c-1e</kbd> <kbd>Counterpoise correction</kbd> <kbd>Atoms tied to an elastic solid</kbd> <kbd>Atoms tied to a solid in another program</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-2-dark.svg"><img src="docs/assets/roadmap/state-2-light.svg" alt=""></picture> <b>Partial</b> <sub>4</sub></p>
<p><kbd>Periodic / PME QM/MM</kbd> <kbd>FDE / DMET / PBE embedding</kbd> <kbd>SAPT / EDA families</kbd> <kbd>Static coupling, heat exchange, moving contact</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-3-dark.svg"><img src="docs/assets/roadmap/state-3-light.svg" alt=""></picture> <b>Not started</b> <sub>3</sub></p>
<p><kbd>SMD / other GB models / PB / nonequilibrium PCM</kbd> <kbd>Excited-state QM/MM</kbd> <kbd>DKH / ZORA / SOC / 4c</kbd></p>
</details>

<details>
<summary><b>Hartree–Fock</b> &nbsp;<sub>0 of 51 done</sub><br><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/hartree-fock-dark.svg"><img src="docs/assets/roadmap/hartree-fock-light.svg" alt=""></picture></summary>
<br>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-1-dark.svg"><img src="docs/assets/roadmap/state-1-light.svg" alt=""></picture> <b>One backend</b> <sub>32</sub></p>
<p><kbd>RHF molecular energy</kbd> <kbd>RHF symmetry occupations</kbd> <kbd>Molecular STO-3G H through Ar</kbd> <kbd>RHF analytic gradient</kbd> <kbd>UHF molecular energy</kbd> <kbd>UHF analytic gradient</kbd> <kbd>ROHF molecular energy</kbd> <kbd>ROHF analytic gradient</kbd> <kbd>Dirac Coulomb HF</kbd> <kbd>Ground-state RHF and UHF Mulliken charge and spin in Python</kbd> <kbd>RHF analytic Hessian</kbd> <kbd>DHF point-nucleus analytic forces</kbd> <kbd>DHF Gaussian nuclei</kbd> <kbd>DHF Gaunt</kbd> <kbd>RHF dipole and traceless quadrupole via Python Evaluate</kbd> <kbd>UHF analytic Hessian</kbd> <kbd>UHF static polarizability</kbd> <kbd>RHF atomic polar tensors</kbd> <kbd>def2-mTZVP orbital basis</kbd> <kbd>k-point RHF</kbd> <kbd>k-point UHF</kbd> <kbd>DIIS</kbd> <kbd>Linear damping</kbd> <kbd>Level shift</kbd> <kbd>Hcore / MINAO initial guesses</kbd> <kbd>Superposition of atomic potentials (SAP) initial guess</kbd> <kbd>Extended Hückel initial guess</kbd> <kbd>AO cross-overlap and orbital projection</kbd> <kbd>Spin squared analysis</kbd> <kbd>RI-JK</kbd> <kbd>X2C one-electron</kbd> <kbd>Direct-SCF spinor GHF</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-2-dark.svg"><img src="docs/assets/roadmap/state-2-light.svg" alt=""></picture> <b>Partial</b> <sub>19</sub></p>
<p><kbd>GHF molecular energy</kbd> <kbd>GHF analytic gradient</kbd> <kbd>Complex spinor HF / X2C</kbd> <kbd>Delta-SCF / MOM / IMOM</kbd> <kbd>Excited UHF Löwdin charge and spin</kbd> <kbd>ROHF finite-difference Hessian</kbd> <kbd>RHF static polarizability</kbd> <kbd>HF stability analysis</kbd> <kbd>Gamma-point periodic RHF</kbd> <kbd>SOSCF</kbd> <kbd>Canonical orthogonalization</kbd> <kbd>ASPC density prediction</kbd> <kbd>Spherical AO transformations</kbd> <kbd>RI-J</kbd> <kbd>CFMM-J</kbd> <kbd>Native Rys ERI</kbd> <kbd>Device ERI</kbd> <kbd>Effective core potentials</kbd> <kbd>SCF diagonalization</kbd></p>
</details>

<details>
<summary><b>Finite elements</b> &nbsp;<sub>0 of 17 done</sub><br><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/finite-elements-dark.svg"><img src="docs/assets/roadmap/finite-elements-light.svg" alt=""></picture></summary>
<br>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-1-dark.svg"><img src="docs/assets/roadmap/state-1-light.svg" alt=""></picture> <b>One backend</b> <sub>10</sub></p>
<p><kbd>Linear elasticity (small strain, isotropic)</kbd> <kbd>Steady heat conduction</kbd> <kbd>Dynamics, vibration modes</kbd> <kbd>Quadratic tetrahedron (10 nodes)</kbd> <kbd>Quadratic hexahedron (20 nodes)</kbd> <kbd>Linear tetrahedron (4 nodes)</kbd> <kbd>Structured brick meshes</kbd> <kbd>Linear segment (2 nodes)</kbd> <kbd>Linear hexahedron (8 nodes)</kbd> <kbd>Band Cholesky (LAPACK dpbsv)</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-2-dark.svg"><img src="docs/assets/roadmap/state-2-light.svg" alt=""></picture> <b>Partial</b> <sub>5</sub></p>
<p><kbd>Plasticity, large strain, contact</kbd> <kbd>Stress and flux output</kbd> <kbd>Shells, beams</kbd> <kbd>Jacobi-preconditioned conjugate gradient</kbd> <kbd>Sparse direct, multigrid</kbd></p>
<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/roadmap/state-3-dark.svg"><img src="docs/assets/roadmap/state-3-light.svg" alt=""></picture> <b>Not started</b> <sub>2</sub></p>
<p><kbd>Several materials in one mesh</kbd> <kbd>Body forces, thermal strain</kbd></p>
</details>

<!-- roadmap:end -->

- **[Force fields](docs/roadmap/force-fields.md)** · Lennard–Jones, Buckingham, Morse, bonded and class II terms, EAM, Stillinger–Weber, Ewald, PME, PPPM, and constraints.
- **[Molecular dynamics](docs/roadmap/molecular-dynamics.md)** · Velocity Verlet, Langevin and Brownian dynamics, thermostats, barostats, rRESPA, ab initio dynamics, and path integrals.
- **[Molecular electronic structure](docs/roadmap/hartree-fock.md)** · Gaussian-basis Hartree–Fock and [DFT](docs/roadmap/dft.md), from LDA and GGA to hybrid functionals, with gradients, Hessians, and continuum solvation.
- **[Correlation](docs/roadmap/post-hf.md) and [excited states](docs/roadmap/excited-states.md)** · MPn, coupled cluster, FCI, CASSCF, NEVPT2, TDHF, TDDFT, ADC, EOM-CCSD, and many-body approaches.
- **[Periodic electronic structure](docs/roadmap/dft.md)** · Plane-wave and GPW DFT, k-point sampling, stress, bands, Berry-phase polarization, and phonons.
- **[Semiempirical and tight binding](docs/roadmap/semiempirical.md)** · MNDO, AM1, PM3, RM1, DFTB, and GFN-xTB.
- **[Sampling and free energy](docs/roadmap/sampling.md)** · Equilibrium and kinetic Monte Carlo, umbrella sampling, metadynamics, replica exchange, and thermodynamic integration.
- **[Optimization and reaction paths](docs/roadmap/optimization.md)** · L-BFGS, conjugate gradient, FIRE, NEB, dimer, and IRC.
- **[Electrochemistry](docs/roadmap/electrodes.md) and [multiscale methods](docs/roadmap/multiscale.md)** · Constant-potential and constant-charge electrodes, electric fields, QM/MM, and ONIOM.
- **[Properties](docs/roadmap/observables.md)** · Atomic charges, vibrational modes, thermochemistry, and trajectory observables.
