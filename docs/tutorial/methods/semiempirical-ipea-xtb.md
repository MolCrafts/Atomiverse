# IPEA-xTB

IPEA-xTB (Ásgeirsson, Bauer, Grimme, *Chem. Sci.* **8**, 4879 (2017)) is a
special-purpose **GFN1 reparameterization for vertical ionization potentials
and electron affinities**, built for a QCEIMS mass-spectrometry context. The
Hamiltonian skeleton is GFN1 (EHT \(H^0\) from overlap, shell-resolved
Klopman–Ohno SCC, on-site third-order \(\Gamma q^3\), exponential pair
repulsion, D3(BJ) with the GFN1 damping set) but with extra \((n+1)s\)
functions on B/C/N/O/F, Klopman–Ohno \(g_{\exp}=1\), and its own
\(k_{s,p,d,\mathrm{sp},\mathrm{diff}}\) / onsite / repulsion numbers. It is not
GFN1, not GFN2, not DFTB3.

The concrete method is `cpu::semiempirical::IPEA{charge, multiplicity}`
(defaults 0 and 1) with the setters `set_convergence` (1e-8), `set_max_iter` (250),
`set_mixing` (0.4), `set_compute_vip` and `set_compute_vea`, and the results
`last_vip()` / `last_vea()` (Frame energy unit). It has static tables for H/B/C/N/O/F/Si/P/S/Cl/Br/I.
`IPEA` is mounted on `cpu::Evaluate` at `evaluate::Phase::evaluate` (energy on
`kEnergy` [eV], forces on `kAtom_f*` [eV/Å], ΔSCC IP/EA on the result
accessors) and on `cpu::vib::Hessian` at
`vib::Phase::force`. The sections cover restricted open- and closed-shell free energies, analytic
forces, vertical IP/EA, and the FD Hessian on methane. See also
[Ch. 17 Semiempirical AM1](../ch17-semiempirical-am1.md) and
[Ch. 14 Vibrations](../ch14-vibrations.md).

For a molecule, `calc_energy`, `calc_forces` and `single_point` register a
full neighbor list. When mounting the method on a CPU driver, call
`set_neighbor` with a cutoff larger than the longest distance between
atoms throughout the run, including any displacements for a Hessian.
Measure distances on the unwrapped molecule in the driver's length unit.
The skin is extra space for motion. Missing partners cause an error before
the method writes energy, charges or forces.

## Python single point

This example uses an isolated NH₂ radical with seven valence electrons.
Supply coordinates in Å and atomic numbers for H, B, C, N, O, F, Si, P, S, Cl, Br or I.
`calc_energy(frame)` gives energy and charges. `calc_forces(frame)`
also gives the signed analytic forces.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([7, 1, 1], dtype=np.uint32))
atoms.insert("x", np.array([0.0, 0.96, -0.24]))
atoms.insert("y", np.array([0.0, 0.0, 0.93]))
atoms.insert("z", np.zeros(3))
frame["atoms"] = atoms

method = atv.semiempirical.IPEA(charge=0, multiplicity=2)
method.set_compute_vip(True, daughter_multiplicity=1)
method.set_compute_vea(True)  # defaults to a singlet for this parent
forces = method.calc_forces(frame)
print(method.last_energy(), method.last_vip(), method.last_vea())  # eV
print(method.last_charges())  # parent charges in e
print(method.last_bond_orders())  # dimensionless, both axes in Frame order
print(method.last_dipole())  # x, y, z in e·Bohr
print(forces)  # eV/Å
print(method.last_scc_iterations(), method.last_scc_residual())  # steps, e
```

Each enabled gap adds one SCC calculation at the parent coordinates.
Removal increases charge by one, addition decreases it by one. For parent
multiplicity \(M=2S+1\), select a positive \(M-1\) or \(M+1\) independently
for each ion. The default is \(M-1\) except for singlets, which give doublets.
For example, `method.set_compute_vea(True, daughter_multiplicity=3)`
selects a triplet anion without changing the cation. Repeat `calc_forces`
or `calc_energy` after changing a setting.

Read the resolved spins from `vip_multiplicity` and `vea_multiplicity`.
Disable a calculation with `set_compute_vip(False)` or `set_compute_vea(False)`,
omitting the spin. Its multiplicity then reads `None` and its gap reads NaN.
The Frame, SCC diagnostics, energy, charges and forces describe the parent.
Both gaps use the same energy unit as the Frame.

## Polar molecules with Evaluate

For a closed-shell molecule containing H, C, N and O, select the same
device for the method and the driver. See the
[semiempirical roadmap](../../roadmap/semiempirical.md) for coverage.
This example uses water away from its equilibrium geometry.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(30.0)  # Angstrom
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008]))  # u
atoms.insert("x", np.array([0.0, 0.96, -0.24]))
atoms.insert("y", np.array([0.0, 0.0, 0.93]))
atoms.insert("z", np.zeros(3))
frame["atoms"] = atoms

method = atv.semiempirical.IPEA(device="cuda", with_forces=True)
driver = atv.Evaluate(device="cuda", units="metal")
driver.set_neighbor(atv.neighbor.NeighborList(2.0, 0.3))  # cutoff and skin in Angstrom
driver.set_evaluator(method)
driver.run(frame)
print(frame.meta["energy"], frame["atoms"]["fx"])  # eV and eV/Angstrom
print(method.last_charges())  # e
```

The Coulomb interaction extends across the whole molecule. Set the cutoff
above the largest unwrapped separation, without counting the skin.
Standalone calls to `calc_energy(frame)` or `calc_forces(frame)` supply
their own list. SCC requires both a maximum shell change below `tol`
(default 1e-8 e) and an energy change below 1e-8 Hartree. At 300 K the
energy-weighted density uses the same fractional occupations as the
ordinary density. The overlap force uses the potential at the accepted
output populations.

For large matrices the device first tries trace-correcting purification.
This constructs the occupied subspace directly. A bound on the orbital
gap determines whether thermal populations are negligible. A projector
can supply an energy for the convergence test only when the one-spin
occupation error has Frobenius norm below 2e-13. During mixing alone,
the bound can be one millionth of the previous charge residual, capped
at 1e-8.

When the gap is too small, the device solves for the full spectrum.
After two thermal solves, it stops trying purification.
Instead it uses the first-order response of the Fermi occupations and
orbitals to predict shell charges. The chemical potential changes with
the levels to keep the electron count fixed. If progress stalls, a full
solve refreshes the reference spectrum and orbitals and starts a new
mixing history. The energy-change test requires two consecutive full
solves on this path. Forces use the final full density and
energy-weighted density.

Two matrix products in the prediction use single precision for changes
from the reference, so their rounding errors shrink as the potential
approaches the reference. The reference density, shell sums, full
solves and forces use double precision. Prediction can change the
sequence of SCC steps. To compare forces and individual charges on
narrow-gap clusters, tighten the shell tolerance on both devices with
`method.set_convergence(1e-11)` (in electrons).

## Parent orbitals

After either `calc_energy(frame)` or `calc_forces(frame)`, read the orbitals
of the parent even when you also request the ion energies.

```python
levels = method.last_orbital_energies()  # eV, lowest first
occupations = method.last_occupations()  # electrons per spatial orbital
print(levels, occupations, method.last_homo_lumo_gap())  # gap in eV
```

The arrays are independent copies and include all virtual levels. Each
occupation adds the alpha and beta populations at 300 K. The gap uses the
integer alpha electron count before thermal smearing. For the NH₂ doublet
above, four alpha electrons give a gap of `levels[4] - levels[3]`.
This spacing comes from one parent spectrum. The vertical IP and EA use
differences between total free energies of separate charge states.

Levels and gaps stay in eV for every Frame unit style. Before the first
successful evaluation, after a failed call or after changing an SCC control,
the arrays are empty and the gap is NaN. The gap is also NaN if every
spatial orbital holds an alpha electron.

## Ground-state bond orders and dipole

After either energy or force evaluation, both arrays describe the parent
even if both vertical gaps were requested. Each call returns an independent
NumPy copy. The symmetric \(N \times N\) Wiberg matrix has a zero diagonal.
It includes all off-site blocks of the density-overlap product \(PS\),
so the entry for atoms A and B is
\(\sum_{\mu\in A,\nu\in B}(PS)_{\mu\nu}(PS)_{\nu\mu}\).

For an open shell, add the same contraction with the spin density
\(P_\alpha-P_\beta\) to that with the total density \(P_\alpha+P_\beta\).

The molecular dipole includes the electronic distribution within and
between atoms. It is measured about the input Cartesian origin.
Translating a molecule of charge \(Q\) by \(\mathbf{t}\) Bohr adds
\(Q\mathbf{t}\) to the dipole in e·Bohr. Before a successful evaluation
or after a failed one, `last_bond_orders()` has shape `(0, 0)` and
`last_dipole()` raises `RuntimeError`.

## Borane and silane ions

Use atomic number 5 for boron in BH₃ and 14 for silicon in SiH₄.
Both neutral molecules are singlets. This example requests both vertical
gaps for distorted silane at 300 K.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([14, 1, 1, 1, 1], dtype=np.uint32))
atoms.insert("x", np.array([0.0, 0.89, -0.81, 0.83, -0.90]))
atoms.insert("y", np.array([0.0, 0.84, -0.90, -0.82, 0.88]))
atoms.insert("z", np.array([0.0, 0.80, 0.87, -0.91, -0.85]))
frame["atoms"] = atoms

method = atv.semiempirical.IPEA()
method.set_compute_vip(True)
method.set_compute_vea(True)
method.calc_forces(frame)
print(method.last_vip(), method.last_vea())  # eV
```

Both results already include the calibration shift. For the Mulliken charges
and forces of an ion, use the same coordinates with
`IPEA(charge=1, multiplicity=2)` for removal or
`IPEA(charge=-1, multiplicity=2)` for attachment.

**Caution for SiH₄⁻.** At this geometry both tblite 0.8.0 and xtb 6.8.0
give a Mulliken charge of −7.13 e on Si and a vertical affinity of
236.47 eV with the IPEA parameters. Starting from the neutral solution
gives the same result. The extreme charge separation makes this affinity
physically unreliable even though the charge iterations converge.

## Vertical gaps of methyl halides

Use the same coordinates for the neutral molecule and both ions. The
following example sets the halogen's z coordinate in Å. Each neutral has
14 valence electrons. At 300 K the singlet has seven electrons of each
spin. The cation and anion are doublets with spin populations (7, 6) and
(8, 7), respectively. Each state uses one spatial spectrum for both spins.

```python
import atomiverse as atv
import molpy
import numpy as np

for halogen, height in [(9, 1.39), (17, 1.83), (35, 1.94), (53, 2.14)]:
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([6, halogen, 1, 1, 1], dtype=np.uint32))
    atoms.insert("x", np.array([0.0, 0.08, 1.03, -0.50, -0.57]))
    atoms.insert("y", np.array([0.0, -0.06, 0.06, 0.91, -0.84]))
    atoms.insert("z", np.array([0.0, height, -0.37, -0.33, -0.42]))
    frame["atoms"] = atoms

    method = atv.semiempirical.IPEA()
    method.set_convergence(2e-7)
    method.set_compute_vip(True)
    method.set_compute_vea(True, daughter_multiplicity=2)
    forces = method.calc_forces(frame)
    print(halogen, method.last_energy(), method.last_vip(), method.last_vea())  # eV
    print(method.last_charges(), forces)  # neutral, e and eV/Å
```

Subtract the [calibration shift](#ipea-xtb-vip) once from each free energy
difference. Keep the sign of the affinity. At these fixed geometries the
reference gaps from xtb 6.8.0 are as follows.

| Molecule | Vertical ionization potential (eV) | Vertical electron affinity (eV) |
| --- | ---: | ---: |
| CH₃F | 12.54745 | −1.29275 |
| CH₃Cl | 11.16878 | −1.18142 |
| CH₃Br | 11.16846 | −1.69925 |
| CH₃I | 10.29443 | −1.69807 |

The Frame and the SCC residual and iteration count describe the neutral
molecule after either or both ion calculations. To get the anion forces,
call `atv.semiempirical.IPEA(charge=-1, multiplicity=2).calc_forces(frame)`
on the same geometry.

## Isolated Born–Oppenheimer dynamics

For a neutral, closed-shell molecule containing only H, B, C, N, O, F, Si, P, S, Cl, Br and I, attach
IPEA to the MD force slot.
Leave both ion calculations off. This water example runs four NVE steps
of 0.1 fs each. The box keeps the molecule away from boundaries and the
electronic calculation treats it as isolated.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008]))  # u
atoms.insert("x", np.array([5.0, 5.96, 4.76]))  # Å
atoms.insert("y", np.array([5.0, 5.0, 5.93]))
atoms.insert("z", np.full(3, 5.0))
atoms.insert("vx", np.array([0.2, 1.1, -0.6]))  # Å/ps
atoms.insert("vy", np.array([-0.1, 0.4, 0.8]))
atoms.insert("vz", np.array([0.3, -0.7, 0.5]))
frame["atoms"] = atoms

method = atv.semiempirical.IPEA()
md = atv.md.MD(units="metal")
md.set_integrator(atv.md.integrator.VelocityVerlet(0.0001))  # ps
md.set_neighbor(atv.neighbor.NeighborList(3.0, 0.3))  # Å
md.set_evaluator(method)
md.run(frame, 0)  # prepare forces without moving the nuclei
print(frame["atoms"]["fx"])  # eV/Å
md.run(frame, 2)
md.run(frame, 2)
print(frame.meta["energy"], method.last_scc_residual())  # eV, e
```

To restart, save the Frame after a successful call, including all three
full-step velocity columns. A fresh driver with the same settings recomputes
the initial forces. If SCC fails, the call raises `RuntimeError`. Restore the
last saved Frame before retrying because the failed call can leave a partial
step in memory.

## Method

For charge \(Q\) and multiplicity \(M\), let \(N=\sum_A n_A^\mathrm{val}-Q\).
The two spin populations \(N_{\alpha,\beta}=(N\pm(M-1))/2\) must be integers
between zero and the number of spatial orbitals. A parent needs at least one
electron. Removing the only electron gives a zero-electron singlet.

At each SCC step the two spins share one spatial eigensystem \(HC=SC\varepsilon\).
Separate chemical potentials fix the two Fermi–Dirac populations at 300 K.
Write \(f_i=f_{i\alpha}+f_{i\beta}\). The density \(P=C\,\mathrm{diag}(f)\,C^T\)
and the Pulay matrix \(W=C\,\mathrm{diag}(f\varepsilon)\,C^T\) use this sum.
At fixed spin populations the occupation derivative cancels the entropy
derivative. The analytic force is the negative gradient of the free energy

\[
F = E + k_BT\sum_{i,\sigma}\left[f_{i\sigma}\ln f_{i\sigma}
              +(1-f_{i\sigma})\ln(1-f_{i\sigma})\right],
\]

where the internal energy is

\[
E = E_{H^0} + E_{\gamma} + E_{\Gamma} + E_{\mathrm{rep}} + E_{\mathrm{D3}}
  = \mathrm{Tr}(P H_0)
  + \tfrac12 q\,\gamma\,q
  - \tfrac13 \sum_A \Gamma_A q_A^3
  + E_{\mathrm{rep}}
  + E_{\mathrm{D3}}.
\]

| Term | Role |
| ---- | ---- |
| \(E_{H^0}=\mathrm{Tr}(P H_0)\) | Occupied density on a CN-shifted EHT Hamiltonian; extra \((n+1)s\) on B/C/N/O/F; \(S\) from Stewart STO-\(n\)G |
| \(E_\gamma=\tfrac12 q\,\gamma\,q\) | Shell-resolved Klopman–Ohno SCC (**\(g_{\exp}=1\)**, harmonic-mean hardness) |
| \(E_\Gamma=-\tfrac13\sum_A\Gamma_A q_A^3\) | On-site third-order (atomic, not shell-resolved); frozen-\(q\) \(\partial E_\Gamma/\partial R=0\) |
| \(E_{\mathrm{rep}}\) | Classical pair \(Z^{\mathrm{eff}}_A Z^{\mathrm{eff}}_B\,e^{-\sqrt{\alpha_A\alpha_B}\,r^{1.5}}/r\) |
| \(E_{\mathrm{D3}}\) | Molecular D3(BJ); GFN1 set \(s_6=1\), \(s_8=2.4\), \(a_1=0.63\), \(a_2=5.0\) (xtb \(s_9=0\)) |

1. **Basis / overlap.** Per-element Stewart STO-\(n\)G primitives. H: 1s (4G, valence) + 2s (3G,
   polarization, Gram–Schmidt against 1s), i.e. hydrogen is double-ζ.
   B/C/N/O/F: 2s + 2p (6G) **plus** 3s (3G, extra \((n+1)s\), Gram–Schmidt
   against valence s). Cartesian overlap \(S_{\mu\nu}\) from Gaussian product
   integrals. CH₄: **13 AO**, 11 shells, 8 electrons (C contributes 5 AO vs
   GFN1’s 4).
   Si, P, S and Cl use 3s, 3p and 3d shells. Br uses 4s, 4p and 4d, and I uses
   5s, 5p and 5d. Each contributes nine orbitals. The s and p functions use
   six Gaussians each. For Br and I their exponents coincide at unit Slater
   exponent, following Pietro et al. ([4sp](https://doi.org/10.1021/ic50210a005),
   [5sp](https://doi.org/10.1021/ic50225a013)). The five real d functions
   use four Gaussians each. The empty d shell has valence scaling.
   The s–d and p–d interactions use the mean of the two shell factors.
   The overlap and its analytic derivative use the same real solid harmonics.
   B supplies three valence electrons with shell occupations (2, 1, 0).
   Its three levels have zero coordination shift.
   Si supplies four with occupations (2, 2, 0).
   F, Cl, Br and I each supply seven valence electrons with reference occupations
   (2, 5, 0). The diffuse 3s on F is orthogonal to its 2s orbital.
2. **EHT \(H^0\).** On-site \(h_l - k_{\mathrm{CN},l}\,\mathrm{CN}_A\) with D3
   exponential coordination numbers (Pyykkö \(r_{\mathrm{cov}}\), \(k_1=16\)).
   Off-site
   \[
   H^0_{\mu\nu}
     = \tfrac12(h_\mu+h_\nu)\,k_{\mu\nu}
       \bigl(1+k_{\mathrm{poly},\mu}\sqrt{R/(r_\mu+r_\nu)}\bigr)
       \bigl(1+k_{\mathrm{poly},\nu}\sqrt{R/(r_\mu+r_\nu)}\bigr)
       S_{\mu\nu},
   \]
   \(k_{\mu\nu}\) from \(k_s=2.15\), \(k_p=2.30\), \(k_d=2.00\), \(k_{sp}=2.25\),
   \(k_{\mathrm{diff}}=2.25\) (polarization shells), and
   \(k_{\mathrm{EN}}=-7\times10^{-3}\) on \((\Delta\chi)^2\). No GFN1 pair
   scales \(k_{\mathrm{HH}}\) / \(k_{\mathrm{NH}}\).
3. **SCC.** Shell excess populations \(q_i = n_i - n_i^0\) are the negatives of xtb Mulliken charges. Klopman–Ohno
   \(\gamma_{ij}\) with **\(g_{\exp}=1\)** (GFN1 uses 2) and harmonic-mean
   shell hardness. On-site third-order \(E_{\Gamma}=-\frac13\sum_A\Gamma_A q_A^3\)
   uses \(q_A=\sum_{i\in A}q_i\). Hence \(V_i=(\gamma q)_i-\Gamma_A q_A^2\)
   and \(H_{\mu\nu}=H^0_{\mu\nu}+S_{\mu\nu}(V_i+V_j)/2\).
   Anderson mixing (`mix_beta`, 6 to 16 residuals depending on the shell count)
   until \(\max|\Delta q_{\mathrm{shell}}| < \texttt{tol}\)
   and the free energy change is below \(10^{-8}\) Hartree.
   If the largest charge residual fails to improve over a full mixing
   history, the solver clears that history and takes damped steps.
   Extrapolation resumes when the residual improves or the free energy
   stops decreasing.
4. **Repulsion.**
   \[
   E_{\mathrm{rep}}
     = \sum_{A<B}
       \frac{Z_A^{\mathrm{eff}} Z_B^{\mathrm{eff}}}{R}
       \exp\bigl(-\sqrt{\alpha_A\alpha_B}\,R^{1.5}\bigr).
   \]
5. **Dispersion.** Molecular D3(BJ), GFN1 set above. The halogen-bond
   correction is identically 0 on CH₄ and is not implemented.

Parameter path: static tables → D3 exponential CN → shifted atomic levels
\(\varepsilon_{A\ell}\) → \(H/S\) → generalized eigen → Mulliken shell \(q\) →
Anderson SCC → repulsion/D3 → \(E/F\), with tables in
`basis_data/ipea_tables.h`. Unsupported \(Z\) throws.

**IPEA vs GFN1 on Td CH₄:**

| Knob | IPEA-xTB | GFN1-xTB ([`gfn1-xtb-organic`](semiempirical-gfn1-xtb.md#gfn1-xtb-organic)) |
| ---- | -------- | ----------------------------- |
| Extra AO | \((n+1)s\) on B/C/N/O/F | H 2s polarization only |
| CH₄ AO / shells | 13 / 11 | 12 / 10 |
| \(k_s, k_p, k_{sp}, k_{\mathrm{diff}}\) | 2.15, 2.30, 2.25, 2.25 | 1.85, 2.25, 2.08, 2.85 |
| \(g_{\exp}\) | 1 | 2 |
| Pair \(k_{\mathrm{HH}}, k_{\mathrm{NH}}\) | none | 0.96, 1.04 |
| D3(BJ) | same GFN1 set | same |
| xtb \(E_{\mathrm{tot}}\) | **−4.670476737294 Eh** | −4.274232224875 Eh |
| Product | energy / \(G\) / FD \(H\) + ΔSCC IP/EA with `ipeashift` | energy / \(G\) / FD \(H\) only |

| Path | Role |
| ---- | ---- |
| `ipea.h` | Public `IPEA` |
| `basis_data/ipea_tables.h` | Static IPEA H/B/C/N/O/F/Si/P/S/Cl/Br/I rows + global scales + `kIpeaShiftEv` / `kIpeaEtempK` |
| `src/cpu/semiempirical/ipea.cpp` | Stewart overlap / extra 3s / EHT+SCC / rep / D3 / analytic \(\nabla E\); ΔSCC and thermal spin occupations |
| `tests/cpu/semiempirical/test_ipea.cpp` | Rejected elements and spins, SCC on water, borane, silane and methyl halide ions and gaps, geometry refresh |

## Common setup

Tetrahedral CH₄ (energy, VIP/VEA and Hessian sections; the same xyz as
[`gfn1-xtb-organic`](semiempirical-gfn1-xtb.md#gfn1-xtb-organic), so the two
Hamiltonians are discriminated on one molecule): C at the origin, H at
\(\pm s,\pm s,\pm s\) with \(s=1.09/\sqrt{3}\), \(r(\mathrm{C{-}H})=1.09\) Å,
charge 0, closed shell (`--uhf 0`, `multiplicity = 1`), cubic
\(L = 20\) Å cell.

| Atom | \(Z\) | \(x\) | \(y\) | \(z\) |
| ---- | ----: | ----: | ----: | ----: |
| C | 6 | 0 | 0 | 0 |
| H | 1 | \(s\) | \(s\) | \(s\) |
| H | 1 | \(s\) | \(-s\) | \(-s\) |
| H | 1 | \(-s\) | \(s\) | \(-s\) |
| H | 1 | \(-s\) | \(-s\) | \(s\) |

```cpp
cpu::Frame frame(5);
const double s = 1.09 / std::sqrt(3.0);
const double x[5] = {0, s, s, -s, -s};
const double y[5] = {0, s, -s, s, -s};
const double z[5] = {0, s, -s, -s, s};
const int Z[5] = {6, 1, 1, 1, 1};
for (int i = 0; i < 5; ++i) {
    frame.span(kAtom_atomic_number)[i] = Z[i];
    frame.span(kAtom_x)[i] = x[i];
    frame.span(kAtom_y)[i] = y[i];
    frame.span(kAtom_z)[i] = z[i];
    frame.span(kAtom_mass)[i] = (i == 0) ? 12.011 : 1.008;
    frame.span(kAtom_tag)[i] = i + 1;
}
frame.box = cpu::Box::cubic(20.0);
```

Units: \(E\) [eV] on `kEnergy`; \(\mathbf{R}\) [Å]; \(\mathbf{F}\) [eV/Å].
Conversion: \(E[\mathrm{eV}] = E[\mathrm{Ha}] \times 27.211386245988\)
(`units::kHartreeInEv`; forces via
`units::kHartreePerBohrInEvPerAngstrom`).

Build with `-DATV_BUILD_SEMIEMPIRICAL=ON -DATV_BUILD_EVALUATE=ON`, plus
`-DATV_BUILD_VIB=ON` for the Hessian section.

## Oracle {#oracle}

The reference is **xtb 6.7.1** (`OMP_NUM_THREADS=1`). To select IPEA, point
`XTBPATH` at a directory whose `param_gfn1-xtb.txt` is a copy of
`param_ipea-xtb.txt`; xtb then prints the `I P E A - x T B` banner. Commands:

```bash
# XTBPATH dir whose param_gfn1-xtb.txt is a copy of param_ipea-xtb.txt
export XTBPATH=/path/to/ipea-parameters
export OMP_NUM_THREADS=1
xtb mol.xyz --gfn 1 --chrg 0 --uhf 0 --sp      # energy; --acc 0.01 --grad / --vipea / --acc 0.01 --hess
```

```text
oracle: xtb
oracle_version: 6.7.1
```

**Td CH₄ transcript** (default `--acc 1.0`): 13 AO, 8 electrons, HOMO–LUMO
7.751 eV, 8 SCC iterations.

| Term | Ha (`--sp`) | Ha (`--vipea`) | Ha (`--hess`) |
| ---- | --: | --: | --: |
| SCC (electronic) | −4.766828456418 | −4.766828456418 | −4.766828456418 |
| → electrostatic | 0.001132006161 | 0.001132005712 | 0.001132006171 |
| repulsion | 0.096806468732 | 0.096806468732 | 0.096806468732 |
| dispersion | −0.000454749608 | −0.000454749608 | −0.000454749608 |
| halogen | 0 | 0 | 0 |
| **Total** | **−4.670476737294** | **−4.670476737294** | **−4.670476737294** |

The total is −127.09014645 eV.

The [reference record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/ipea-xtb/REFERENCE.md)
also covers water, ammonia and formaldehyde with xtb 6.8.0. The oxygen shell
polynomial uses the xtb atomic radius of 0.64 Å. Coordination uses 0.63 Å.

## Limitations

- **H/B/C/N/O/F/Si/P/S/Cl/Br/I tables only.** Unsupported \(Z\) throws.
- **Restricted spin treatment.** Both spins use one Hamiltonian with no
  spin-polarization term. The parent and each requested ion must fit the basis.
- **Halogen bonding.** Neither F nor Cl has a CXB coefficient in the IPEA
  parameter set. The separate halogen-bond correction for Br or I with
  N, O, P or S acceptors is omitted. This geometry term cancels from vertical
  gaps at fixed coordinates but can affect absolute energies and forces for
  such contacts. None of the methyl halides above has an acceptor.
- No ALPB/GBSA, CPCM-X/ddCOSMO, PBC, sTDA or electronic temperature
  setting. GFN-FF is classical and outside this method.

Sibling methods: GFN0 [`gfn0-xtb-forces`](semiempirical-gfn0-xtb.md#gfn0-xtb-forces) /
[`gfn0-xtb-analytic-hessian`](semiempirical-gfn0-xtb.md#gfn0-xtb-analytic-hessian);
GFN1 [`gfn1-xtb-forces`](semiempirical-gfn1-xtb.md#gfn1-xtb-forces); GFN2
[`gfn2-xtb-forces`](semiempirical-gfn2-xtb.md#gfn2-xtb-forces), AES-in-Fock
[`gfn2-aes-fock`](semiempirical-gfn2-xtb.md#gfn2-aes-fock), GFN1/2 Hessian
[`gfn-xtb-analytic-hessian`](semiempirical-gfn2-xtb.md#gfn-xtb-analytic-hessian).

## References

- V. Ásgeirsson, C. Bauer, S. Grimme, *Chem. Sci.* **8**, 4879 (2017),
  DOI [10.1039/c7sc00601b](https://doi.org/10.1039/c7sc00601b)
- C. Bannwarth, E. Caldeweyher, S. Ehlert, A. Hansen, P. Pracht, J. Seibert,
  S. Spicher, S. Grimme, *WIREs Comput. Mol. Sci.* **11**, e01493 (2021)
  (xtb)
- xtb inputs and outputs: [`tools/tb_oracle/inputs/xtb`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/tb_oracle/inputs/xtb)

## ipea-xtb-small — Td CH₄ energy {#ipea-xtb-small}

### Summary

IPEA-xTB total energy on isolated tetrahedral methane: IPEA gives
**−4.670476737294 Eh**, GFN1 −4.274232224875 Eh on the same geometry.

```cpp
cpu::semiempirical::IPEA ipea;
ipea.set_convergence(1e-8);          // max_iter stays at the default 250
ipea.calc_energy(frame);
const double e_eV = frame.meta.get(kEnergy);  // [eV]
```

### Validation (vs xtb)

Command: `xtb mol.xyz --gfn 1 --chrg 0 --uhf 0 --sp` (xtb default
`--acc 1.0`). xtb gives −4.670476737294 Eh = −127.09014645 eV in 8 SCC
iterations; Atomiverse differs by \(1.4\times10^{-7}\) eV.

xtb takes 0.02 s as a process (0.005 s printed) and Atomiverse 0.01 s with one
thread.

## ipea-xtb-forces — analytic nuclear forces, off-eq CH₄ {#ipea-xtb-forces}

### Summary

Closed-form nuclear gradient of IPEA-xTB on off-equilibrium methane. After
one shell-resolved Klopman–Ohno SCC (\(g_{\exp}=1\)), forces are
\(\mathbf{F}=-\nabla E\) at that density — Hellmann–Feynman + Pulay on
\(\partial S\), CN/shell-polynomial chains, \(\partial\gamma/\partial R\),
pair repulsion, and D3(BJ) — written to `frame.span(kAtom_f*)` in eV/Å. This
is the quantity of xtb `--grad` with the IPEA parameters, not a \(6N\) energy
finite-difference.

### Ionic forces

The gradient is taken at the frozen SCC density. xtb prints \(\nabla E\)
[Eh/\(a_0\)]; Atomiverse stores \(\mathbf{F}=-\nabla E\) [eV/Å]:

\[
\mathbf{F}_A = -\frac{\partial E}{\partial\mathbf{R}_A}
=
\mathbf{F}_A^{H_0+\mathrm{Pulay}}
+ \mathbf{F}_A^{\mathrm{CN}}
+ \mathbf{F}_A^{\gamma}
+ \mathbf{F}_A^{\mathrm{rep}}
+ \mathbf{F}_A^{\mathrm{D3}},
\]

with pairwise accumulation (antisymmetrized bond contributions) plus CN
chains:

| Term | Contraction (schematic) |
| ---- | ----------------------- |
| Electronic \(H_0\) + Pulay | \(2\,\mathrm{Tr}\!\bigl((P\odot H_0'-W)\,\partial S/\partial R + P\,\partial\Pi/\partial R\,S\bigr)\) plus SCC shift \(V_i=\sum_j\gamma_{ij}q_j-\Gamma_A q_A^2\) on \(S\); \(W=\sum_i n_i\varepsilon_i\,c_ic_i^\top\) |
| CN / shell-poly chain | \(\sum_\ell(\partial E/\partial h_\ell)\,(-k_{\mathrm{CN},\ell}\,\partial\mathrm{CN}/\partial R)\) plus \(\partial\Pi/\partial R\) of the EHT polynomial |
| SCC \(\gamma\) (frozen \(q\)) | \(q_i q_j\,(\partial\gamma_{ij}/\partial R)\) from Klopman–Ohno \(\partial\gamma/\partial r\) (\(g_{\exp}=1\)) |
| Third-order \(\Gamma\) | on-site; frozen-\(q\) contribution is identically 0 |
| Repulsive | \(\partial E_{\mathrm{rep}}/\partial R\) of the \(e^{-\sqrt{\alpha_A\alpha_B}\,r^{1.5}}/r\) pair |
| D3 | Analytic two-body D3(BJ) forces (`gpw::D3MolecularWorkspace`, GFN1 damping) |

### System and settings

The Td CH₄ with H1 scaled so \(r(\mathrm{C{-}H1})=1.20\) Å (one C–H stretched
1.09 → 1.20 Å, so \(\|F\|\neq 0\)); closed shell, `charge = 0`; SCC at class
defaults `tol = 1e-8`, `max_iter = 250`; xtb `--acc 0.01` (SCF
\(10^{-8}\) Eh).

| Atom | \(Z\) | \(x\) [Å] | \(y\) [Å] | \(z\) [Å] |
| ---- | ----: | ----: | ----: | ----: |
| C | 6 | 0 | 0 | 0 |
| H1 (stretched) | 1 | 0.692820323028 | 0.692820323028 | 0.692820323028 |
| H2 | 1 | 0.629311793417 | −0.629311793417 | −0.629311793417 |
| H3 | 1 | −0.629311793417 | 0.629311793417 | −0.629311793417 |
| H4 | 1 | −0.629311793417 | −0.629311793417 | 0.629311793417 |

```cpp
cpu::semiempirical::IPEA ipea;            // charge 0, multiplicity 1
cpu::Evaluate eval;
eval.set_units("metal");                  // Å, eV
eval.set_neighbor(cpu::NeighborList<>{3.0, 0.3});  // cutoff and skin in Å
eval.on(evaluate::Phase::evaluate).add_ref(ipea);
eval.build();
eval.run(frame);
// Energy: frame.meta.get(kEnergy) [eV]; forces: kAtom_fx / fy / fz [eV/Å]
```

### Validation (xtb)

Command: `XTBPATH=… xtb mol.xyz --gfn 1 --chrg 0 --uhf 0 --acc 0.01 --grad`.
Conversion
\(F=-\nabla E\times\) `units::kHartreePerBohrInEvPerAngstrom`.

**xtb \(\nabla E\) [Eh/\(a_0\)]**:

| Atom | \(\partial E/\partial x\) | \(\partial E/\partial y\) | \(\partial E/\partial z\) |
| ---- | ------------------------: | ------------------------: | ------------------------: |
| C | −3.5026444745746×10⁻² | −3.5026444745746×10⁻² | −3.5026444745746×10⁻² |
| H1 (stretched) | +4.0716066407528×10⁻² | +4.0716066407528×10⁻² | +4.0716066407528×10⁻² |
| H2 | −1.7357154065799×10⁻³ | −1.9769531276008×10⁻³ | −1.9769531276009×10⁻³ |
| H3 | −1.9769531276008×10⁻³ | −1.7357154065799×10⁻³ | −1.9769531276008×10⁻³ |
| H4 | −1.9769531276008×10⁻³ | −1.9769531276007×10⁻³ | −1.7357154065798×10⁻³ |

xtb also printed TOTAL ENERGY **−4.662477307157 Eh**,
\(\|\nabla E\|=0.093201061537\) Eh/\(a_0\), 13 AO / 11 shells / 8 electrons,
HOMO–LUMO 7.618 eV, 10 SCC iterations.

**xtb energy decomposition (Eh):**

| Term | Eh |
| ---- | --: |
| SCC (electronic) | −4.745157981515 |
| → electrostatic | 0.000977581394 |
| repulsion | 0.083136092009 |
| dispersion | −0.000455417651 |
| halogen | 0 |
| **Total** | **−4.662477307157** |

| Quantity | xtb 6.7.1 | Difference of Atomiverse |
| -------- | --------: | -----------------------: |
| \(E\) | **−4.662477307157 Eh** | \(1.2\times10^{-7}\) eV |
| \(F_{C,x}\) | **+1.801132205114 eV/Å** | \(1.3\times10^{-7}\) eV/Å |
| \(F_{H1,x}\) | **−2.093704314111 eV/Å** | \(1.7\times10^{-7}\) eV/Å |

The analytic forces agree with central differences of the energy
(\(h=10^{-4}\) Å) within \(2\times10^{-8}\) eV/Å.

### Performance

The analytic path is one SCC + one gradient; a \(6N\) FD would need 30 energy
solves on 5 atoms. xtb takes 0.004 s and Atomiverse 1.035×10⁻³ s with one
thread.

## ipea-xtb-vip — vertical IP/EA, Td CH₄ vs xtb `--vipea` {#ipea-xtb-vip}

### Summary

Use three fixed-geometry free energies for the requested parent and two
daughter spins. The overlap factorization and geometry terms are shared.
Both ions start from the converged parent shell populations. Each has
fresh mixing history and fills the parent Hamiltonian with its own spin counts
on the first iteration. Repulsion and dispersion cancel
in both differences.

### Method

\[
\mathrm{IP}_v = \bigl(F(N-1)-F(N)\bigr)[\mathrm{eV}] - \Delta_{\mathrm{IPEA}},
\qquad
\mathrm{EA}_v = \bigl(F(N)-F(N+1)\bigr)[\mathrm{eV}] - \Delta_{\mathrm{IPEA}}.
\]

\(\Delta_{\mathrm{IPEA}} = 4.8455\,\mathrm{eV}\) is `ipeashift` from
`param_ipea-xtb.txt`. In-tree constant

\[
\texttt{kIpeaShiftEv}
  = 1.78069 \times 0.1 \times 27.21138505
  \approx 4.8455\,\mathrm{eV}
\]

(`kXtbEvInHartree = 1/27.21138505`; tblite GAM3-style scale; the public energy
conversion stays 27.211386245988). The tetrahedral methane cation
has five electrons in the triply degenerate \(t_2\) shell. The spin-up
levels are full and each spin-down level carries \(2/3\) electron. This
thermal distribution follows from the spectrum, without a degeneracy cutoff.

```cpp
cpu::semiempirical::IPEA ipea;
ipea.set_compute_vip(true);
ipea.set_compute_vea(true);
ipea.set_convergence(1e-8);
ipea.calc_energy(frame);
const double e_eV = frame.meta.get(kEnergy);  // N-electron [eV]
const double vip = ipea.last_vip();          // IP_v [eV]
const double vea = ipea.last_vea();          // EA_v [eV]
```

### Validation

For the methane test with \(s=0.629118\) Å along each body-diagonal axis,
tblite 0.8.0 IPEA1-xTB gives **13.009544 eV** for removal and **−1.455951 eV**
for attachment to a singlet parent. Both daughters are doublets.

For distorted allyl in `IPEA.CalcForcesMatchesAllylSpinStatesAndVerticalGaps`, the neutral doublet has nine alpha and
eight beta electrons. Separate tblite 0.8.0 single points at 300 K,
accuracy 0.01 and a 250-iteration limit give the following calibrated gaps.

| Daughter multiplicity | VIP (eV) | VEA (eV) |
| --- | ---: | ---: |
| Singlet | 7.509005 | 0.547018 |
| Triplet | 11.221397 | −1.462487 |

The C++ checks use absolute tolerances of \(10^{-4}\) eV per free energy
and gap, \(10^{-4}\) e per charge and \(10^{-3}\) eV/Å per signed force
component. With `--uhf 1 --vipea` and the IPEA parameters, xtb 6.8.0 prints
7.5090 and 0.5470 eV for the singlet daughters.

## ipea-xtb-analytic-hessian — FD Hessian, Td CH₄ vs xtb `--hess` {#ipea-xtb-analytic-hessian}

### Summary

Choose a consistent charge and multiplicity for an isolated H/B/C/N/O/F/Si/P/S/Cl/Br/I molecule.
For a physical spectrum, optimize the geometry first. The example uses
the fixed methane geometry from the xtb comparison.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([6, 1, 1, 1, 1], dtype=np.uint32))
s = 0.629311793417  # Å
atoms.insert("x", np.array([0.0, s, s, -s, -s]))
atoms.insert("y", np.array([0.0, s, -s, s, -s]))
atoms.insert("z", np.array([0.0, s, -s, -s, s]))
frame["atoms"] = atoms

driver = atv.vibration.Hessian()
driver.set_neighbor(atv.neighbor.NeighborList(3.0, 0.3))  # Å
driver.set_evaluator(atv.semiempirical.IPEA())
result = driver.run(frame)
print(result.hessian.shape, result.hessian[0, 0])  # (15, 15), eV/Å²
print(result.frequencies)  # nine modes in cm⁻¹
```

Registration copies charge, multiplicity, `tol`, `max_iter` and `mix_beta`.
The driver disables vertical IP and EA for each displacement. Each run solves the ground state at the input geometry
once to initialize the shell populations for both signs of every displacement.
Each displaced calculation starts with fresh mixer history and must meet the
same SCC thresholds. The supplied method's results stay unchanged.
Configure the evaluator before the first run. You can reuse the driver
with another frame. Use `atv.single_point` for the equilibrium energy.

Both programs differentiate analytic gradients. To compare with xtb 6.8.0, use
the raw symmetrized matrix in `hessian.out`, in atom-major xyz order. The ordinary
xtb `hessian` file contains the projected matrix transformed back into
Cartesian units. Frequencies come from mass weighting and projection of
the rigid translations and rotations.

### Method

Central FD of the analytic forces, then symmetrized. With \(g=-F\) and
\(h=10^{-3}\) Å (`cpu::vib::kHessianStepAngstrom`):

\[
H_{ij}
  \approx
  \frac{g_i(+h\,e_j)-g_i(-h\,e_j)}{2h},
  \qquad
  H\leftarrow\tfrac12(H+H^\top).
\]

For \(N=5\) this is a fixed **\(6N=30\)** force budget plus one finalize
pass (restore \(R_0\), mass-weight, TR-project, diagonalize). The driver
is `cpu::vib::Hessian` (`Driver<vib::Phase>`); stages
`setup → displace → force → accumulate → diagonalize → thermochem →
end_of_step`. Masses for \(\omega\) come from IUPAC-2013 `mass_amu(Z)`
(`kAtom_atomic_number`), **not** `kAtom_mass`.

**Not included.** Closed-form \(\partial^2 E/\partial R_i\partial R_j\)
(CPHF / IPEA second-derivative kernel). IR intensities from an APT (the FD
driver does not solve CPHF).

Additional settings: xtb `--acc 0.01` (SCF \(10^{-8}\) Eh); \(H\) [eV/Å²],
\(\omega\) [cm⁻¹]; \(a_0=0.52917721092\) Å (`units::kBohrInAngstrom`);
thermochemistry at \(T=298.15\) K, \(P=1.01325\) bar, multiplicity 1, \(\sigma=1\),
empty recorder paths. xtb reports Td, gradient norm \(7.87\times10^{-4}\)
Eh/\(a_0\), \(n_{\mathrm{imag}}=0\); all nine vibrational eigenvalues are real.

```cpp
cpu::semiempirical::IPEA ipea;
// Empty recorder paths: do not write frequencies.tsv / mode_*.xyz.
cpu::vib::Hessian hess(298.15, 1.01325, 1, 1, "", "");
hess.set_neighbor(cpu::NeighborList<>{3.0, 0.3});  // Å
hess.set_evaluator(std::move(ipea));
hess.build();
const cpu::vib::HessianResult res = hess.run(frame);
// res.hessian: [15,15] dense, eV/Å²; res.frequencies: 9 modes, cm⁻¹
// Force evaluations use a private copy of the input frame.
```

| Path | Role |
| ---- | ---- |
| `hessian.h` | `cpu::vib::Hessian` FD preset |
| `hessian_result.h` | `HessianResult` (\(H\), \(\omega\), \(n_{\mathrm{imag}}\)) |
| `hessian_workspace.h` | \(h=10^{-3}\) Å (`kHessianStepAngstrom`) |
| `python/tests/semiempirical/test_ipea.py` | `TestIPEA` checks evaluator ownership, spin and SCC settings |

### Validation (xtb)

Command: `XTBPATH=… xtb mol.xyz --gfn 1 --chrg 0 --uhf 0 --acc 0.01 --hess`.
Conversion
\(H[\mathrm{eV}/\mathrm{Å}^2]=H[\mathrm{Eh}/a_0^2]\times 27.211386245988/(0.52917721092)^2\).

**Projected \(\omega\) [cm⁻¹]** (six translations and rotations projected out):

| Mode | Assignment | Degeneracy | xtb 6.7.1 | Difference of Atomiverse |
| ---- | ---------- | ---------: | --------: | -----------------------: |
| \(\omega_{\mathrm{T2}}\) | bend | 3 | **1541.68** | 0.01 |
| \(\omega_{\mathrm{E}}\) | bend | 2 | **1705.89** | 0.03 |
| \(\omega_{\mathrm{A1}}\) | stretch | 1 | **3548.78** | 0.10 |
| \(\omega_{\mathrm{T2}}\) | stretch | 3 | **3576.13** | 0.10 |

xtb also printed Cartesian \(H_{C_x,C_x}=0.6813937129\) Eh/\(a_0^2\), which is
66.21350 eV/Å²; Atomiverse differs by \(6.7\times10^{-4}\) eV/Å². The programs
use different displacement steps and masses (IUPAC-2013 against isotope
masses).

### Performance

With one thread xtb takes 0.170 s (printed) and Atomiverse
\(1.04\times10^{-2}\) s.

### Limitations

- **FD of analytic \(G\), not closed-form \(H\).** Cost is
  \(O(N_{\mathrm{atoms}})\) IPEA force evaluations.
- No IR intensities.
