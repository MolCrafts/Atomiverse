# Molecular Vibrations

Status tables: [MD roadmap](../roadmap/molecular-dynamics.md) · [DFT response](../roadmap/dft.md).

Near a stable geometry, small displacements are governed by the curvature of
the energy surface. Normal modes organize those coupled displacements into
independent harmonic motions. They also reveal when a supposed minimum
still contains a downhill direction.

**Learning goals.** Connect Hessian eigenvalues to frequencies, interpret
zero and imaginary modes, and state the limits of harmonic thermochemistry.

**Before you begin.** [Mathematical Tools](mathematical-tools.md) and
[Geometry Optimization](ch12-geometry-optimization.md).

## Curvature, mass, and frequency

At a stationary geometry,
$U\simeq U_0+\tfrac12\Delta\mathbf R^T H\Delta\mathbf R$.
Mass matters as well as stiffness, so form

$$D=M^{-1/2}HM^{-1/2},\qquad D\mathbf q_j=\omega_j^2\mathbf q_j.$$

The diagonal mass matrix repeats each atom's mass over its Cartesian
coordinates. In coherent units $\omega_j$ is an angular frequency;
spectroscopic wavenumber is $\widetilde\nu_j=\omega_j/(2\pi c)$.
Do not diagonalize an unweighted Hessian and label its eigenvalues frequencies.

An isolated nonlinear molecule has three rigid translations and three
rigid rotations, leaving $3N-6$ vibrations. A linear molecule has $3N-5$.
Atoms, constraints, and periodic systems require different counting.
A negative curvature eigenvalue gives an imaginary frequency, not a
negative oscillation rate. Very small spurious negatives can reflect
optimization, differentiation, or projection error; inspect the mode itself.

## Derivatives and thermochemistry

Central force differences approximate Hessian elements with truncation
error proportional to $h^2$ and noise amplified by $1/h$. Analytic electronic
Hessians require response and basis-derivative terms; they do not eliminate
the need for a stationary reference.

For stable independent harmonic modes,
$F_{\mathrm{vib}}=\sum_j[\hbar\omega_j/2+
k_{\mathrm B}T\ln(1-e^{-\hbar\omega_j/(k_{\mathrm B}T)})]$.
Translation, rotation, electronic degeneracy, standard state, and solvent
contributions are separate. Soft torsions can need hindered-rotor treatments,
and a frequency alone does not provide an infrared intensity.

## Normal-mode theory

Near a minimum $\mathbf{R}_0$ of the potential-energy surface, expand the
energy to second order:

$$
E(\mathbf{R}) \approx E(\mathbf{R}_0)
  + \tfrac{1}{2}\, \Delta\mathbf{R}^{\mathsf T}\, \mathbf{H}\, \Delta\mathbf{R},
\qquad
H_{i\alpha,\,j\beta} = \frac{\partial^2 E}{\partial R_{i\alpha}\,\partial R_{j\beta}}.
$$

The linear term vanishes because the gradient is zero at a stationary point,
so the local shape is governed entirely by the Hessian $\mathbf{H}$. Dividing
out the masses (each atom's coordinate scaled by $1/\sqrt{m_i}$) turns the
harmonic problem into an ordinary eigenvalue problem, and its eigenvalues
$\lambda_k$ are squared angular frequencies. Positive $\lambda_k$ gives a real
vibrational frequency $\nu_k \propto \sqrt{\lambda_k}$; a **negative**
eigenvalue gives an *imaginary* frequency, which is the mathematical
signature of a transition state (a first-order saddle, one imaginary mode)
rather than a minimum (zero imaginary modes).

Two facts fall out immediately:

- **Frequencies classify a stationary point.** Count the imaginary
  frequencies: zero ⇒ a genuine minimum; one ⇒ a transition state. This is
  the check every optimized geometry should pass before you trust it.
- **Frequencies unlock thermodynamics.** A molecule's finite-temperature
  free energy is not just its electronic energy — it includes zero-point
  vibration and the temperature-dependent translational, rotational, and
  vibrational contributions to enthalpy and entropy. Harmonic frequencies are
  the input to the standard statistical-mechanics formulas for all of them.

Of the $3N$ Cartesian modes, six (five for a linear molecule) are not
vibrations at all — they are the rigid translations and rotations, which have
zero restoring force. A correct analysis projects those out, leaving $3N-6$
(or $3N-5$) genuine vibrational modes.

## Practice plan

Optimize isolated water using the same method and basis as the Hessian.
Identify its three internal modes and test several displacement sizes and
electronic tolerances. Inspect Hessian symmetry and rigid-motion projection
before assigning meaning to a tiny imaginary mode.

Compare analytic and finite-difference results only at identical geometries,
Hamiltonians, and mass conventions.

> **Build flag.** The ab initio examples below need a CPU build with
> `-DATV_BUILD_HF=ON`. The `Hessian` driver itself is `ATV_BUILD_VIB`, ON by default.

## Numerical Hessians

For an argon dimer at the Lennard-Jones minimum, the projection leaves one
stretch. Select the device when constructing the driver. Omit `device` for
CPU. The input frame stays unchanged.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(40.0)
atoms = molpy.Block()
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 3.4 * 2 ** (1 / 6)]))
atoms.insert("atomic_number", np.full(2, 18, dtype=np.uint32))
frame["atoms"] = atoms
driver = atv.vibration.Hessian(device="cuda")
driver.set_evaluator(atv.potentials.pair.LJCut(0.0104, 3.4, 8.5))
driver.set_neighbor(atv.neighbor.NeighborList(8.5, 1.0))
print(driver.run(frame).frequencies)  # cm⁻¹
```

The driver defaults to metal units. Leave both file paths empty for CUDA. For a bonded
molecule, add `BondHarmonic` and `AngleHarmonic` through separate
`set_evaluator` calls using the frame topology. For a neutral periodic
system, supply `atoms.charge` and pair `CoulLong` with `KSpaceEwald` at
the same splitting parameter. This holds the cell fixed and still projects
out molecular rotations. Use phonons for a crystal spectrum.

`cpu::vib::Hessian` **finite-differences the analytic gradient**, so it works
with every method that has forces. (For the analytic RHF and UHF Hessians, see
[below](#analytic-hessian-and-vibrations).) Each nuclear coordinate is
displaced by $\pm h$, the forces are evaluated at both displaced geometries,
and the central difference of the force gives one row of the Hessian. For $N$
atoms that is $6N$ force evaluations plus one reference — a fixed budget with
no convergence loop.

`cpu::vib::Hessian` derives from `cpu::Driver<vib::Phase>`. Its displacement
schedule fixes the number of steps, so it needs no termination criterion.
The phases run in this order.

```text
setup → displace → force → accumulate → diagonalize → thermochem → end_of_step
```

The driver takes the *same* force evaluator at the `force` phase that
MD and minimization use, and adds the surrounding components itself
(`ReferenceGeometry` caches the equilibrium geometry, `DisplaceStep` applies
the ±h shifts, `HessianAccumulator` builds the rows, `Symmetrize`,
`MassWeighting`, `HessianDiagonalizer`, and the thermochemistry chain). The evaluator
writes the `kAtom_fx/fy/fz` columns; everything else the driver supplies. The displacements act on a private copy,
so the input frame is unchanged.

## Vibrations against a fixed environment

For a molecule attached to a rigid support, keep the support in the force
calculation. Optimize only the mobile coordinates first. The anchors may
carry a nonzero reaction force. In this five-carbon example, equal tensions
cancel at the three interior atoms.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(10.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.full(5, 6, dtype=np.uint32))
atoms.insert("x", np.arange(1.0, 6.0))
atoms.insert("y", np.ones(5))
atoms.insert("z", np.ones(5))
atoms.insert("fixed", np.array([1, 0, 0, 0, 1], dtype=np.int32))
frame["atoms"] = atoms

bonds = molpy.Block()
bonds.insert("atomi", np.arange(4, dtype=np.uint32))
bonds.insert("atomj", np.arange(1, 5, dtype=np.uint32))
bonds.insert("type_id", np.zeros(4, dtype=np.uint32))
frame["bonds"] = bonds

driver = atv.vibration.Hessian(device="cpu")
driver.set_evaluator(atv.potentials.bond.Harmonic([2.0], [0.0]))
result = driver.run_partial(frame)
print(result.mobile_coordinates)  # 3 through 11
print(result.frequencies.reshape(3, 3)[:, 0])  # one of each triplet, cm⁻¹
```

The bond energy is $2r^2$ in eV for $r$ in Å. Each bond contributes a
stiffness of 4 eV/Å² along each axis. Both terminal mobile atoms still
feel their bond to the support, so all nine diagonal entries are 8 eV/Å².
The three triplets lie at about 230.32, 425.58 and 556.05 cm⁻¹.

Use int32 flags with 1 for fixed and 0 for free. To freeze individual
directions, supply unique int32 `atoms.tag` values and a `fixed_axes`
block with int32 columns `tag`, `fixed_x`, `fixed_y` and `fixed_z`.
Each listed tag must occur once and refer to a known atom. Both masks
apply together. At least one coordinate must remain mobile and one fixed.
Pair evaluators still need a neighbor list. Keep anchored positions inside
the box so rebuilding that list leaves them unchanged. In a tilted cell,
a displacement along a free axis can cross a face and shift a locked
coordinate. If that happens, `run_partial` rejects the geometry. Leave
enough room for both ±0.001 Å displacements.

For $D$ free coordinates, let $E$ insert a displacement into the full
Frame in increasing xyz order. With $R=R_0+Eq$, the curvature is
$H_q=E^T H_R E$. The driver evaluates all forces at two displacements
of ±0.001 Å per mobile coordinate and once at the restored reference.
The displacement stays fixed in physical units. For example, with
`driver.set_units("nano")` the step is 0.0001 nm. Supply evaluator
parameters in the selected run units.
The driver divides each force difference by the separation of the two stored
positions. Far from the origin, rounding can make that separation differ
from 0.002 Å. The driver gathers the mobile force components, symmetrizes the $D\times D$
matrix in eV/Å² and diagonalizes its mass-weighted form. The dense solve
costs $O(D^3)$. Relaxing the environment would change the curvature.

`PartialHessianResult.mobile_coordinates` lists the zero-based offsets
$3\,\mathrm{row}+\mathrm{axis}$ of the Hessian rows and columns.
`normal_modes` has shape $(3N,D)$ with exactly zero entries at fixed
coordinates. All $D$ signed frequencies survive, including zero and
imaginary modes. Motion against the support can cost energy even for a
rigid translation or rotation. Gas-phase thermochemistry does not apply.
Only the unanchored molecular calls `run` and `run_from_cartesian`
update `last_result()`.

In Python, configure the driver before calling `run()` or `run_partial()`.
The first call that builds the force plan locks the setters, even if a
later mask check fails. You can correct the mask and retry on the same
driver. To change the evaluator or neighbor list, create a new `Hessian`.
Calling `run_from_cartesian()` alone leaves the setters available.

## Using a supplied Cartesian Hessian

Consider a spring with stiffness 4 eV/Å² joining H and O at equilibrium
along x. Its energy depends on the difference of the two x displacements,
so its curvature is the outer product of the stretch vector times 4.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("x", np.array([0.0, 1.0]))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.zeros(2))
atoms.insert("atomic_number", np.array([1, 8], dtype=np.uint32))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(50.0)

stretch = np.array([1.0, 0.0, 0.0, -1.0, 0.0, 0.0])
h = 4.0 * np.outer(stretch, stretch)
driver = atv.vibration.Hessian()
result = driver.run_from_cartesian(frame, h)
print(result.frequencies)  # about [1071.01917] cm⁻¹
print(result.normal_modes.shape)  # (6, 1)
# Fixed point charges +0.5 e on H and −0.5 e on O.
d = 0.5 * np.vstack((np.eye(3), -np.eye(3)))
print(atv.vibration.ir_intensities(frame, result.normal_modes, d))  # [257.0192] km/mol

print(result.reduced_masses)  # about [1.06727] amu
print(result.force_constants)  # about [4.50204] eV/Å²
cv, cp = result.cv_tot, result.cp_tot  # default temperature of 298.15 K
print(cv, cp)  # Hartree/K per molecule
```

Supply a finite symmetric float64 matrix in eV/Å² with xyz coordinates
grouped by atom. The driver projects out rigid motions and uses
[IUPAC 2013](https://doi.org/10.1515/pac-2015-0305) isotope-averaged masses
from `atomic_number` (Z = 1–42, 44–60, 62–83 or 90–92). It ignores the
`mass` column. Divide each atom's three
rows of a mass-weighted mode by the square root of its mass in amu to get
Cartesian displacements. This path skips force evaluation and the usual
thermochemistry pass. The stored zeros for energy and entropy are placeholders.
Heat capacities use the spectrum directly and leave those fields unchanged. The solver uses double
precision for projection and diagonalization. A successful call replaces
`driver.last_result()` and leaves the input array and frame unchanged.
Dense CUDA indexing allows 1 to 15,446 atoms, subject to available memory.

### Why does a 4 eV/Å² spring give 4.50204 eV/Å²?

The spring constant describes a change in bond length. The reported force
constant describes motion by one unit of **Cartesian length across all atoms**.
For a mass-weighted column $L_j$ of `normal_modes`, let $M$ contain each atomic
mass three times on the diagonal. Undo the mass weighting and normalize the
displacement,

$$
d_j=M^{-1/2}L_j, \qquad u_j=d_j/\lVert d_j\rVert.
$$

Since $L_j$ has unit length, the reduced mass and harmonic force constant are

$$
\mu_j = u_j^T M u_j = \frac{1}{d_j^T d_j}, \qquad
k_j = u_j^T H u_j = \mu_j\lambda_j,
$$

where $\lambda_j$ is the signed mass-weighted eigenvalue in eV/(Å² amu).
Both atoms move during the stretch. For equal masses $m$ the same convention
gives $\mu=m$ and twice the bond stiffness. The ratio $k/\mu$ gives the
same frequency in either coordinate.

Both `run` and `run_from_cartesian` return these molecular properties in
`frequencies` order. A negative wavenumber gives negative curvature and
a zero mode has zero curvature. An isolated atom gives two empty arrays.
Reversing a mode's sign changes neither property. Rotating the basis within
a degenerate subspace can change the individual values.

## Computing water vibrations

The recipe mirrors AIMD and geometry optimization: construct the driver,
register a force-writing evaluator on the `force` phase, `build()`, and
`run()`. The result is a plain `HessianResult` returned by value (Frame purity
means the Hessian is *not* stored on the frame):

```cpp
using namespace ATV;

cpu::Frame frame(3);  // water: optimized positions in Å, kAtom_atomic_number = 8, 1, 1

// Tight SCF so each displaced force is gradient-stationary (see below).
// Integrals stay private inside the method.
cpu::scf::RHF rhf{cpu::scf::BasisSet::Pople631G, /*charge=*/0, /*tol=*/1e-12};
rhf.set_convergence(rhf.tol(), 1e-9);

cpu::vib::Hessian driver;
driver.on(ATV::vib::Phase::force).add(std::move(rhf));
driver.build();

cpu::vib::HessianResult H = driver.run(frame);   // 6N + 1 force evaluations
```

`HessianResult`
([`hessian_result.h`](https://github.com/MolCrafts/Atomiverse/blob/dev/include/atomiverse/cpu/vibration/hessian_result.h))
carries the full analysis:

```cpp
H.hessian;        // [3N, 3N] second derivatives, eV/Å²
H.frequencies;    // wavenumbers [cm⁻¹], length 3N−6 (or 3N−5), ascending;
                  //   imaginary modes reported as NEGATIVE values
H.normal_modes;   // [3N, n_modes] eigenvectors in the Cartesian basis
H.n_imaginary;    // 0 at a minimum, 1 at a transition state
H.is_linear;      // true ⇒ 3N−5 modes
```

Two API details that decide whether your result is meaningful:

- **Start from an optimized geometry.** The harmonic expansion is only valid
  at a stationary point. Run [Geometry Optimization](ch12-geometry-optimization.md)'s
  minimizer first, at the *same* level of theory you will use for the Hessian.
  A Hessian at a non-stationary geometry has spurious low frequencies from the
  residual gradient.
- **Converge each displaced SCF tightly.** Finite differences amplify noise:
  a loosely converged SCF injects convergence error into every $\pm h$ force,
  and the second difference magnifies it. An `RHF` with the tolerance 1e-12 Ha and
  the residual 1e-9 keeps each displaced force gradient-stationary. This is the
  [Systems and Units](ch01-foundations.md) finite-difference discipline applied one
  derivative order higher.

### Thermochemistry

Thermochemistry runs automatically as one of the driver's own phases
(`thermochem`); you supply the conditions as constructor arguments of
`Hessian`:

```cpp
cpu::vib::Hessian driver{
    /*temperature=*/     298.15,    // K
    /*pressure=*/        1.01325,   // bar in metal units (1 atm)
    /*multiplicity=*/    1,         // 2S+1; 1 for a closed-shell singlet
    /*symmetry_number=*/ 2};        // rotational σ, per molecule (H2O: 2)

driver.on(ATV::vib::Phase::force)
      .add(cpu::scf::RHF{cpu::scf::BasisSet::Pople631G});
driver.build();
cpu::vib::HessianResult H = driver.run(frame);

double zpe       = H.zpe;        // harmonic zero-point energy (Hartree)
double g_thermal = H.g_thermal;  // thermal Gibbs correction G(T) − E0 (Hartree)
double s_tot     = H.s_tot;      // total entropy [Hartree/K]
```

The thermochemistry follows PySCF's `thermo()`. It reports the
translational / rotational / vibrational contributions to internal energy,
enthalpy, entropy, and Gibbs free energy — plus the electronic contribution
to the *entropy*, $S_\mathrm{elec} = R \ln M$ for spin multiplicity $M$ —
each in Hartree (or Hartree/K). The default
constructor uses standard conditions (298.15 K, 1 atm, closed-shell singlet,
σ = 1); the four-argument overload above lets you set temperature, pressure,
spin multiplicity, and the rotational symmetry number. Note that σ is **supplied**, not auto-detected —
you provide the molecule's point-group rotational symmetry number (2 for
water, 3 for ammonia, 12 for methane).

Pressure follows the run units. In metal units, pass 1.01325 bar for
one atmosphere. Each successful call replaces `driver.last_result()`.
Copy the returned result to keep an earlier spectrum and its corrections.

### Heat capacities from one spectrum

After `run(frame)` or `run_from_cartesian(frame, h)`, read `result.cv_tot` and
`result.cp_tot` for the constant-volume and constant-pressure heat capacities
in Hartree/K per molecule. Both use the temperature set by
`atv.vibration.Hessian(temperature=298.15)` in kelvin. At 0 K, reading either
property raises `ValueError`.

Call `result.heat_capacities(T)` for $(C_V,C_p)$ at any finite $T>0$ in kelvin.
A temperature sweep leaves the properties unchanged and reuses the same
diagonalization. In C++ use `ATV::cpu::vib::Thermochem::heat_capacities(result, T)`.

Translation gives $3k_B/2$. Classical rotations add $d_{\mathrm{rot}}k_B/2$,
with zero, two or three rotational degrees of freedom for an atom, a linear
molecule or a nonlinear molecule. For each positive wavenumber $\tilde\nu_i$
in cm⁻¹, set $x_i = 100 h c \tilde\nu_i/(k_B T)$ with $c$ in m/s.
Differentiating the independent oscillator energies at fixed frequencies gives

$$
\frac{C_V}{k_B} = \frac{3+d_{\mathrm{rot}}}{2}
+ \sum_{\tilde\nu_i>0} \left(\frac{x_i/2}{\sinh(x_i/2)}\right)^2,
\qquad C_p=C_V+k_B.
$$

Each soft positive mode approaches $k_B$. Zero and imaginary modes are
excluded, with no quasi-RRHO correction. Zero-point energy and fixed electronic
degeneracy have zero energy derivative. Pressure and the symmetry number
do not affect either capacity. Rotations remain classical at low temperature,
where rotational quantization can matter. This ideal-gas model applies to
isolated molecules and atoms and excludes periodic phonons.

### Configuring a fixed-cell Hessian

`ATV::cuda::vib::Hessian` displaces each Cartesian coordinate by ±0.001 Å
in metal units and holds the cell fixed. It projects out molecular
translations and rotations. Use it for molecular modes, without cell
strain or lattice vibrations. Dense indexing allows 1 through 15,446 atoms.
Device memory can lower that limit because matrix storage grows quadratically.

Choose forces from `BondHarmonic`, `AngleHarmonic`, `PairLJCut`, `CoulLong`
and `KSpaceEwald`. For direct Ewald, use the same splitting parameter for
`CoulLong` and `KSpaceEwald`. If any force uses `PairLJCut` or `CoulLong`,
mount a `NeighborList` explicitly with `set_neighbor`. The list cutoff
must cover the largest pair cutoff before adding the skin. The driver
rejects other evaluators, unsupported phase orders and missing or
undersized lists during setup.

For example, compile this CUDA C++20 program with the vibration, potential
and neighbor modules enabled and link it to `atomiverse`. It prints the
stretch frequency in cm⁻¹ for an argon dimer at the Lennard-Jones minimum.
Both cutoffs are 8 Å and the neighbor skin is 0.5 Å.

```cpp
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include "atomiverse/cuda/vibration/hessian.cuh"
#include <cmath>
#include <iostream>

int main() {
    ATV::cpu::Frame frame(2);
    frame.box = ATV::cpu::Box::cubic(24);
    for (int i = 0; i < 2; ++i) {
        frame.span(ATV::kAtom_tag)[i] = i + 1;
        frame.span(ATV::kAtom_atomic_number)[i] = 18;
        frame.span(ATV::kAtom_mass)[i] = 39.948;
    }
    constexpr double sigma = 3.4;
    frame.span(ATV::kAtom_x)[1] = std::pow(2.0, 1.0 / 6.0) * sigma;

    ATV::cuda::vib::Hessian driver;
    driver.set_neighbor(ATV::cuda::NeighborList{8.0, 0.5});
    driver.set_evaluator(ATV::cuda::PairLJCut{0.0103, sigma, 8.0});
    const auto result = driver.run(frame);
    std::cout << result.frequencies(0) << '\n';
}
```

### An oxygen spring example

`cpu::vib::Hessian{350, 2.5, 3, 2}` describes triplet oxygen at 350 K and
2.5 bar with symmetry number 2. Take two sites 1.25 Å apart, joined by a spring of
zero rest length and curvature 4 eV/Å². The stretch is at 368.747133 cm⁻¹ and
`g_thermal` is −0.022573196 Eh. The
[linked record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/response/vibrations/REFERENCE.md#rrho-corrections-on-quadratic-springs)
compares this and four more models with PySCF 2.15.1.
A negative frequency counts as an imaginary mode and contributes
nothing to the oscillator sums.

**The electronic energy $E_0$ is carried as zero**
([`thermochem.cpp`](https://github.com/MolCrafts/Atomiverse/blob/master/src/cpu/vibration/thermochem.cpp)):
`u_tot`, `h_tot` and `g_tot` are the *thermal* parts of $U$, $H$ and $G$, and
`g_tot == g_thermal` as a result. Add your own SCF total energy to obtain an
absolute quantity.

The single most-compared quantity is `g_thermal` — the thermal correction to
the Gibbs free energy, $G(T) - E_0$ — because it is independent of the
electronic energy $E_0$ and therefore isolates the harmonic/statistical part
that this module owns.

### File output: on by default in C++, off in Python

The six-argument constructor
`Hessian(T, P, mult, sigma, frequency_tsv, mode_xyz_prefix)` routes a
tab-separated frequency report and one `<prefix>_mode<k>.xyz` animation per
*real* mode to disk. The other C++ constructors
default to `"frequencies.tsv"` and prefix `"mode"`, so a plain
`cpu::vib::Hessian driver;` writes those files into the process's working
directory. An **empty** path (or prefix) is the explicit "write nothing"
spelling that both Recorders honour, which is what the Python binding
(`atomiverse.vibration.Hessian`) passes by default:

```cpp
cpu::vib::Hessian quiet{298.15, 1.01325, 1, 2, /*frequency_tsv=*/"",
                        /*mode_xyz_prefix=*/""};   // no files at all
```

## Derivative workflows

`cpu::vib::Hessian` is its own loop, with its own phase enum and a fixed
$6N$-displacement schedule. It takes the same method
(`cpu::scf::RHF{basis}`) that:

- MD ([Comparing Models](ch15-cross-method.md)) plugs into `cpu::md::MD` for AIMD,
- the minimizer ([Geometry Optimization](ch12-geometry-optimization.md)) plugs into
  `cpu::minimizer::Minimize` for geometry optimization,
- and the hybrid-DFT chapter ([Hybrid Functionals](ch06-hybrid-dft.md)) swaps in
  `cpu::scf::RKS{basis, XCType::B3LYP}` for hybrid forces.

So the natural workflow — optimize, then characterize — is *one method, two
drivers*:

```cpp
// 1. Optimize
cpu::minimizer::Minimize opt;
opt.set_units("metal");  // Match the Hessian default (Å, eV).
opt.set_optimizer(cpu::minimizer::LBFGS{5, 0.01, 10});
opt.on(minimizer::Phase::force).add(cpu::scf::RHF{basis});
opt.build();  opt.run(frame, 100);

// 2. Characterize at the optimized geometry — same method, same basis
cpu::vib::Hessian vib{298.15, 1.01325, /*multiplicity=*/1, /*sigma=*/2};
vib.on(ATV::vib::Phase::force).add(cpu::scf::RHF{basis});
vib.build();  auto H = vib.run(frame);
```

Because anything that writes the force columns works at the `force` phase, the
very same driver produces *classical* vibrational frequencies if you register a
force-field evaluator (`PairLJCut` + bonded terms, with a neighbor list) instead.

## Analytic Hessian and vibrations

### Theory

Second energy derivatives need orbital response \(U^x\) (CPHF):

\[
{}^1(A+B)\,U^x = -B^x.
\]

\({}^1(A+B)\) is the same orbital Hessian used in stability analysis and SOSCF.
`cpu::scf::Hessian<Method>` solves it for `RHF` and `UHF`. For
[unrestricted LSDA](methods/scf-uks.md#uks-hessian-o2-sto3g) the two spin
channels couple through the total Coulomb density and the spin-resolved
exchange–correlation kernel. Both the quadrature points and their weights
move with the nuclei. Other supported UKS references, RKS, ROHF and
`MP2<RHF>` use central differences of analytic forces.

### Practice

```cpp
cpu::scf::RHF rhf{cpu::scf::BasisSet::Pople631Gs};
rhf.set_convergence(1e-12);
cpu::vib::HessianResult H = cpu::scf::Hessian<cpu::scf::RHF>{rhf}.run(frame); // eV/Å²
// mass-weight → project TR → diagonalise → frequencies [cm⁻¹]
```

### Results

H₂O RHF/6-31G* harmonic frequencies / cm⁻¹:

| Mode | Engine | PySCF | Tol. |
|---|---:|---:|---|
| Bend | 1843.71 | 1843.71 | 1 |
| Sym. stretch | 4036.17 | 4036.17 | 1 |
| Asym. stretch | 4146.38 | 4146.38 | 1 |

The [linked record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/response/vibrations/REFERENCE.md) has the geometry and the PySCF 2.14.0 input.

## Harmonic infrared intensities

A vibration absorbs infrared light when the molecular dipole changes along
its displacement. In the H–O spring example, the point charges give
\(\boldsymbol{\mu}=q(\mathbf R_\mathrm{H}-\mathbf R_\mathrm{O})\).
The stretch intensity is \(Kq^2(1/m_\mathrm{H}+1/m_\mathrm{O})\).

For an electronic calculation, request the atomic polar tensor with
`atv.scf.RHFHessian(rhf).run(frame, return_dipole_derivatives=True)`.
The [Python example](../user-guide/python.md) uses one SCF and one nuclear
CPHF solve for both arrays. The derivative includes nuclear motion, the
density response and the motion of the basis functions. Only the one-electron dipole integrals
are differenced at displacements of \(\pm 10^{-4}\) bohr.

Let \(D_{3A+j,a}=\partial\mu_a/\partial R_{Aj}\) in e. With orthonormal
mass-weighted mode columns \(L\) and the diagonal mass matrix \(M\) in u,
the Cartesian displacement is \(M^{-1/2}L\,\Delta Q\). The integrated
isotropic electric-dipole strengths in km/mol are

\[
B=D^{\mathsf{T}} M^{-1/2} L,\qquad
I_k=K\sum_{a=x,y,z} B_{ak}^2,\qquad
K=\frac{\pi N_A e^2}{3(4\pi\epsilon_0)c^2 m_u\,1000}.
\]

The factor of three averages orientations. With [CODATA 2014](https://doi.org/10.1103/RevModPhys.88.035009),
\(K\approx974.8801263\) for slopes in e per square root of u.
Use the same standard weights as for the Hessian. The projection
applies the inverse square roots once, so pass the original mass-weighted
columns without any frequency or reduced-mass factor.

The output follows the signed wavenumber order of `normal_modes` and keeps
every column. An empty mode space gives an empty array. Mode signs do not
matter. For a degenerate group compare the sum over the group, since its
basis may rotate. Interpret positive modes at an optimized minimum as
harmonic bands. Negative wavenumbers indicate unstable directions.
The strengths include neither anharmonic corrections nor line broadening.

## Frequencies and thermochemistry

For a well-optimized closed-shell molecule you should see:

- **`n_imaginary == 0`** and exactly `3N−6` real frequencies (`3N−5` if
  `is_linear`). Any imaginary frequency at what you believed was a minimum
  means the geometry was not fully optimized (or you found a saddle).
- **Frequencies in the right physical ranges.** O–H and C–H stretches near
  3000–3800 cm⁻¹, bends near 1000–1700 cm⁻¹, and soft modes below that. For
  water at RHF/6-31G the three modes are the symmetric stretch, the
  antisymmetric stretch, and the bend — the classic three-line spectrum.
  (Harmonic RHF frequencies are systematically ~10% too high versus
  experiment; that overshoot is the *method*, not a bug — a physical
  approximation, not a numerical error.)
- **A sensible thermochemistry.** A positive zero-point energy and a Gibbs
  thermal correction that grows with temperature.

The classes are, as always, distinct: Atomiverse frequencies vs *PySCF at the
same geometry and basis* is a **numerical-tolerance** claim (finite-difference
truncation only); Atomiverse frequencies vs *experiment* is a
**physical-approximation** claim (the harmonic and method errors).

## Frequency validation

- **Finite differences against forces.** `regressions/test_vibration.py` checks for
  RHF, MP2, AM1 and an argon crystal that the Hessian is the derivative of the
  forces and that rigid translations cost nothing.
- **Closed forms.** The unit tests use the Lennard-Jones well curvature of an argon
  dimer ([`test_vib.py`](https://github.com/MolCrafts/Atomiverse/blob/master/python/tests/test_vib.py))
  and model force sources with known curvature
  ([`test_hessian.cpp`](https://github.com/MolCrafts/Atomiverse/blob/master/tests/cpu/vibration/test_hessian.cpp)).
- **Recorded comparisons.** These compare with other programs or exact properties:

| What | Record | Gate |
| --- | --- | --- |
| H₂O HF/6-31G\* wavenumbers: finite differences, analytic CPHF, PySCF 2.14.0 | [vibrations](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/response/vibrations/REFERENCE.md) | 1 cm⁻¹ |
| H₂ with DFTB2 forces: symmetry, one mode, real stretch | [AM1 and DFTB2](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/am1/REFERENCE.md#se-analytic-hessian) | 1e-8 eV/Å² asymmetry |
| H₂O GFN1/GFN2 finite-difference Hessian vs xtb 6.7.1 `--hess` | [GFN2-xTB](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/gfn2-xtb/REFERENCE.md) | see record |
| CH₄ IPEA finite-difference Hessian vs xtb 6.7.1 `--hess` | [IPEA-xTB](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/ipea-xtb/REFERENCE.md) | see record |
| RRHO corrections on five spring models vs PySCF 2.15.1 | [springs](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/response/vibrations/REFERENCE.md#rrho-corrections-on-quadratic-springs) | 1e-9 relative, exact zeros |

In the RRHO models the unstable stretch contributes neither zero-point energy
nor vibrational entropy, and the isolated atom keeps its translational
contribution.

## Questions for reflection

How does a harmonic frequency change when its effective mass is quadrupled? Why must a rotation-like tiny imaginary mode be tested before declaring a chemical instability?
