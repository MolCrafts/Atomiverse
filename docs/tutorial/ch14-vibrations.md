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

The analytic Hessian material formerly in the properties chapter is included
here with its original code and data. Compare analytic and finite-difference
results only at identical geometries, Hamiltonians, and mass conventions.

## Setup fragments

These original fragments and build notes are retained for reference.
They may omit initialization; use the complete model example when running code.

```cpp
cpu::vib::Hessian vib;
vib.on(ATV::vib::Phase::force).add(/* Potential or RHF/UHF/RKS/UKS or AM1 */);
vib.build();
cpu::vib::HessianResult H = vib.run(frame);
```

> **Build flag.** The ab initio examples below need `ATV_BUILD_HF=ON`, which is
> **OFF by default** — with it off the `cpu::scf::…` headers are not installed.
> The `Hessian` preset itself is `ATV_BUILD_VIB`, ON by default.
>
> ``bash
> cmake -B build -DCMAKE_BUILD_TYPE=Release \
>       -DATV_BUILD_HF=ON -DBLA_VENDOR=OpenBLAS
> cmake --build build -j$(nproc)
> ``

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

Use metal units and leave both file paths empty for CUDA. For a bonded
molecule, add `BondHarmonic` and `AngleHarmonic` through separate
`set_evaluator` calls using the frame topology. For a neutral periodic
system, supply `atoms.charge` and pair `CoulLong` with `KSpaceEwald` at
the same splitting parameter. This holds the cell fixed and still projects
out molecular rotations. Use phonons for a crystal spectrum.

Computing an *analytic* Hessian is possible but involves second-derivative
integrals; Atomiverse instead takes the numerically robust route of
**finite-differencing the analytic gradient**. Each nuclear coordinate is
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

— places the *same* user-registered force evaluator at the `force` phase that
MD and minimization use, and auto-wires the surrounding machinery
(`ReferenceGeometry` caches the equilibrium geometry, `DisplaceStep` applies
the ±h shifts, `HessianAccumulator` builds the rows, `Symmetrize`,
`MassWeighting`, `HessianDiagonalizer`, and the thermochemistry chain). The evaluator
writes the `kAtom_fx/fy/fz` columns; everything else the driver supplies. On return
the frame carries the equilibrium geometry again — the displacements are
transparent to the caller.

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
driver = atv.vibration.Hessian(device="cuda")  # omit device for the default driver
result = driver.run_from_cartesian(frame, h)
print(result.frequencies)  # about [1071.01917] cm⁻¹
print(result.normal_modes.shape)  # (6, 1)
```

Supply a finite symmetric float64 matrix in eV/Å² with xyz coordinates
grouped by atom. The driver looks up IUPAC 2013 masses by atomic number
(H through Ar) and projects out rigid motions. Divide each atom's three
rows of a mass-weighted mode by the square root of its mass in amu to get
Cartesian displacements. This path skips force evaluation and RRHO.
The zero thermochemistry fields are placeholders. The solver uses double
precision for projection and diagonalization. A successful call replaces
`driver.last_result()` and leaves the input array and frame unchanged.
Dense CUDA indexing allows 1 to 15,446 atoms, subject to available memory.

## Computing water vibrations

The recipe mirrors AIMD and geometry optimization: construct the driver,
register a force-writing evaluator on the `force` phase, `build()`, and
`run()`. The result is a plain `HessianResult` returned by value (Frame purity
means the Hessian is *not* stored on the frame):

```cpp
using namespace ATV;

cpu::Frame frame = /* an OPTIMIZED geometry, positions in Å, type = Z */;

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
  the residual 1e-9 above is exactly what the parity tests use so each
  displaced force is gradient-stationary. This is the
  [Systems and Units](ch01-foundations.md) finite-difference discipline applied one
  derivative order higher.

### Thermochemistry

Thermochemistry runs automatically as one of the driver's own phases
(`thermochem`); you supply the conditions as plain constructor arguments on
`Hessian` — there is no config bag to fill in:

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

The thermochemistry is a faithful port of PySCF's `thermo()`, reporting the
translational / rotational / vibrational contributions to internal energy,
enthalpy, entropy, and Gibbs free energy — plus the electronic contribution
to the *entropy*, $S_\mathrm{elec} = R \ln M$ for spin multiplicity $M$ —
each in Hartree (or Hartree/K), consistent with PySCF. The default
constructor uses standard conditions (298.15 K, 1 atm, closed-shell singlet,
σ = 1); the four-argument overload above lets you set temperature, pressure,
spin multiplicity, and the rotational symmetry number. Note that σ is **supplied**, not auto-detected —
you provide the molecule's point-group rotational symmetry number (2 for
water, 3 for ammonia, 12 for methane).

Pressure follows the run units. In metal units, pass 1.01325 bar for
one atmosphere. Each successful call replaces `driver.last_result()`.
Copy the returned result to keep an earlier spectrum and its corrections.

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

### Replaying the oxygen spring example

For a fixed-geometry check, use the [standalone Hessian client](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/response/vibrations/REFERENCE.md#finite-differences-and-projected-modes-harmonic-bonds)
built as `fd_gpu`. It calls `ATV::cuda::vib::Hessian(350, 2.5, 3, 2)` for
triplet oxygen at 350 K and 2.5 bar. The two sites are 1.25 Å apart.
The zero-rest-length spring has curvature 4 eV/Å².

```bash
./fd_gpu --rrho <<'EOF'
2 1 4 0
8 0 0 0
8 0 0 1.25
0 1
350 2.5 3 2
EOF
```

The second line gives the stretch frequency (368.747133 cm⁻¹).
The last value on the third line is `g_thermal` (−0.022573196 Eh).
A negative frequency counts as an imaginary mode and contributes
nothing to the oscillator sums.

**The electronic energy $E_0$ is carried as zero** inside the port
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
*real* mode to disk. The other C++ constructors do not leave this off — they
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

Vibrational analysis is the clearest proof that Atomiverse's "swap the
evaluator, keep the driver" architecture is not confined to MD. `cpu::vib::
Hessian` is its own loop — its own phase enum, its own fixed
$6N$-displacement schedule, no termination criterion — yet it consumes the
*identical* concrete method (`cpu::scf::RHF{basis}`) that:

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
opt.set_optimizer(cpu::minimizer::LBFGS{/* ... */});
opt.on(minimizer::Phase::force).add(cpu::scf::RHF{basis});
opt.build();  opt.run(frame, 100);

// 2. Characterize at the optimized geometry — same method, same basis
cpu::vib::Hessian vib{298.15, 1.01325, /*multiplicity=*/1, /*sigma=*/2};
vib.on(ATV::vib::Phase::force).add(cpu::scf::RHF{basis});
vib.build();  auto H = vib.run(frame);
```

Because anything that writes the force columns works at the `force` phase, the
very same driver produces *classical* vibrational frequencies if you register a
force-field evaluator (`PairLJCut` + bonded terms) instead. The Hessian
machinery never learns whether its forces are
empirical or quantum — which is exactly the invariant
[Comparing Models](ch15-cross-method.md) elevates to a design principle.

## Analytic Hessian and vibrations

### Theory

Second energy derivatives need orbital response \(U^x\) (CPHF):

\[
{}^1(A+B)\,U^x = -B^x.
\]

\({}^1(A+B)\) is the same orbital Hessian used in stability analysis and SOSCF.
Analytic Hessians are currently **RHF only**.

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

Regression: `h2o_rhf_freq`.

---

The following numerical material is retained from the source snapshot.
It was not rerun for this editorial revision; match its input and provenance
before using it as a validation target.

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

Vibrational analysis is an end-to-end calculation, so its acceptance lives in
end-to-end cases, not in the unit-test suite (the unit suite holds only single-component
checks such as the force-accumulator zeroing). One regression owns the
frequency claim:

- **Frequencies —
  `h2o_rhf_freq`.**
  H₂O at HF/6-31G\*, two gates at **1 cm⁻¹**: the full finite-difference
  pipeline (`Hessian::run` over `cpu::scf::RHF`) against the analytic CPHF
  Hessian routed through `Hessian::run_from_cartesian`, and that analytic
  result against pinned PySCF 2.14.0 `hessian.RHF` wavenumbers
  (1843.7084 / 4036.1737 / 4146.3782 cm⁻¹; provenance in its pin notes).
  The logic is pleasingly circular in the useful direction: the numerical
  Hessian is a finite-difference check on the analytic *gradient*, and the
  analytic Hessian is a check on the numerical one.
- **Structure —
  `se-analytic-hessian`.**
  The same driver over DFTB2 forces on H₂: the Hessian is symmetric to
  1e-8 eV/Å², the projected mode count is **exactly** 1 (3N−5 for a linear
  diatomic — a bit-precise property no tolerance applies to), and the stretch
  is real. The absolute wavenumber is not pinned there.

**RRHO thermochemistry.** Five fixed-geometry models check the signed
frequencies, each entropy contribution and the thermal corrections against
PySCF 2.15.1. The unstable stretch contributes neither zero-point energy
nor vibrational entropy. The isolated atom retains its translational
contribution even with no internal modes.

## Reference provenance

| What | Where | Gate |
| --- | --- | --- |
| H₂O HF/6-31G\* wavenumbers, FD pipeline vs analytic CPHF vs PySCF 2.14.0 | `h2o_rhf_freq` | 1 cm⁻¹ on both gates |
| H₂ over DFTB2 forces: symmetry, exact 3N−5 mode count, real stretch | `se-analytic-hessian` | 1e-8 eV/Å² asymmetry; ω > 100 cm⁻¹ |
| H₂O GFN1/GFN2 FD Hessian of analytic \(G\) vs xtb 6.7.1 `--hess` | `gfn-xtb-analytic-hessian` | ω pin; see REFERENCE |
| CH₄ IPEA FD Hessian of analytic \(G\) vs xtb 6.7.1 IPEA `--hess` | `ipea-xtb-analytic-hessian` | ω pin; see REFERENCE |
| Ar₂ stretch vs the closed-form LJ well curvature, and the ZPE closed form | [`python/tests/test_vib.py`](https://github.com/MolCrafts/Atomiverse/blob/master/python/tests/test_vib.py) | 1e-3 relative; 1e-9 Hartree |
| Force-accumulator zeroing across the 6N displacement passes (unit) | [`tests/cpu/vibration/test_hessian.cpp`](https://github.com/MolCrafts/Atomiverse/blob/master/tests/cpu/vibration/test_hessian.cpp) | exact |
| [RRHO corrections on quadratic springs](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/response/vibrations/REFERENCE.md#rrho-corrections-on-quadratic-springs) vs PySCF 2.15.1 | `check_rrho.py` | 1e-9 relative, exact zeros |

## Questions for reflection

How does a harmonic frequency change when its effective mass is quadrupled? Why must a rotation-like tiny imaginary mode be tested before declaring a chemical instability?
