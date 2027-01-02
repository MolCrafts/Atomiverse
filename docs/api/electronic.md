# Electronic structure on the CPU

Mean-field methods, their results, the plane-wave and GPW methods, the semiempirical methods, and the extension point for exchange-correlation functionals.

Rendered from the header comments by the C++ handler of
`molcrafts-zensical-theme`; the [API map](index.md) says which entry point to start from.

--8<-- "electronic-symbols.txt"

For [molecular TS dispersion](../tutorial/methods/scf-dispersion.md#pbe-energy-and-relaxed-forces-in-python),
`atv.scf.TkatchenkoScheffler(ks, sr, damping)` retains a PBE/STO-3G RKS reference.
`calc_energy(frame)` returns the corrected `EnergyResult` in Hartree.
`calc_forces(frame)` returns the relaxed total forces in eV/Å and writes
the energy and forces in Frame units. Read `correction.forces` in eV/Å
and `correction.fixed_forces` in Ha/Bohr after a force calculation.
Read `sr` and `damping` from construction onward. After a successful call,
`correction_ha`, `volume_ratios`, `c6` (Ha Bohr⁶) and `volume_derivatives_ha`
are available until the next call on the same TS object.

For molecular RKS and UKS, [Python exchange-correlation callbacks](../user-guide/python.md#python-exchange-correlation-callbacks)
implement the density and gradient-product channels of `ATV::electronic::XcFunctional`.
Pass `atv.scf.XcFunctional(callback, ingredients="rho_sigma")` as `xc` for a
gradient-dependent energy density, or use the default `"rho"` for a local functional.

The [continuum solvation example](../tutorial/molecular-environment.md#continuum-solvation)
uses `atv.scf.CPCM` for RHF energies and forces and
`atv.scf.UHFCPCM(basis, n_alpha, n_beta, eps=78.4, charge=0, tol=1e-11, max_iter=200)`
for UHF energies. For Kohn–Sham energies, use
`atv.scf.RKSCPCM(basis, xc, eps=78.4, charge=0, tol=1e-11, max_iter=200)` or
`atv.scf.UKSCPCM(basis, n_alpha, n_beta, xc, eps=78.4, charge=0, tol=1e-11, max_iter=200)`.
They accept the molecular `xc` names and both `set_grid` overloads of the
corresponding gas-phase methods. Only the RHF wrapper provides forces.
All four use `WithSolvent` with `SolventModel::CPCM`.
Read the constructor arguments as properties, including `n_alpha` and `n_beta`
on both unrestricted methods. All four also expose `radii_scale`, `damping`, `diis_history`,
`diis_start` and `residual_tol`. These properties are read-only.
Calling `set_convergence(tol)` restores `residual_tol` to `sqrt(tol)` even
after an explicit residual threshold.
After `calc_energy(frame)` converges, `energy()` gives the total and `e_solvent()`
gives its electrostatic solvent contribution in Hartree.

For [vertical RHF energies](../tutorial/molecular-environment.md#vertical-c-pcm-energies),
call `target.set_nonequilibrium(reference, eps_optical)` with a converged
equilibrium `CPCM`. The read-only `target.eps_optical` gives the optical
dielectric or `None` at equilibrium. Solve again after reconfiguration.
A frozen target accepts only energy requests at the reference geometry.

The [GPW Python example](../tutorial/methods/gpw-uks.md#python-spin-populations)
calls `set_spin(n_alpha=2, n_beta=1)` and reads the signed per-atom
`mulliken_spin` in electrons from `last_result` after `calc_forces(frame)`.

For the correlation energy and full singlet spectrum, see the
[Direct RPA Python example](../tutorial/methods/scf-green-function.md#direct-rpa-in-python).

The [HCl example](../tutorial/ch04-basis-sets.md#hcl-in-sto-3g) uses
Cartesian STO-3G and reads the energy and forces from one RHF calculation.
For [open-shell X2C](../tutorial/ch04-basis-sets.md#open-shell-x2c), call
`uhf.set_x2c(true)` in C++ or construct `atv.scf.UHF(..., x2c=True)` in Python.
Both spin channels share the same scalar core.

The [Python RHFHessian and UHFHessian example](../user-guide/python.md#gaussian-scf-single-point-and-forces)
uses `Hessian<RHF>::run(frame)` and `Hessian<UHF>::run(frame)` for the
unweighted nuclear Hessian in eV/Å². Cartesian and real spherical atomic
orbitals give the same nuclear indexing, with three rows per atom.
UHF holds the spin populations fixed. Both dense and iterative solves check
the coupled residual for each coordinate against `1e-12 * max(1, norm(rhs))`.
A failed solve, nonfinite matrix or raw asymmetry above 1e-6 Ha/Bohr²
raises `std::runtime_error` before returning the symmetrized Hessian.

After `rhf.calc_energy(frame)`, use `Stability<RHF>{rhf}.run()` for real orbital
stability. The [RHF tutorial](../tutorial/ch02-rhf.md#check-whether-a-converged-rhf-state-is-stable)
shows the Python equivalent.

::: ATV::cpu::scf::Stability

::: ATV::cpu::scf::StabilityResult

For a converged real UHF reference, `Stability<UHF>{uhf}.run()` in C++ and
`atv.scf.Stability(uhf).run()` in Python return the internal, real-to-complex
and spin-mixing minima and flags. See the [UHF example](../tutorial/ch03-open-shell.md#test-a-uhf-determinant).

::: ATV::cpu::scf::Stability< UHF >

::: ATV::cpu::scf::UHFStabilityResult

For a real ROHF reference, `Stability<ROHF>{rohf}.run()` in C++ and
`atv.scf.Stability(rohf).run()` in Python return the internal minimum and
its flag. See [ROHF orbital stability](../tutorial/methods/scf-rohf.md#internal-orbital-stability).

::: ATV::cpu::scf::Stability< ROHF >

::: ATV::cpu::scf::ROHFStabilityResult

## UCCSD ground-state energy

For the all-electron UCCSD ground state, pass a UHF reference with explicit
alpha and beta populations. Keep it alive through the solve. This example
uses a MINAO guess for triplet oxygen at 1.2075 Å and fits both Coulomb
and exchange in the spherical def2-SVP orbital basis.

```python
import molpy
import numpy as np
import atomiverse as atv

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 8], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 15.999]))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 1.2075]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(40.0)
mf = atv.scf.UHF("def2-SVP", 9, 7, tol=1e-12, max_iter=200)
mf.set_init_guess("minao")
mf.set_convergence(mf.tol, residual=1e-9)
mf.set_diis(8, 1)
mf.set_damping(0.0)
mf.set_density_fitting("JK", aux_basis="def2-universal-jkfit")
cc = atv.scf.UCCSD(mf)
cc.set_max_iter(200)
cc.set_convergence(1e-10)
result = cc.calc_energy(frame)
print(result.e_tot, result.e_corr, cc.residual_l2, cc.residual_max)
```

Both energies are in Hartree. The last two numbers are the L2 norm and
largest absolute component of an unmixed amplitude update. A successful
solve writes the total energy in eV to this Frame. Failure leaves its
previous energy intact. UCCSD correlates all electrons. The energy change
must fall below 1e-12 Ha and the packed increment below the selected tolerance.
The solver checks the increment again after mixing. Omit the fitting call
to use exact integrals. Coulomb-only fitting (`"J"`) is unsupported. See the
[UCCSD roadmap](../roadmap/post-hf.md) for basis and backend limits.

For [vertical ionizations](../tutorial/methods/scf-eom-cc.md#ueom-ip-ccsd),
call `cc.eom_ip_ccsd(frame, n_states=4)` on an all-electron `atv.scf.UCCSD`
object. It returns an `EOMIPCCSDResult` with both removal spins in
`energy_ev` and normalized right residuals in `residual_norm_ha`.
The Frame receives the parent UCCSD total in run units on success.

For vertical electron attachment, call `cc.eom_ea_ccsd(frame, n_states=1)`.
The result pairs ascending signed gaps in eV with normalized right residuals
in Hartree. The [water cation example](../tutorial/methods/scf-eom-cc.md#vertical-attachment-to-an-open-shell)
explains how the two spin channels contribute and which energy the Frame receives.

## Coupled cluster

::: ATV::cpu::scf::CCSD

::: ATV::cuda::scf::CCSD< UHF >

::: ATV::cpu::scf::CCSDResult

RHF starts from MINAO by default where MINAO is supported, from Hcore elsewhere. Use `density = rhf.initial_density(frame)`
for the total cold-start density or `density, S = rhf.initial_density(frame, with_overlap=True)`
to include the overlap. The arrays are independent of the method's SCF history.

UHF starts from Hcore by default. Call `method.set_init_guess("minao")`
in Python or `method.set_init_guess(ATV::cpu::scf::InitGuess::MINAO)` in C++
before calling `calc_energy(frame)`. The [initial guess example](../tutorial/ch18-scf-techniques.md#initial-guesses)
shows how to inspect both spin densities with `method.initial_density(frame)`,
read the first energy and interpret the projected charge. For spherical
def2-SVP, see [selecting an open-shell state](../tutorial/ch18-scf-techniques.md#selecting-an-open-shell-state)
for the effect of damping and DIIS on a chain of OH radicals.

::: ATV::cpu::scf::MomStyle

::: ATV::cpu::scf::DeltaScfResult

For ordinary Löwdin populations, pass the result handle and the solved
geometry with the same species. Charges follow Frame atom order and use
the Frame charge unit. Spin populations count alpha minus beta electrons
and vanish exactly for a restricted determinant.

```cpp
// Neutral AuH in Frame order Au, H at 1.524 Å.
ATV::cpu::scf::RHF rhf{ATV::cpu::scf::BasisSet::Def2SVP, 0, 1e-12, 200};
rhf.set_ecp("def2-ECP");
rhf.calc_energy(frame);
rhf.set_ecp("");  // Select the basis default for the next RHF solve.
const auto charge = ATV::cpu::lowdin_charge(rhf.result_handle(), frame);
const auto spin = ATV::cpu::lowdin_spin(rhf.result_handle(), frame);
```

The retained effective core potential (ECP) replaces 60 core electrons
on gold. Its effective nuclear charge is +19 e. The 20-electron solve
gives about +0.135547 e on Au and -0.135547 e on H.

For excited-state populations, call `uhf.delta_scf(frame, from, to)`,
then pass `uhf.result_handle()` and the same frame to both functions.
Python's `uhf.delta_scf(..., lowdin=True)` uses the same core correction.

In Python, `RHF.mulliken()` and `UHF.mulliken()` return
`(charges, spin_populations)` from the most recent converged determinant.
Both arrays have shape `(n_atoms,)`, dtype `float64` and the original Frame
order. Charges are in elementary charges, with effective nuclear charges
for ECP centers. Spin populations count alpha minus beta electrons.
The observer uses the physical overlap in the working Cartesian or
spherical basis. Calling it before a solve or after a failed or
unconverged solve raises `RuntimeError`. See the
[water example](../user-guide/python.md#mulliken-charges-and-spin-populations).

## Vertical UKS excitations

`UKS.delta_scf(frame, from_mo, to_mo, *, spin="alpha")` promotes one
electron within the chosen spin channel using frozen IMOM. Both indices
are zero-based in that channel's ground-state spectrum. For example,
`method.delta_scf(frame, 3, 4, spin="beta")` promotes the fourth beta
electron of the water cation. IMOM requires at least one occupied alpha
orbital even for a beta promotion. VV10 and spin flips are unsupported.
`DeltaScfResult` reports `e_ground` and `e_excited` in Hartree,
`delta_e_ev` in eV, `ground_iterations`, excited `iterations` and
dimensionless particle and hole projections. Successful calls publish
the excited energy in eV on the Frame. Read the final masks from
`occupations_alpha` and `occupations_beta` as independent snapshots.
See the [water example](../tutorial/methods/scf-uks.md#vertical-excitation-with-frozen-imom).

::: ATV::cpu::scf::UKS::delta_scf

## Natural population analysis

Natural population analysis runs the borrowed molecular RHF or UHF
reference and writes one row per atom. Use an all-electron basis
without ghost centers. NPA accepts only s, p, d and f shells. A basis
containing g or higher shells is excluded even when HF supports it.
CUDA UHF further requires STO-3G with only s and p shells on every atom.
CUDA restricted NPA starts from a projected MINAO density for uniform
s/p shells with tabulated elements. Other restricted cases start from
the core Hamiltonian. Restricted CUDA NPA caps the orbital gradient
at 1e-8 and uses one shared population per spin, giving exactly zero spin.

For a matched restricted calculation, use `hf = scf.RHF("STO-3G", tol=1e-12)`
with `hf.set_convergence(1e-12, residual=1e-8, density=1e-12)` before
`hf.npa(frame)`. The last threshold requires the Frobenius norm of the change in
total AO density below the specified limit in electrons. Without it
RHF does not make this extra check. CUDA RHF already checks density against
`tol`.

CUDA NPA skips force assembly even when the reference has `compute_force()`
enabled. Existing force columns on the host Frame keep their previous
values. CUDA UHF also releases the converged reference after NPA.
Call `uhf.calc_energy(frame)` again before a response calculation that needs it.

Population and alpha minus beta spin are in electrons. Charge uses the
Frame charge unit. Repeating NPA on the same Frame replaces all three
columns after a successful solve, including when the geometry needs
unit conversion. A deficient overlap or an ambiguous shell partition
raises an exception. See the [tested bases and references](../roadmap/multiscale.md#1-atomic-charges).

This CUDA example prints the oxygen charge of the OH doublet.

```cpp
#include "atomiverse/cuda/scf/npa.cuh"
#include "atomiverse/cuda/scf/uhf.cuh"
#include <iostream>

int main() {
    using namespace ATV;
    cpu::Frame oh(2);
    oh.box = cpu::Box::cubic(40);
    oh.span(kAtom_atomic_number)[0] = 8;
    oh.span(kAtom_atomic_number)[1] = 1;
    oh.span(kAtom_mass)[0] = 15.999;
    oh.span(kAtom_mass)[1] = 1.008;
    oh.span(kAtom_z)[1] = 0.96966;
    ATV::cuda::scf::UHF hf{cpu::scf::BasisSet::STO3G, 5, 4, 0, 1e-12, 200};
    ATV::cuda::scf::NPA{hf}.run(oh);
    std::cout << oh.span(cpu::scf::kNpaCharge)[0] << '\n';
}
```

::: ATV::cpu::scf::NPA

::: ATV::cuda::scf::NPA

::: ATV::cpu::scf::kNpaPopulation

::: ATV::cpu::scf::kNpaCharge

::: ATV::cpu::scf::kNpaSpin

## Electron attachment on RHF

After `mf.calc_energy(frame)`, call `atv.scf.ADC(mf).ea_adc3(n_states=4)`
or `ADC<RHF>{mf}.ea_adc3(4)`. The [EA-ADC(3) guide](../tutorial/methods/scf-adc.md#ea-adc3)
explains the sign of `EAADC3Result.energy_ev`, the corresponding
`spec_factor` and the full residual norms in `residual_norm_ha`.

## Singlet BSE on RHF

After `rhf.calc_energy(frame)`, call `atv.scf.BSE(rhf).solve(n_states=1, tda=False)`
or `BSE<RHF>{rhf}.solve(1, false)` in C++. The solver retains the Python
reference. In C++, keep the reference alive for the solver's lifetime.
Use integer Aufbau occupations with all occupied orbitals first.
Choose one through the number of occupied–virtual pairs. Set `tda=True`
to omit de-excitations. The [water example](../tutorial/methods/scf-green-function.md#bse-intensities)
shows the two spectra.

`BSEResult` gives ascending `energy_ev`, dimensionless `oscillator_strength`
and Cartesian `transition_dipole_au` in e·Bohr with one row per root.
The `gw` field contains the spectral quasiparticle energies used for
static screening. The RHF energy stays on the Frame.

## Spin-conserving UHF excitations

For [neutral ADC(3)](../tutorial/methods/scf-adc.md#neutral-adc3-on-uhf),
call `atv.scf.UADC3(mf).solve(n_states)` after `mf.calc_energy(frame)`.
The C++ equivalent is `ADC<UHF>{mf}.solve(n_states)`.
`ADC3Result.energy_ev` includes negative and near-zero roots in ascending
order. Each `residual_norm_ha` is at most 1e-9 Ha. The root count ranges
from one to the dimension of the spin-conserving singles and doubles space.

Spin-conserving UHF response uses `TDA<UHF> td{mf}` after `mf.calc_energy(frame)`.
Call `td.solve(n_states)` for energies and length-gauge properties, then
`td.amplitudes()` for the jointly normalized alpha and beta blocks.

In Python, `UHFTDA` retains the UHF reference. The dense calculation
allows at most 512 occupied–virtual pairs across both spins, even when
requesting just one root. The following example requests the lowest three
roots above 0.001 Ha for triplet oxygen, then uses the same reference
for both spin-flip spectra.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 8], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 15.999]))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 1.2075]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)
mf = atv.scf.UHF("STO-3G", 9, 7, tol=1e-12, max_iter=200)
mf.set_init_guess("minao")
mf.set_convergence(mf.tol, residual=1e-12)
mf.calc_energy(frame)
roots = atv.scf.UHFTDA(mf).solve(n_states=3)
print(roots.energy_ev, roots.oscillator_strength, roots.transition_dipole_au)
xa, xb = roots.x
ya, yb = roots.y
print(xa.shape, xb.shape)  # (3, 9, 1) and (3, 7, 3)
print(np.sum(xa[0] ** 2 - ya[0] ** 2) + np.sum(xb[0] ** 2 - yb[0] ** 2))  # 1

for solver in (atv.scf.SfTDA, atv.scf.SfTDHF):
    flips = solver(mf).solve(n_states=5)
    print(solver.__name__, flips.energy_ev, flips.residual_norm_ha)
```

## Spin-flip UHF excitations

Both solvers retain `mf`. On this oxygen reference, flipping an alpha
electron to beta lowers the spin projection by one. Reversing the populations
reverses the flip. See the [spin-flip equations](../tutorial/methods/scf-tddft.md#sf-tddft-o2)
for the root selection rules and reference energies. For a few roots in a
large space, the solvers project the exchange action onto a Davidson basis.
Each call returns the full residual norm in Hartree for every reported root.
Reading `residual_norm_ha` gives an independent array, empty when a solver
does not provide diagnostics.

::: ATV::cpu::scf::SfTDA

::: ATV::cpu::scf::SfTDHF

## Excited-state results and methods

::: ATV::cpu::scf::ExcitationChannel

::: ATV::cpu::scf::ExcitedStatesResult

::: ATV::cpu::scf::ExcitedStatesResult::Amplitudes

For spin-conserving response, the optional C++ `result.amplitudes` owns
`x` and `y`. Index each direction by spin (0 for α, 1 for β), then by
root, occupied orbital and virtual orbital. The virtual index varies fastest.
A spin block with no transitions keeps its zero extent. The existing
`TDA<UHF>::amplitudes()` reads X from the last successful solve.

::: ATV::cpu::scf::TDA

`TDA<RHF>::calc_forces(frame, state, h, analytic)` returns total forces for
an isolated molecular singlet, ordered by atom then Cartesian component.
The Python call `atv.scf.TDA(rhf).calc_forces(frame)` selects the first singlet
(index zero) and returns an owned array in Frame force units. It solves
fresh RHF without publishing probe results. The reference must describe
canonical all-electron vacuum RHF. The analytic calculation requires a
packed Coulomb cache within the RHF memory budget. See the
[example](../tutorial/electronic-excitations.md#forces-on-an-excited-state).

For two distinct zero-based excited singlets, use
`atv.scf.TDA(rhf).nac_vectors(frame, state_i=0, state_j=1)` or
`nac_strength` with the same arguments. The vector is an owned float64
array of shape `(N, 3)`. The strength is its Euclidean norm. Both use
inverse Frame length (Å⁻¹ for `electronic`). The C++ vector is flattened
in atom order. Both calls solve fresh molecular RHF at each geometry,
leaving the Frame and retained reference unchanged. See the
[water example](../tutorial/electronic-excitations.md#singlet-derivative-couplings)
for phase and root tracking.

For [open-shell LSDA](../user-guide/python.md#spin-conserving-uks-excitations),
Python `atomiverse.scf.UKSTDA(mf)` retains the UKS reference.
After convergence, `solve(n_states)` returns an owned `ExcitedStatesResult`.
Its array properties return independent NumPy copies of the energies in eV
(`energy_ev`), dimensionless `oscillator_strength`, and length-gauge dipoles
(`transition_dipole_au`, shape `(n_states, 3)`, in e·Bohr).
The `channel` value `ExcitationChannel.singlet` is a placeholder for UKS.
Both `tda` and `alda` are true. Dipole signs depend on the eigenvector phase.

For full LSDA response, `TDDFT<UKS>::calc_forces(frame, state=0)` gives
the negative gradient of the total excited-state energy as 3N values in
atom order. The Python [radical example](../user-guide/python.md#total-forces-on-an-excited-radical)
uses `atv.scf.TDDFT(mf)` and returns an owned float64 array of shape
`(N, 3)` in Frame units. Only isolated zero-based roots of a stable,
canonical all-electron vacuum UKS reference are accepted. A new reference
is solved for each call.

Python `UHF.spin_square()` and `UKS.spin_square()` read the converged
determinant after `calc_energy(frame)` or `calc_forces(frame)`. The return value is a
single dimensionless ⟨S²⟩. On both classes, `spin_contamination()` returns
⟨S²⟩ − S(S + 1) for S = |Nα − Nβ|/2. Both calls raise `RuntimeError`
when the result is unavailable.
See the [OH doublet example](../user-guide/python.md#checking-spin-in-an-unrestricted-calculation).

For GFN1, see
[temperature, occupations and energy units](../tutorial/methods/semiempirical-gfn1-xtb.md#electronic-temperature).
