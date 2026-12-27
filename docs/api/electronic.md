# Electronic structure on the CPU

Mean-field methods, their results, the plane-wave and GPW solvers, the semiempirical methods, and the extension point for exchange-correlation functionals.

Rendered from the header comments by the C++ handler of
`molcrafts-zensical-theme`; the [API map](index.md) says which entry point to start from.

::: ATV::cpu::scf::BasisSet

::: ATV::cpu::scf::RHF

::: ATV::cpu::scf::MP2

::: ATV::cpu::scf::MP2Result

::: ATV::cpu::RESPCharges

::: ATV::cpu::scf::DirectRPA

::: ATV::cpu::scf::DirectRPAResult

::: ATV::cpu::scf::FCI

::: ATV::cpu::scf::FCIResult

::: ATV::cpu::scf::G0W0

::: ATV::cpu::scf::G0W0Result

After `rhf.run(frame)`, use `Stability<RHF>{rhf}.run()` for real orbital
stability. The [RHF tutorial](../tutorial/ch02-rhf.md#check-whether-a-converged-rhf-state-is-stable)
shows the Python equivalent.

::: ATV::cpu::scf::Stability

::: ATV::cpu::scf::StabilityResult

::: ATV::cpu::scf::SelectedCI

::: ATV::cpu::scf::SelectedCIResult

::: ATV::cuda::scf::SelectedCI

::: ATV::cpu::scf::ADC

::: ATV::cuda::scf::ADC

::: ATV::cpu::scf::IPADC2Result

::: ATV::cpu::scf::UHF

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
with `hf.conv_tol_grad = 1e-8` and `hf.conv_tol_dm = 1e-12` before
`hf.npa(frame)`. The latter requires the Frobenius norm of the change in
total AO density below the specified limit in electrons. Zero disables
this extra check by default. CUDA RHF already checks density against
`tol`.

CUDA NPA skips force assembly even when the reference has `compute_force`
enabled. Existing force columns on the host Frame keep their previous
values. CUDA UHF also releases the converged reference after NPA.
Call `uhf.run(frame)` again before a response calculation that needs it.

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
    cuda::scf::UHF hf{cpu::scf::BasisSet::STO3G, 5, 4, 0, 1e-12, 200};
    cuda::scf::NPA{hf}.run(oh);
    std::cout << oh.span(cpu::scf::kNpaCharge)[0] << '\n';
}
```

::: ATV::cpu::scf::NPA

::: ATV::cuda::scf::NPA

::: ATV::cpu::scf::kNpaPopulation

::: ATV::cpu::scf::kNpaCharge

::: ATV::cpu::scf::kNpaSpin

Spin-conserving UHF response uses `TDA<UHF> td{mf}` after `mf.run(frame)`.
Call `td.run(n_states)` for energies and length-gauge properties, then
`td.amplitudes()` for the jointly normalized alpha and beta blocks.

::: ATV::cpu::scf::ExcitationChannel

::: ATV::cpu::scf::ExcitedStatesResult

::: ATV::cpu::scf::TDA

For [open-shell LSDA](../user-guide/python.md#spin-conserving-uks-excitations),
Python `atomiverse.scf.UKSTDA(mf)` retains the UKS reference.
After convergence, `run(n_states)` returns an owned `ExcitedStatesResult`.
Its array properties return independent NumPy copies of the energies in eV
(`energy_ev`), dimensionless `oscillator_strength`, and length-gauge dipoles
(`transition_dipole_au`, shape `(n_states, 3)`, in e·Bohr).
The `channel` value `ExcitationChannel.singlet` is a placeholder for UKS.
Both `tda` and `alda` are true. Dipole signs depend on the eigenvector phase.

::: ATV::cpu::scf::TDDFT

::: ATV::cpu::scf::KRHF

::: ATV::cpu::scf::KUHF

::: ATV::cpu::scf::RKS

::: ATV::cpu::scf::RKS::grid_electrons

::: ATV::cpu::scf::RKS::grid_xc_energy

::: ATV::cpu::scf::D3Zero
::: ATV::cpu::scf::XDM
::: ATV::cuda::scf::XDM

::: ATV::cpu::scf::D3BJ

::: ATV::cpu::scf::TkatchenkoScheffler

::: ATV::cuda::scf::TkatchenkoScheffler

::: ATV::cpu::scf::UKS

Python `UHF.spin_square()` and `UKS.spin_square()` read the converged
determinant after `run(frame)` or `forces(frame)`. The return value is a
single dimensionless ⟨S²⟩. On both classes, `spin_contamination()` returns
⟨S²⟩ − S(S + 1) for S = |Nα − Nβ|/2. Both calls raise `RuntimeError`
when the result is unavailable.
See the [OH doublet example](../user-guide/python.md#checking-spin-in-an-unrestricted-calculation).

::: ATV::cpu::scf::SlaterDeterminant

::: ATV::cpu::scf::SpinType

::: ATV::cpu::scf::MeanFieldType

::: ATV::cpu::scf::InitGuess

::: ATV::cpu::scf::SCFInitialGuess

::: ATV::cpu::scf::GradientResult

::: ATV::cpu::xc::XCType

::: ATV::cpu::xc::has_pbe_correlation

::: ATV::electronic::ExchangeEnhancement

::: ATV::cpu::pw::PW

::: ATV::pw::Dispersion

::: ATV::pw::D3

::: ATV::pw::D3Damping

::: ATV::pw::D2

::: ATV::pw::kD2PbeScale

::: ATV::pw::kD2QeCutoffBohr

::: ATV::dispersion::D2Element

::: ATV::dispersion::d2_element

::: ATV::cpu::gpw::GpwDft

::: ATV::cpu::semiempirical::GasteigerCharges

::: ATV::cpu::gpw::PlusU

::: ATV::cpu::gpw::PlusUProjector

::: ATV::cpu::gpw::PlusUOccupation

::: ATV::cpu::semiempirical::AM1

::: ATV::cpu::semiempirical::AM1BCCCharges

::: ATV::cuda::semiempirical::AM1BCCCharges

::: ATV::cpu::semiempirical::RM1

::: ATV::cpu::semiempirical::DFTB0

::: ATV::cuda::semiempirical::DFTB0

::: ATV::cpu::semiempirical::DFTB2

::: ATV::cuda::semiempirical::GFN0

::: ATV::cpu::semiempirical::GFN1

::: ATV::cpu::semiempirical::IPEA

::: ATV::electronic::XcFunctional
