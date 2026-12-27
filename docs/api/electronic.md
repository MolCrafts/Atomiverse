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

[GFN1 temperature, occupations and energy units](../tutorial/methods/semiempirical-gfn1-xtb.md#electronic-temperature)

::: ATV::cpu::semiempirical::GFN1

::: ATV::cpu::semiempirical::GFN1::run

::: ATV::cpu::semiempirical::GFN1::forces

::: ATV::cpu::semiempirical::GFN1::last_occupations

::: ATV::cpu::semiempirical::GFN1::last_charges

::: ATV::cpu::semiempirical::GFN1::last_electron_count

::: ATV::cpu::semiempirical::GFN1::last_entropy

::: ATV::cpu::semiempirical::GFN1::last_internal_energy

::: ATV::cpu::semiempirical::GFN1::last_energy

::: ATV::cpu::semiempirical::GFN1::last_scc_residual

::: ATV::cpu::semiempirical::GFN1::last_scc_iterations

::: ATV::cuda::semiempirical::GFN1

::: ATV::cuda::semiempirical::GFN1::run

::: ATV::cuda::semiempirical::GFN1::forces

::: ATV::cuda::semiempirical::GFN1::last_occupations

::: ATV::cuda::semiempirical::GFN1::last_charges

::: ATV::cuda::semiempirical::GFN1::last_electron_count

::: ATV::cuda::semiempirical::GFN1::last_entropy

::: ATV::cuda::semiempirical::GFN1::last_internal_energy

::: ATV::cuda::semiempirical::GFN1::last_energy

::: ATV::cuda::semiempirical::GFN1::last_scc_residual

::: ATV::cuda::semiempirical::GFN1::last_scc_iterations

::: ATV::cpu::semiempirical::IPEA

::: ATV::electronic::XcFunctional
