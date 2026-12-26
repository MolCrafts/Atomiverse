# Electronic structure on the CPU

Mean-field methods, their results, the plane-wave and GPW solvers, the semiempirical methods, and the extension point for exchange-correlation functionals.

Rendered from the header comments by the C++ handler of
`molcrafts-zensical-theme`; the [API map](index.md) says which entry point to start from.

::: ATV::cpu::scf::BasisSet

::: ATV::cpu::scf::RHF

::: ATV::cpu::scf::FCI

::: ATV::cpu::scf::FCIResult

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

::: ATV::cpu::scf::TDA

For [open-shell LSDA](../user-guide/python.md#spin-conserving-uks-excitations),
Python `atomiverse.scf.UKSTDA(mf)` retains the UKS reference.
After convergence, `run(n_states)` returns an owned `ExcitedStatesResult`.
Its read-only properties give energies in eV (`energy_ev`), dimensionless
`oscillator_strength`, and a NumPy copy of the length-gauge dipoles
(`transition_dipole_au`, shape `(n_states, 3)`, in e·Bohr).
Both `tda` and `alda` are true. Dipole signs depend on the eigenvector phase.

::: ATV::cpu::scf::ExcitedStatesResult

::: ATV::cpu::scf::KUHF

::: ATV::cpu::scf::RKS

::: ATV::cpu::scf::RKS::grid_electrons

::: ATV::cpu::scf::RKS::grid_xc_energy

::: ATV::cpu::scf::D3Zero
::: ATV::cpu::scf::XDM
::: ATV::cuda::scf::XDM

::: ATV::cpu::scf::D3BJ

::: ATV::cpu::scf::UKS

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

::: ATV::electronic::XcFunctional
