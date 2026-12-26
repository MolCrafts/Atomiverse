# SCF on the CUDA backend

The device RHF, RKS, UHF, KUHF, D4 and MP2 methods and the CUDA evaluation entry points.

Rendered from the header comments by the C++ handler of
`molcrafts-zensical-theme`; the [API map](index.md) says which entry point to start from.

::: ATV::cuda::scf::RHF

::: ATV::cuda::MKCharges

::: ATV::cuda::MKCharges::fit

::: ATV::cuda::ChelpgCharges

::: ATV::cuda::ChelpgCharges::fit

::: ATV::cuda::scf::RKS

::: ATV::cuda::scf::RKS::run

::: ATV::cuda::scf::RKS::energy

::: ATV::cuda::scf::RKS::grid_electrons

::: ATV::cuda::scf::RKS::grid_xc_energy

::: ATV::cuda::scf::RKS::iterations

::: ATV::cuda::scf::UHF

For spin-conserving UHF excitations, include
`atomiverse/cuda/scf/tdhf.cuh`. After a standalone `mf.run(frame)`, use
`TDA<UHF> td{mf}` and call `td.run(n_states)` before another solve or
`mf.shutdown()`. Keep `mf` alive while using `td`. The dense solver accepts
up to 512 spin-conserving singles in total and returns roots above 0.001 Ha.
The reference requires STO-3G with s and p shells only. You can reuse it
for successive requests such as `td.run(1)` and `td.run(3)` when at least
three roots pass the threshold. Each call replaces `td.amplitudes()`. The
[UHF replay](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/scf/tddft/uhf-tda.cpp)
shows how to retrieve both spin blocks with `td.amplitudes()`.

::: ATV::cuda::scf::KUHF

::: ATV::cuda::scf::UHF::delta_scf

::: ATV::cuda::scf::UHF::determinant

::: ATV::cuda::scf::D4

::: ATV::cuda::LowdinOutputs

::: ATV::cuda::lowdin_charge

::: ATV::cuda::lowdin_spin

::: ATV::cuda::scf::MP2

::: ATV::cuda::scf::CCSD

::: ATV::cuda::scf::TDA

::: ATV::cuda::scf::FCI

::: ATV::cuda::scf::D3Zero

::: ATV::cuda::scf::D3BJ

::: ATV::cuda::scf::SCF

::: ATV::cuda::semiempirical::GasteigerCharges

::: ATV::cuda::Evaluate

::: ATV::cuda::mc::MC

::: ATV::cuda::mc::TranslateMove

::: ATV::cuda::PathDriver

::: ATV::cuda::BandOperation

::: ATV::cuda::single_point

::: ATV::cuda::xc::xc_cam_grid

## Harmonic restraints

::: ATV::cuda::bias::HarmonicBias

## Vibrations

::: ATV::cuda::vib::Hessian
