# SCF on the CUDA backend

The device RHF, RKS, UHF, KUHF, D4 and MP2 methods and the CUDA evaluation entry points.

Rendered from the header comments by the C++ handler of
`molcrafts-zensical-theme`; the [API map](index.md) says which entry point to start from.

--8<-- "cuda-symbols.txt"

For spin-conserving UHF excitations, include
`atomiverse/cuda/scf/tdhf.cuh`. After a standalone `mf.run(frame)`, use
`TDA<UHF> td{mf}` and call `td.run(n_states)` before another solve or
`mf.shutdown()`. Keep `mf` alive while using `td`. The dense solver accepts
up to 512 singles and returns roots above 0.001 Ha. The
[UHF replay](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/scf/tddft/uhf-tda.cpp)
shows how to retrieve both spin blocks with `td.amplitudes()`.

## Harmonic restraints

::: ATV::cuda::bias::HarmonicBias

## Vibrations

::: ATV::cuda::vib::Hessian
