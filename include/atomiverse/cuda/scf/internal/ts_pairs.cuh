#pragma once
#include "atomiverse/core/dispersion/internal/ts.h"
#include "atomiverse/cuda/device/compat/cuda_runtime.h"

namespace ATV::cuda::scf::internal {
struct TsContribution {
    double energy, adjoint, fx, fy, fz;
};

// Isolated molecular TS in atomic units. Device arrays contain n entries
// (3*n interleaved xyz). Sum energy over atoms. Check invalid at retrieval
// together with the other electronic failure flags. Caller clears it in setup.
void ts_pairs(int n, const double* xyz,
              const dispersion::internal::TsAtom* free_atoms,
              const double* volumes, double sr, double damping,
              dispersion::internal::TsAtom* scaled, TsContribution* result,
              int* invalid, cudaStream_t stream);
} // namespace ATV::cuda::scf::internal
