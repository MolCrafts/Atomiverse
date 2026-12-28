#pragma once
#include "atomiverse/cuda/device/compat/cuda_runtime.h"

namespace ATV::cuda::scf::internal
{
struct KrhfTotals
{
    double mu, entropy, electrons;
};
struct KrhfState
{
    KrhfTotals current, evaluated;
    double energy, free_energy, delta, residual;
    double lo, hi, low_error, high_error;
    unsigned long long minimum, maximum, change;
    double sum;
    int iteration, accepted, failed, active;
    [[nodiscard]] bool ended() const { return (accepted != 0) || (failed != 0); }
};

// All pointers refer to engine storage. valid maps compact retained bands
// into the padded k-major arrays.
struct KrhfBands
{
    int nk, count, pairs;
    double sigma;
    const int* valid;
    const double* eps;
    double *occ, *snapshot;
    KrhfState* state;

    void fill(const int* infos, cudaStream_t stream) const;
    void save(cudaStream_t stream) const;
    void check(const double* electronic, double enuc, double tol, cudaStream_t stream) const;
};
} // namespace ATV::cuda::scf::internal
