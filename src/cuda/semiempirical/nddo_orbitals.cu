/// @file cuda/semiempirical/nddo_orbitals.cu
/// @brief Eigenvalues of the physical Fock matrix at the accepted density.
#include "atomiverse/cuda/semiempirical/internal/nddo_workspace.cuh"

#include "atomiverse/cuda/device/error.cuh"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ATV::cuda::semiempirical::internal
{
void NddoWorkspace::clear_orbitals() noexcept
{
    constexpr double missing = std::numeric_limits<double>::quiet_NaN();
    result.orbital_energies_ev.clear();
    result.occupations.clear();
    result.homo_lumo_gap_ev = missing;
    result.alpha_orbital_energies_ev.clear();
    result.alpha_occupations.clear();
    result.alpha_homo_lumo_gap_ev = missing;
    result.beta_orbital_energies_ev.clear();
    result.beta_occupations.clear();
    result.beta_homo_lumo_gap_ev = missing;
}

void NddoWorkspace::download_orbitals(cudaStream_t stream)
{
    // A parent may already have detached its stream. The solver is idle
    // here, and ensure() sets its stream again on the next evaluation.
    check_solver(cusolverDnSetStream(solver, stream));
    auto* matrix = unpaired ? c : (forces_valid && !ion ? eigen_work : f);
    auto* info = metrics->spin_info;
    const bool ready = forces_valid && host_metrics->levels_ready;
    if (spectrum_work_size)
    {
        // Large restricted SCF steps can use projector rotations. Resolve
        // all roots once, without any back transformation of eigenvectors.
        check_solver(cusolverDnDsyevd(solver, CUSOLVER_EIG_MODE_NOVECTOR, CUBLAS_FILL_MODE_LOWER, n, matrix, n,
                                      eigenvalues, static_cast<double*>(scratch), spectrum_work_size, info));
    }
    else if (!ready)
    {
        batched->launch(solver, n, matrix, eigenvalues, info, stream);
    }
    const int channels = unpaired ? 2 : 1;
    auto& first = unpaired ? result.alpha_orbital_energies_ev : result.orbital_energies_ev;
    first.resize(n);
    if (unpaired)
        result.beta_orbital_energies_ev.resize(n);
    if (!ready)
    {
        ATV_CUDA_CHECK(
            cudaMemcpyAsync(host_metrics->spin_info, info, channels * sizeof(int), cudaMemcpyDeviceToHost, stream));
    }
    ATV_CUDA_CHECK(cudaMemcpyAsync(first.data(), eigenvalues, n * sizeof(double), cudaMemcpyDeviceToHost, stream));
    if (unpaired)
    {
        ATV_CUDA_CHECK(cudaMemcpyAsync(result.beta_orbital_energies_ev.data(), eigenvalues + n, n * sizeof(double),
                                       cudaMemcpyDeviceToHost, stream));
    }
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (ready)
    {
        host_metrics->spin_info[0] = 0;
        std::ranges::sort(first);
    }

    const auto fill = [&](int spin, int count, const std::vector<double>& levels, std::vector<double>& occupations) {
        if (host_metrics->spin_info[spin] ||
            !std::ranges::all_of(levels, [](double value) { return std::isfinite(value); }))
            throw std::runtime_error("CUDA NDDO failed to resolve the final orbital spectrum");
        occupations.assign(n, 0.);
        std::fill_n(occupations.begin(), count, unpaired ? 1. : 2.);
        if (count == 0 || count == n)
            return std::numeric_limits<double>::quiet_NaN();
        return levels[count] - levels[count - 1];
    };
    if (unpaired)
    {
        result.alpha_homo_lumo_gap_ev = fill(0, occupied, first, result.alpha_occupations);
        result.beta_homo_lumo_gap_ev = fill(1, beta_occupied, result.beta_orbital_energies_ev, result.beta_occupations);
    }
    else
    {
        result.homo_lumo_gap_ev = fill(0, occupied, first, result.occupations);
    }
}
} // namespace ATV::cuda::semiempirical::internal
