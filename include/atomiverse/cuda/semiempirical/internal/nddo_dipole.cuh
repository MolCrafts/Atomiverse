/// @file cuda/semiempirical/internal/nddo_dipole.cuh
/// @brief Molecular dipole from the total s,p density during result publication.
#pragma once

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_fock.cuh"

namespace ATV::cuda::semiempirical::internal
{
/// Pople and Beveridge, Approximate Molecular Orbital Theory (1970).
/// Each atom contributes q R and both symmetric s-p elements. The first
/// density plane is spin-summed, also for unrestricted calculations.
/// One warp per block. The charge kernel clears the three accumulators.
__device__ inline void nddo_dipole(int count, int n, const NDDOAtom* atoms, const double* density,
                                   const double* charges, const pos_t* x, const pos_t* y, const pos_t* z, double* debye)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double mx = 0;
    double my = 0;
    double mz = 0;
    if (i < count)
    {
        const double q = charges[i];
        mx = q * x[i];
        my = q * y[i];
        mz = q * z[i];
        const auto& atom = atoms[i];
        if (atom.n_orbitals == 4)
        {
            const int ss = atom.first_ao * (n + 1);
            const double twice_sp = 2 * atom.dd * units::kBohrInAngstrom;
            mx -= twice_sp * density[ss + 1];
            my -= twice_sp * density[ss + 2];
            mz -= twice_sp * density[ss + 3];
        }
    }
    // Each lane receives all three sums. Submit the three atomic additions
    // together from adjacent lanes instead of serializing them on lane zero.
    const auto group = warp::subgroup();
    mx = warp::reduce(group, mx, warp::Plus<double>{});
    my = warp::reduce(group, my, warp::Plus<double>{});
    mz = warp::reduce(group, mz, warp::Plus<double>{});
    const int lane = warp::lane();
    if (lane < 3)
    {
        const double sum = lane == 0 ? mx : (lane == 1 ? my : mz);
        atomicAdd(debye + lane, sum * (units::kAuDipoleInDebye / units::kBohrInAngstrom));
    }
}
} // namespace ATV::cuda::semiempirical::internal
