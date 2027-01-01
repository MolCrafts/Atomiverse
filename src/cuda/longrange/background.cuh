/// @file src/cuda/longrange/background.cuh
/// @brief Neutralizing background of a charged cell, for Ewald and PME.
#pragma once

#include <vector>

#include "atomiverse/core/longrange_math.h"
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/precision.cuh"

namespace ATV::cuda
{

/// @brief Sum the charges and store the background coefficient on the device,
///        where captured graphs read it. Runs at build and between runs.
/// @param ctx Live context and device frame.
/// @param alpha Ewald split [1/length].
/// @param destination Device word: background energy times volume, sign reversed.
inline void upload_background(const BuildContext& ctx, double alpha, double* destination)
{
    std::vector<force_t> charge(ctx.frame.n_local());
    if (!charge.empty())
    {
        ATV_CUDA_CHECK(
            cudaMemcpy(charge.data(), ctx.frame.atoms.charge, charge.size() * sizeof(force_t), cudaMemcpyDeviceToHost));
    }
    double net_charge = 0.0;
    for (const force_t q : charge)
        net_charge += static_cast<double>(q);
    const double background =
        -longrange::background_energy(net_charge, 1.0, alpha, ctx.runtime.units.coulomb_constant());
    ATV_CUDA_CHECK(cudaMemcpy(destination, &background, sizeof(background), cudaMemcpyHostToDevice));
}

} // namespace ATV::cuda
