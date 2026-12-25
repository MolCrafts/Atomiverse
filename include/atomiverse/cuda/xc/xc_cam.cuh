/// @file cuda/xc/xc_cam.cuh
/// @brief Batched semilocal CAM-B3LYP on device-resident spin data.
#pragma once
#include "atomiverse/cuda/device/compat/cuda_runtime.h"
#include "atomiverse/electronic/xc_functional.h"

namespace ATV::cuda::xc {
/// @brief Enqueue the semilocal part of CAM-B3LYP, excluding Fock exchange.
/// @param in Device spans for both spin densities [Bohr^-3] and three gradient products [Bohr^-8].
/// @param out Equal-length device spans for energy density [Ha/Bohr^3], density
/// derivatives [Ha] and gradient-product derivatives [Ha Bohr^5].
/// @param stream Execution stream. Keep all buffers alive until completion.
/// @return No host result. Empty batches enqueue no work.
void xc_cam_grid(const electronic::XcBatch& in, const electronic::XcOutput& out,
                 cudaStream_t stream = nullptr);
} // namespace ATV::cuda::xc
