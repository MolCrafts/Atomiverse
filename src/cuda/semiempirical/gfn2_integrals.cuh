#pragma once
#include "atomiverse/cuda/semiempirical/internal/gfn2_geometry.cuh"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>

namespace ATV::cuda::semiempirical::internal
{
void gfn2_integrals(Gfn2Data data, cudaStream_t stream);
}
