/// @file benchmarks/perf/md/twin_tolerance.cuh
/// @brief CPU-twin tolerances of the CUDA MD cases by CUDA precision mode.
///        FP64 differs from the CPU only by summation order (pair, PME grid
///        and FFT); mixed and single accumulate in float.
#pragma once

#include "atomiverse/cuda/frame/types.cuh"

namespace atv_perf::twin
{

/// Relative tolerance of a potential energy.
static inline double energy_rtol()
{
    switch (ATV::cuda::kPrecisionMode)
    {
    case ATV::cuda::PrecisionMode::Double:
        return 1e-9;
    case ATV::cuda::PrecisionMode::Mixed:
        return 1e-5;
    case ATV::cuda::PrecisionMode::Single:
        return 1e-4;
    }
    return 0.0;
}

/// Tolerance of a force component relative to the largest |F| of the
/// system: float forces carry ~1e-7 relative rounding per term, summed
/// over a few hundred neighbors.
static inline double force_rtol()
{
    switch (ATV::cuda::kPrecisionMode)
    {
    case ATV::cuda::PrecisionMode::Double:
        return 1e-8;
    case ATV::cuda::PrecisionMode::Mixed:
        return 1e-4;
    case ATV::cuda::PrecisionMode::Single:
        return 1e-3;
    }
    return 0.0;
}

constexpr const char* kWhy = "same force field, cutoff and PME grid/order on cpu::Evaluate; differs "
                             "by summation order (FP64) or float arithmetic (mixed, single)";

} // namespace atv_perf::twin
