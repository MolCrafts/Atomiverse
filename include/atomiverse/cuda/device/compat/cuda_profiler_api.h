#pragma once

#ifdef ATV_GPU_HIP
#include <hip/hip_runtime_api.h>

#define cudaProfilerStart hipProfilerStart
#define cudaProfilerStop hipProfilerStop
#else
#include <cuda_profiler_api.h>
#endif
