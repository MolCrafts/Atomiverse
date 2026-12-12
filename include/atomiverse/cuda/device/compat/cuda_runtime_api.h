#pragma once

#ifdef ATV_GPU_HIP
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#else
#include <cuda_runtime_api.h>
#endif
