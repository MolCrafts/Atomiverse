#pragma once

#ifdef ATV_GPU_HIP
#include <hiprand/hiprand_kernel.h>

#define curandStatePhilox4_32_10_t hiprandStatePhilox4_32_10_t
#define curand_init hiprand_init
#define curand hiprand
#define curand4 hiprand4
#define curand_normal2_double hiprand_normal2_double
#else
#include <curand_kernel.h>
#endif
