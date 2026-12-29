#pragma once

#ifdef ATV_GPU_HIP
#include <hip/hip_complex.h>

#define cuCimag hipCimag
#define cuComplex hipComplex
#define cuCreal hipCreal
#define cuDoubleComplex hipDoubleComplex
#define make_cuDoubleComplex make_hipDoubleComplex
#else
#include <cuComplex.h>
#endif
