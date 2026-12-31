#pragma once

#ifdef ATV_GPU_HIP
#include <rocprim/functional.hpp>

namespace cuda
{
template <class T = void>
using maximum = rocprim::maximum<T>;
template <class T = void>
using minimum = rocprim::minimum<T>;
} // namespace cuda
#else
#include <cuda/functional>
#endif
