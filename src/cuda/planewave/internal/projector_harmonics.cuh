#pragma once
#include "atomiverse/core/pw_projector_harmonics.h"
#include <cufft.h>

namespace ATV::cuda::pw::internal {
using ATV::pw::internal::solid_f;

__device__ inline cufftDoubleComplex projector_phase(int ell, double dot) {
    double sine, cosine;
    sincos(dot, &sine, &cosine);
    switch (ell) {
    case 0: return {cosine, -sine};
    case 1: return {-sine, -cosine};
    case 2: return {-cosine, sine};
    default: return {sine, cosine};
    }
}
} // namespace ATV::cuda::pw::internal
