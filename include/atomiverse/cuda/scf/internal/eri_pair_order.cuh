#pragma once

#include "atomiverse/cuda/device/compat/thrust/device_vector.h"

namespace ATV::cuda::scf::internal {

// Owned by the outer method. Geometry updates replace the SCF cycle but
// reuse both sides of the radix sort and its temporary storage.
struct EriPairOrder {
    thrust::device_vector<double> keys;
    thrust::device_vector<int> indices;
    thrust::device_vector<unsigned char> scratch;

    void reserve(void* stream);
};

} // namespace ATV::cuda::scf::internal
