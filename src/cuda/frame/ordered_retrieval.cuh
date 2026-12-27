#pragma once

#include "atomiverse/cuda/frame/transfer.cuh"

namespace ATV::cuda::internal {
// Same-population export only. True means the next input refresh must
// replace device storage before applying host row-indexed edits.
bool retrieve_ordered(const Frame& device, cpu::Frame& host, bool copy_forces);
} // namespace ATV::cuda::internal
