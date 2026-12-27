/// @file cuda/frame/molpy_exchange.cu
/// @brief Implementation of cuda::from_molpy / cuda::to_molpy.

#include "atomiverse/cuda/frame/molpy_exchange.cuh"

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "ordered_retrieval.cuh"

namespace ATV {
namespace cuda {

Frame from_molpy(const molrs::FrameRef& src) {
    // Reuse the cpu materializer for the molpy block/column contract, then
    // transfer the host frame to the device with an explicit H2D copy.
    cpu::Frame host = cpu::from_molpy(src);
    return cpu::to_cuda(host);
}

void to_molpy(const Frame& src, molrs::FrameRef& dst) {
    // Use the importer's row tags even when molpy omitted the tag column.
    auto host = cpu::from_molpy(dst);
    internal::retrieve_ordered(src, host, true);
    cpu::to_molpy(host, dst);
}

} // namespace cuda
} // namespace ATV
