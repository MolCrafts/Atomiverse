/// @file cuda/frame/molpy_exchange.cu
/// @brief Implementation of cuda::from_molpy / cuda::to_molpy.

#include "atomiverse/cuda/frame/molpy_exchange.cuh"

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/frame/transfer.cuh"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace ATV::cuda
{

namespace
{
/// A column the caller did not give is a result once the device put values in
/// it, the rule `to_cpu` applies to the image counts.
template <class T>
void keep_result(cpu::Frame& host, const ColKey<T>& key)
{
    const T* values = std::as_const(host).span(key).data();
    if (std::any_of(values, values + host.nlocal(), [](T value) { return value != 0; }))
        (void)host.span(key); // a mutable span ends Column::unset
}
} // namespace

Frame from_molpy(const molrs::FrameRef& src)
{
    // Reuse the cpu materializer for the molpy block/column contract, then
    // transfer the host frame to the device with an explicit H2D copy.
    cpu::Frame host = cpu::from_molpy(src);
    return cpu::to_cuda(host);
}

void to_molpy(const Frame& src, molrs::FrameRef& dst, bool copy_forces)
{
    // Reading dst first tells to_cpu which columns the caller gave.
    cpu::Frame host = cpu::from_molpy(dst);
    if (host.nlocal() != src.n_atoms())
        throw std::invalid_argument("cuda::to_molpy: the device frame and the molpy.Frame have different atom counts");
    cuda::to_cpu(src, host, copy_forces);
    keep_result(host, kAtom_vx);
    keep_result(host, kAtom_vy);
    keep_result(host, kAtom_vz);
    keep_result(host, kAtom_charge);
    cpu::to_molpy(host, dst);
}

} // namespace ATV::cuda
