#pragma once

#include "atomiverse/cuda/device/compat/curand_kernel.h"
#include "atomiverse/cuda/montecarlo/mc.cuh"

namespace ATV::cuda::mc::internal
{
struct Transaction
{
    curandStatePhilox4_32_10_t rng{};
    SystemScalars accepted;
    BigInt accepts = 0;
    const Trial* replay = nullptr;
    Trial move{};
    pos_t position[3], correction[3];
    ImageInt image[3];
    bool commit = false;
};

__global__ void resolve(Transaction* tx, Frame::Atoms atoms, SystemScalars* scalars, fixed_t* saved, int n);
} // namespace ATV::cuda::mc::internal
