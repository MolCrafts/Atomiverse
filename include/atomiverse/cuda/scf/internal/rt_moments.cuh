#pragma once
#include "atomiverse/cuda/device/compat/cublas_v2.h"
#include "atomiverse/cuda/scf/scf_workspace.cuh"

namespace ATV::cuda::scf::internal
{
struct RTMoments
{
    double* position{};
    double* nuclear{};
    void launch(const SCFWorkspace& ws, cublasHandle_t handle, cudaStream_t stream);
    RTMoments() = default;
    RTMoments(const RTMoments&) = delete;
    RTMoments& operator=(const RTMoments&) = delete;
    ~RTMoments();
};
} // namespace ATV::cuda::scf::internal
