/// @file cuda/linalg/batched_eigen.cuh
/// @brief Batched FP64 eigensolve in place that a stream in capture accepts.
#pragma once
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <atomiverse/cuda/device/compat/cusolverDn.h>
#include <cstddef>

namespace ATV::cuda::linalg
{
/// @brief `cusolverDnXsyevBatched` without a wait on the host.
///
/// Since CUDA 13.5 the library gives one matrix to its solver for single matrices, which reads a norm on the
/// host, and it refuses two matrices of order one. Such a batch is solved in scratch with one more matrix.
class BatchedEigen
{
  public:
    BatchedEigen() = default;
    BatchedEigen(const BatchedEigen&) = delete;
    BatchedEigen& operator=(const BatchedEigen&) = delete;
    ~BatchedEigen() { destroy(); }

    /// @brief Reserve scratch for one order; call again for every other order that launch gets.
    /// @param solver Handle with its stream set.
    /// @param hermitian Complex Hermitian matrices instead of real symmetric ones.
    /// @param n Matrix order.
    /// @param count Number of matrices, the same in every call.
    void reserve(cusolverDnHandle_t solver, bool hermitian, int n, int count);
    /// @brief Replace each matrix by its eigenvectors, from the lower triangle.
    /// @param solver Handle with the stream @p stream.
    /// @param n A reserved order.
    /// @param matrices count column-major matrices, one after the other.
    /// @param levels count * n ascending eigenvalues.
    /// @param status count device words, zero on success.
    /// @param stream Stream of the work, possibly in capture.
    void launch(cusolverDnHandle_t solver, int n, void* matrices, double* levels, int* status, cudaStream_t stream);
    void destroy() noexcept;

  private:
    cusolverDnParams_t params_ = nullptr;
    void* work_ = nullptr;       ///< Library scratch.
    void* padded_ = nullptr;     ///< Matrices, levels and status of a batch with one more matrix.
    std::size_t work_bytes_ = 0; ///< Size of work_ [bytes].
    std::size_t padded_bytes_ = 0;
    int count_ = 0;
    bool hermitian_ = false;
};
} // namespace ATV::cuda::linalg
