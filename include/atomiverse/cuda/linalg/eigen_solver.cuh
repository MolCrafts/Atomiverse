/// @file cuda/linalg/eigen_solver.cuh
/// @brief Dense symmetric FP64 eigensolve on caller-owned column-major matrices.
#pragma once
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cstddef>

namespace ATV::cuda::linalg {
class EigenSolver {
  public:
    // Molecular HF four-index limit. Resident two-index solves can exceed it.
    static constexpr int jacobi_limit = 215;
    // Above one warp CUDA 13 batched syevj reads back the norm per sweep.
    static constexpr int library_limit = 32;
    // Cooperative shared-memory path for library_limit < n <= jacobi_limit.
    // NPA reuses caller scratch (n*n + blocks doubles) without sorting.
    static int jacobi_blocks(int n);
    static void launch_jacobi(int n, const double* matrix, double* vectors,
                              double* values, cudaStream_t stream, int blocks,
                              double* work, int* status, bool sorted);
    EigenSolver() = default;
    EigenSolver(const EigenSolver&) = delete;
    EigenSolver& operator=(const EigenSolver&) = delete;
    ~EigenSolver() { destroy(); }

    // Reserve scratch at setup. Above jacobi_limit only synthetic SCF may
    // opt into the legacy library solver with internal host readback.
    void build(int n, double* vectors, double* values, cudaStream_t stream,
               bool allow_readback = false);
    // Read the lower triangle. info holds two per-call device words.
    // Initialize first_error to zero once per run, separately from info.
    // For large resident solves only, a zero device predicate preserves
    // vectors and values and clears both status words.
    void launch(int n, const double* matrix, double* vectors, double* values,
                cudaStream_t stream, int* info, int* first_error = nullptr,
                const int* predicate = nullptr);
    void destroy();
    std::size_t device_workspace_bytes() const { return device_work_bytes_; }

  private:
    void* cusolver_handle_ = nullptr; ///< cuSOLVER handle.
    void* jacobi_params_ = nullptr; ///< Parameters for the small cuSOLVER path.
    void* d_work_ = nullptr; ///< Library scratch or custom Jacobi matrix.
    std::size_t device_work_bytes_ = 0; ///< Reserved device workspace [bytes].
    int blocks_ = 0;                ///< Cooperatively resident Jacobi blocks.
    int library_work_elements_ = 0; ///< Small-matrix library scratch length.
    int n_ = 0;                     ///< Matrix order reserved in build.
};
} // namespace ATV::cuda::linalg
