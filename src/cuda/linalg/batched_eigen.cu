/// @file cuda/linalg/batched_eigen.cu
/// @brief Batched FP64 eigensolve in place that a stream in capture accepts.
#include "atomiverse/cuda/linalg/batched_eigen.cuh"

#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/blas_error.cuh"
#include "atomiverse/cuda/device/error.cuh"

#include <complex>
#include <stdexcept>

namespace ATV::cuda::linalg
{
namespace
{
/// The number of matrices that the library solves on the device alone.
int batch_size([[maybe_unused]] int n, int count)
{
#ifdef ATV_GPU_HIP
    return count;
#else
    return count == (n == 1 ? 2 : 1) ? count + 1 : count;
#endif
}

void grow(void*& buffer, std::size_t& capacity, std::size_t bytes)
{
    if (bytes <= capacity)
        return;
    ATV_CUDA_CHECK(cudaFree(buffer));
    buffer = nullptr;
    capacity = 0;
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&buffer, bytes));
    capacity = bytes;
}
} // namespace

void BatchedEigen::reserve(cusolverDnHandle_t solver, bool hermitian, int n, int count)
{
    if (n < 1 || count < 1 || (count_ && (count != count_ || hermitian != hermitian_)))
        throw std::invalid_argument("CUDA batched eigensolver: invalid or changed batch");
    count_ = count;
    hermitian_ = hermitian;
    if (!params_)
        check_solver(cusolverDnCreateParams(&params_));
    const int batch = batch_size(n, count);
    if (batch != count)
    {
        const std::size_t scalar = hermitian ? sizeof(std::complex<double>) : sizeof(double);
        const std::size_t rows = static_cast<std::size_t>(batch) * n;
        grow(padded_, padded_bytes_, rows * n * scalar + rows * sizeof(double) + batch * sizeof(int));
    }
    const auto type = hermitian ? CUDA_C_64F : CUDA_R_64F;
    std::size_t device = 0;
    std::size_t host = 0;
    // A size query reads neither the matrix nor the levels.
    check_solver(cusolverDnXsyevBatched_bufferSize(solver, params_, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n,
                                                   type, padded_, n, CUDA_R_64F, padded_, type, &device, &host, batch));
    if (host)
        throw std::runtime_error("CUDA batched eigensolver: the library needs host memory");
    grow(work_, work_bytes_, device);
}

void BatchedEigen::launch(cusolverDnHandle_t solver, int n, void* matrices, double* levels, int* status,
                          cudaStream_t stream)
{
    if (!count_)
        throw std::logic_error("CUDA batched eigensolver: launch before reserve");
    const int batch = batch_size(n, count_);
    const std::size_t scalar = hermitian_ ? sizeof(std::complex<double>) : sizeof(double);
    const std::size_t matrix_bytes = static_cast<std::size_t>(n) * n * scalar;
    void* solved = matrices;
    double* solved_levels = levels;
    int* solved_status = status;
    if (batch != count_)
    {
        solved = padded_;
        solved_levels = reinterpret_cast<double*>(static_cast<char*>(padded_) + batch * matrix_bytes);
        solved_status = reinterpret_cast<int*>(solved_levels + static_cast<std::size_t>(batch) * n);
        ATV_CUDA_CHECK(cudaMemcpyAsync(solved, matrices, count_ * matrix_bytes, cudaMemcpyDeviceToDevice, stream));
        ATV_CUDA_CHECK(cudaMemsetAsync(static_cast<char*>(solved) + count_ * matrix_bytes, 0, matrix_bytes, stream));
    }
    const auto type = hermitian_ ? CUDA_C_64F : CUDA_R_64F;
    check_solver(cusolverDnXsyevBatched(solver, params_, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, type,
                                        solved, n, CUDA_R_64F, solved_levels, type, work_, work_bytes_, nullptr, 0,
                                        solved_status, batch));
    if (batch != count_)
    {
        ATV_CUDA_CHECK(cudaMemcpyAsync(matrices, solved, count_ * matrix_bytes, cudaMemcpyDeviceToDevice, stream));
        ATV_CUDA_CHECK(cudaMemcpyAsync(levels, solved_levels, static_cast<std::size_t>(count_) * n * sizeof(double),
                                       cudaMemcpyDeviceToDevice, stream));
        ATV_CUDA_CHECK(cudaMemcpyAsync(status, solved_status, count_ * sizeof(int), cudaMemcpyDeviceToDevice, stream));
    }
}

void BatchedEigen::destroy() noexcept
{
    if (params_)
        cusolverDnDestroyParams(params_);
    params_ = nullptr;
    cudaFree(work_);
    cudaFree(padded_);
    work_ = padded_ = nullptr;
    work_bytes_ = padded_bytes_ = 0;
    count_ = 0;
}
} // namespace ATV::cuda::linalg
