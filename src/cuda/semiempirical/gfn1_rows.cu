/// @file cuda/semiempirical/gfn1_rows.cu
/// @brief Full molecular neighbor rows for the shell Hamiltonians.
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "gfn1_rows.cuh"

namespace ATV::cuda::semiempirical::internal
{
namespace
{
// Use the live CSR candidates. Classical masks can exclude bonded
// interactions, whereas the electronic structure needs those pairs too.
__global__ void expand(PairList list, int n, int* rows)
{
    constexpr int width = kNeighborClusterSize;
    const int slot = blockIdx.x;
    const int a = list.cl_orig_index[slot];
    if (a < 0 || a >= n)
        return;
    const int cluster = slot / width;
    const int first = list.cl_row_ptr[cluster];
    const int count = list.cl_row_ptr[cluster + 1] - first;
    for (int k = threadIdx.x; k < count * width; k += blockDim.x)
    {
        const int t = list.cl_col_idx[first + k / width];
        const int b = list.cl_orig_index[t * width + k % width];
        if (b >= 0 && b < n)
            rows[a * n + b] = b;
    }
}

// Complete every row even after a failure. The remaining stages are already
// queued and stay in bounds until the host reads the recorded error.
__global__ void validate(int n, const Gfn1Geometry::Vector* xyz, double cutoff, int* rows, int* error)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n * n)
        return;
    const int a = k / n;
    const int b = k % n;
    if (a != b)
    {
        double rr = 0;
        for (int axis = 0; axis < 3; ++axis)
        {
            const double d = xyz[a].x[axis] - xyz[b].x[axis];
            rr += d * d;
        }
        if (rows[k] != b || !(rr <= cutoff * cutoff))
            atomicCAS(error, 0, -6);
    }
    rows[k] = b;
}
} // namespace

void molecular_rows(const PairList& list, int atoms, const Gfn1Geometry::Vector* xyz, double cutoff_bohr, int* rows,
                    int* error, cudaStream_t stream)
{
    ATV_CUDA_CHECK(cudaMemsetAsync(rows, 0xff, sizeof(int) * atoms * atoms, stream));
    expand<<<list.num_clusters * kNeighborClusterSize, kDefaultBlock, 0, stream>>>(list, atoms, rows);
    validate<<<grid_size(atoms * atoms), kDefaultBlock, 0, stream>>>(atoms, xyz, cutoff_bohr, rows, error);
    ATV_CUDA_CHECK(cudaGetLastError());
}
} // namespace ATV::cuda::semiempirical::internal
