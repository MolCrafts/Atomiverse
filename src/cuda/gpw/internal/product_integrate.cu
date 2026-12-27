/// @file cuda/gpw/internal/product_integrate.cu
/// @brief Device product-Gaussian integrate for GPW V→H path.
///
/// The shared product window wraps periodic indices and clips isolated ones.
#include "atomiverse/cuda/gpw/internal/product_integrate.cuh"

#include "product_window.cuh"

namespace ATV {
namespace cuda {
namespace gpw {
namespace internal {

namespace {

struct PotentialContraction {
    const double* potential;
    double value = 0.0;

    __device__ void operator()(long i, double shape) {
        value += potential[i] * shape;
    }
};

__global__ void integrate_products_sphere_kernel(
    const DeviceProduct* __restrict__ products, CollocateGridDesc grid,
    const double* __restrict__ potential, double* __restrict__ acc) {
    const DeviceProduct product = products[blockIdx.x];
    __shared__ ProductWindow window;
    __shared__ ProductAxisPoint cache[kProductAxisCacheSize];
    if (threadIdx.x == 0) {
        double magnitude = 1.0;
        if (product.geom_mag >= 0) {
            // cpu::gpw::integrate_window_mag samples the wrapped center.
            long center = 0;
            for (int d = 0; d < 3; ++d) {
                const int n = grid.n[d];
                const long i =
                    static_cast<long>(floor(product.pc[d] / (grid.L[d] / n)));
                center = center * n + (i % n + n) % n;
            }
            magnitude = product.geom_mag * fmax(fabs(potential[center]), 0.02);
            if (magnitude < product.eps_drop)
                magnitude = 0;
        }
        window = product_window(grid, product, magnitude, true);
    }
    __syncthreads();
    PotentialContraction contraction{potential};
    if (window.radius2 > 0.0)
        visit_product(grid, product, window, cache, contraction);

    __shared__ double sums[kProductWindowBlock];
    sums[threadIdx.x] = contraction.value;
    __syncthreads();
    for (int stride = kProductWindowBlock / 2; stride > 0; stride >>= 1) {
        if (static_cast<int>(threadIdx.x) < stride)
            sums[threadIdx.x] += sums[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        acc[blockIdx.x] =
            product.geom_mag >= 0 && fabs(sums[0]) < product.eps_drop ? 0.0
                                                                      : sums[0];
}

} // namespace

void integrate_products(const CollocateGridDesc& grid,
                        const DeviceProduct* d_prods, int nprod,
                        const double* d_V, double* d_acc, cudaStream_t stream) {
    if (nprod <= 0)
        return;
    const long ntot = grid.npts();
    if (ntot <= 0) {
        cudaMemsetAsync(d_acc, 0, static_cast<size_t>(nprod) * sizeof(double),
                        stream);
        return;
    }
    integrate_products_sphere_kernel<<<nprod, kProductWindowBlock, 0, stream>>>(
        d_prods, grid, d_V, d_acc);
}

void integrate_product(const CollocateGridDesc& grid,
                       const DeviceProduct* d_prod, const double* d_V,
                       double* d_acc, cudaStream_t stream) {
    integrate_products(grid, d_prod, 1, d_V, d_acc, stream);
}

} // namespace internal
} // namespace gpw
} // namespace cuda
} // namespace ATV
