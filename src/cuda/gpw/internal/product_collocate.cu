/// @file cuda/gpw/internal/product_collocate.cu
/// @brief Device product-Gaussian collocation for GPW density.
///
/// The shared product window wraps periodic indices and clips isolated ones.
#include "product_window.cuh"

namespace ATV {
namespace cuda {
namespace gpw {
namespace internal {

namespace {

struct DensityScatter {
    double* rho;
    double weight;

    __device__ void operator()(long i, double shape) {
        const double value = weight * shape;
        if (value != 0.0)
            atomicAdd(rho + i, value);
    }
};

__global__ void
collocate_products_sphere_kernel(const DeviceProduct* __restrict__ products,
                                 CollocateGridDesc grid,
                                 double* __restrict__ rho) {
    const DeviceProduct product = products[blockIdx.x];
    if (product.weight == 0.0)
        return;
    __shared__ ProductWindow window;
    __shared__ ProductAxisPoint cache[kProductAxisCacheSize];
    if (threadIdx.x == 0) {
        const double magnitude =
            product.mag > 0.0 ? product.mag : fabs(product.weight);
        window = product_window(grid, product, magnitude);
    }
    __syncthreads();
    if (!(window.radius2 > 0.0))
        return;
    DensityScatter scatter{rho, product.weight};
    visit_product(grid, product, window, cache, scatter);
}

__global__ void integrate_rho_kernel(const double* __restrict__ rho, long nr,
                                     double* __restrict__ acc) {
    __shared__ double s[256];
    const long i = static_cast<long>(blockIdx.x) * blockDim.x
                   + static_cast<long>(threadIdx.x);
    s[threadIdx.x] = (i < nr) ? rho[i] : 0.0;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            s[threadIdx.x] += s[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        atomicAdd(acc, s[0]);
}

__global__ void scale_scalar_kernel(double* x, double factor) { *x *= factor; }

} // namespace

void collocate_products(const CollocateGridDesc& grid,
                        const DeviceProduct* d_prods, int nprod, double* d_rho,
                        cudaStream_t stream) {
    if (nprod <= 0)
        return;
    const long ntot = grid.npts();
    if (ntot <= 0)
        return;

    collocate_products_sphere_kernel<<<nprod, kProductWindowBlock, 0, stream>>>(
        d_prods, grid, d_rho);
}

void collocate_product(const CollocateGridDesc& grid,
                       const DeviceProduct* d_prod, double* d_rho,
                       cudaStream_t stream) {
    collocate_products(grid, d_prod, 1, d_rho, stream);
}

void collocate_integrate_rho(const double* d_rho, long nr, double w,
                             double* d_sum, cudaStream_t stream) {
    cudaMemsetAsync(d_sum, 0, sizeof(double), stream);
    if (nr <= 0)
        return;
    constexpr int kBlock = 256;
    const int grid_dim =
        static_cast<int>((nr + kBlock - 1) / static_cast<long>(kBlock));
    integrate_rho_kernel<<<grid_dim, kBlock, 0, stream>>>(d_rho, nr, d_sum);
    scale_scalar_kernel<<<1, 1, 0, stream>>>(d_sum, w);
}

} // namespace internal
} // namespace gpw
} // namespace cuda
} // namespace ATV
