/// @file cuda/gpw/internal/product_integrate.cu
/// @brief Device product-Gaussian integrate for GPW V→H path.
///
/// Periodic: sphere-window integrate twin of collocate (unwrapped r, wrap
/// index — cuda-gpw-product-collocate-pbc). Non-periodic: full-grid bare shape.
#include "atomiverse/cuda/gpw/internal/product_integrate.cuh"

#include "product_window.cuh"
#include "scatter_sum.cuh"

#include <algorithm>
#include <atomiverse/cuda/device/compat/cub/block/block_reduce.cuh>
#include <stdexcept>
#include <string>

namespace ATV {
namespace cuda {
namespace gpw {
namespace internal {

namespace {

__device__ __forceinline__ double product_shape_bare_raw(const DeviceProduct& q,
                                                         const double r[3]) {
    const double dx = r[0] - q.pc[0];
    const double dy = r[1] - q.pc[1];
    const double dz = r[2] - q.pc[2];
    const double r2 = dx * dx + dy * dy + dz * dz;
    double v = exp(-q.p * r2);
    for (int d = 0; d < 3; ++d) {
        const double da = r[d] - q.ra[d];
        const double db = r[d] - q.rb[d];
        v *= ipow_nonneg(da, q.la[d]) * ipow_nonneg(db, q.lb[d]);
    }
    return v;
}

/// Full-grid integrate (non-periodic).
__global__ void integrate_products_fullgrid_kernel(
    const DeviceProduct* __restrict__ prods, int nprod, int n0, int n1, int n2,
    double L0, double L1, double L2, double o0, double o1, double o2,
    const double* __restrict__ V, double* __restrict__ acc) {
    const int q = static_cast<int>(blockIdx.x);
    if (q >= nprod)
        return;
    const long ntot =
        static_cast<long>(n0) * static_cast<long>(n1) * static_cast<long>(n2);
    const DeviceProduct prod = prods[q];
    double local = 0.0;
    for (long idx = static_cast<long>(threadIdx.x); idx < ntot;
         idx += static_cast<long>(blockDim.x)) {
        const int k = static_cast<int>(idx % n2);
        const long t = idx / n2;
        const int j = static_cast<int>(t % n1);
        const int i = static_cast<int>(t / n1);
        const double r[3] = {
            o0 + L0 * static_cast<double>(i) / static_cast<double>(n0),
            o1 + L1 * static_cast<double>(j) / static_cast<double>(n1),
            o2 + L2 * static_cast<double>(k) / static_cast<double>(n2)};
        local += V[idx] * product_shape_bare_raw(prod, r);
    }
    __shared__ double s[256];
    s[threadIdx.x] = local;
    __syncthreads();
    for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0;
         stride >>= 1) {
        if (static_cast<int>(threadIdx.x) < stride)
            s[threadIdx.x] += s[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        acc[q] = s[0];
}

struct PotentialContraction {
    const double* potential;
    double value = 0.0;

    __device__ void operator()(long i, const ProductAxisPoint& x,
                               const ProductAxisPoint& y,
                               const ProductAxisPoint& z) {
        value += potential[i] * (x.factor * y.factor * z.factor);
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
        visit_periodic_product(grid, window, cache, ProductAxis{grid, product},
                               contraction);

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

/// Largest |V| of one level, a bound for the force windows.
__global__ void potential_peak_kernel(const double* __restrict__ potential,
                                      long count, double* __restrict__ peak) {
    double local = 0;
    for (long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<long>(gridDim.x) * blockDim.x)
        local = fmax(local, fabs(potential[i]));
    using Reduce = cub::BlockReduce<double, 256>;
    __shared__ Reduce::TempStorage storage;
    const double largest = Reduce(storage).Reduce(
        local, [](double a, double b) { return fmax(a, b); });
    // Nonnegative doubles order like their bit patterns.
    if (threadIdx.x == 0)
        atomicMax(
            reinterpret_cast<unsigned long long*>(peak),
            static_cast<unsigned long long>(__double_as_longlong(largest)));
}

/// Axis factor and its derivative with respect to the bra center.
struct ProductSlopePoint {
    long offset;
    double distance2;
    double factor;
    double slope;
};

struct ProductSlopeAxis {
    const CollocateGridDesc& grid;
    const DeviceProduct& product;
    double alpha; ///< Bra primitive exponent.

    __device__ ProductSlopePoint operator()(int axis, long index,
                                            long stride) const {
        const auto point =
            product_axis_point(grid, product, axis, index, stride);
        const double x =
            grid.origin[axis]
            + grid.L[axis] * static_cast<double>(index) / grid.n[axis];
        const double bra = x - product.ra[axis];
        double slope = 2 * alpha * bra * point.factor;
        if (const int l = product.la[axis]) {
            const double dx = x - product.pc[axis];
            slope -= l * exp(-product.p * dx * dx) * ipow_nonneg(bra, l - 1)
                     * ipow_nonneg(x - product.rb[axis], product.lb[axis]);
        }
        return {point.offset, point.distance2, point.factor, slope};
    }
};

struct SlopeContraction {
    const double* potential;
    double value[3] = {0, 0, 0};

    __device__ void operator()(long i, const ProductSlopePoint& x,
                               const ProductSlopePoint& y,
                               const ProductSlopePoint& z) {
        const double v = potential[i];
        value[0] += v * (x.slope * y.factor * z.factor);
        value[1] += v * (x.factor * y.slope * z.factor);
        value[2] += v * (x.factor * y.factor * z.slope);
    }
};

/// One product per block: all three components in one window traversal.
__global__ void product_center_forces_kernel(
    const DeviceProduct* __restrict__ products,
    const DeviceProductGeom* __restrict__ geometry,
    const DevicePrimRef* __restrict__ prims,
    const DevicePrimContrib* __restrict__ contribs,
    const int* __restrict__ owner, CollocateGridDesc grid,
    const double* __restrict__ potential, const double* __restrict__ peak,
    ScatterSum forces) {
    const DeviceProduct product = products[blockIdx.x];
    if (product.weight == 0.0)
        return;
    const DevicePrimRef bra = prims[geometry[blockIdx.x].ua];
    __shared__ ProductWindow window;
    __shared__ ProductSlopePoint cache[kProductAxisCacheSize];
    if (threadIdx.x == 0) {
        // The derivative raises the degree by one and scales the magnitude by
        // at most max(1, 2 alpha, l), as in the CPU center gradient.
        DeviceProduct raised = product;
        ++raised.integration_L;
        const int degree = product.la[0] + product.la[1] + product.la[2];
        const double scale = fmax(1.0, fmax(2 * bra.alpha, double(degree)));
        window =
            product_window(grid, raised, product.mag * scale * *peak, true);
    }
    __syncthreads();
    if (!(window.radius2 > 0.0))
        return;
    SlopeContraction contraction{potential};
    visit_periodic_product(grid, window, cache,
                           ProductSlopeAxis{grid, product, bra.alpha},
                           contraction);
    // Every AO of a primitive sits on the primitive's atom.
    const int atom = owner[contribs[bra.cbeg].mu];
    // Ordered pairs and a symmetric P make the ket term equal the bra term.
    const double scale =
        -2 * (grid.L[0] * grid.L[1] * grid.L[2])
        / (static_cast<double>(grid.n[0]) * grid.n[1] * grid.n[2])
        * product.weight;
    using Reduce = cub::BlockReduce<double, kProductWindowBlock>;
    __shared__ Reduce::TempStorage storage;
    for (int axis = 0; axis < 3; ++axis) {
        const double sum = Reduce(storage).Sum(contraction.value[axis]);
        if (threadIdx.x == 0)
            forces.add(3 * atom + axis, scale * sum);
        __syncthreads();
    }
}

} // namespace

void accumulate_product_center_forces(
    const CollocateGridDesc& grid, const DeviceProduct* d_prods,
    const DeviceProductGeom* d_geom, const DevicePrimRef* d_prims,
    const DevicePrimContrib* d_contribs, int nprod, const int* d_owner,
    const double* d_V, double* d_peak, double* d_forces, cudaStream_t stream,
    unsigned long long* fraction) {
    if (nprod <= 0)
        return;
    if (!grid.periodic || !(grid.eps_win > 0))
        throw std::invalid_argument("accumulate_product_center_forces: only a "
                                    "periodic grid with a window tolerance");
    const auto check = [](cudaError_t error) {
        if (error != cudaSuccess)
            throw std::runtime_error(
                std::string("accumulate_product_center_forces: ")
                + cudaGetErrorString(error));
    };
    const long npts = grid.npts();
    check(cudaMemsetAsync(d_peak, 0, sizeof(double), stream));
    potential_peak_kernel<<<std::min<long>((npts + 255) / 256, 1024), 256, 0,
                            stream>>>(d_V, npts, d_peak);
    product_center_forces_kernel<<<nprod, kProductWindowBlock, 0, stream>>>(
        d_prods, d_geom, d_prims, d_contribs, d_owner, grid, d_V, d_peak,
        ScatterSum{d_forces, fraction});
    check(cudaGetLastError());
}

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
    constexpr int kBlock = 256;
    if (grid.periodic) {
        auto window_grid = grid;
        if (!(window_grid.eps_win > 0.0))
            window_grid.eps_win = 1e-14;
        integrate_products_sphere_kernel<<<nprod, kProductWindowBlock, 0,
                                           stream>>>(d_prods, window_grid, d_V,
                                                     d_acc);
    } else {
        integrate_products_fullgrid_kernel<<<nprod, kBlock, 0, stream>>>(
            d_prods, nprod, grid.n[0], grid.n[1], grid.n[2], grid.L[0],
            grid.L[1], grid.L[2], grid.origin[0], grid.origin[1],
            grid.origin[2], d_V, d_acc);
    }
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
