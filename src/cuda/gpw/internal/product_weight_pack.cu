/// @file cuda/gpw/internal/product_weight_pack.cu
/// @brief Device kernels for GPW product density weight + V_AO scatter.
///
/// Twins of host `product_density_weight` / `scatter_product_acc` in
/// `gpw_solver.cu`. All product loops run on device; P is column-major
/// matching `cpu::linalg::RealMatrix` / `AoDiisEigenDevice::d_P()`.
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/gpw/internal/product_weight_pack.cuh"

#include "atomiverse/cuda/device/compat/cub/block/block_reduce.cuh"
#include "product_window.cuh"

#include <stdexcept>
#include <string>

namespace ATV {
namespace cuda {
namespace gpw {
namespace internal {
namespace {

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("ProductWeightPackDevice: ") + what
                                 + ": " + cudaGetErrorString(e));
}

/// @brief Density weight for one product from column-major P.
///
/// Host twin uses row-major mat_to_vec: P_row[μ·nb+ν] = P(μ,ν).
/// Column-major: P_col[μ + ν·nb] = P(μ,ν). Same value.
__device__ __forceinline__ double
product_weight_device(const DeviceProductGeom& g,
                      const DevicePrimRef* __restrict__ prims,
                      const DevicePrimContrib* __restrict__ contribs, int nb,
                      const double* __restrict__ P) {
    const DevicePrimRef A = prims[g.ua];
    const DevicePrimRef B = prims[g.ub];
    double s = 0.0;
    for (int i = 0; i < A.cn; ++i) {
        const DevicePrimContrib ca = contribs[A.cbeg + i];
        // row of column-major P starts at ca.mu (stride nb for columns).
        double rs = 0.0;
        for (int j = 0; j < B.cn; ++j) {
            const DevicePrimContrib cb = contribs[B.cbeg + j];
            rs += P[ca.mu + cb.mu * nb] * cb.coeff;
        }
        s += ca.coeff * rs;
    }
    return s * g.k;
}

__global__ void pack_weights_kernel(
    const double* __restrict__ P, const DeviceProductGeom* __restrict__ geom,
    const DevicePrimRef* __restrict__ prims,
    const DevicePrimContrib* __restrict__ contribs,
    DeviceProduct* __restrict__ prods, int nprod, int nb, double eps_drop) {
    const int ip = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (ip >= nprod)
        return;
    const DeviceProductGeom g = geom[ip];
    const double* cell_P = P + static_cast<size_t>(g.cell) * nb * nb;
    double w = product_weight_device(g, prims, contribs, nb, cell_P);
    if (fabs(w) < eps_drop)
        w = 0.0;
    DeviceProduct q;
    q.p = g.p;
    q.geom_mag = g.geom_mag;
    q.eps_drop = eps_drop;
    q.weight = w;
    // Per-monom default; apply_group_max_mag lifts mag + L_win to group max.
    q.mag = fabs(w);
    q.L_win = g.la[0] + g.la[1] + g.la[2] + g.lb[0] + g.lb[1] + g.lb[2];
    for (int d = 0; d < 3; ++d) {
        q.pc[d] = g.pc[d];
        q.ra[d] = g.ra[d];
        q.rb[d] = g.rb[d];
        q.la[d] = g.la[d];
        q.lb[d] = g.lb[d];
    }
    prods[ip] = q;
}

// One block per shell task. A lane accumulates a Cartesian coefficient
// in product order, matching product_collint.cpp without a dense cxyz table.
constexpr int kGroupThreads = 32;

__device__ double shifted_power(int n, int k, double shift) {
    double choose = 1;
    for (int i = 1; i <= k; ++i)
        choose = choose * (n - i + 1) / i;
    return choose * ipow_nonneg(shift, n - k);
}

__global__ void group_max_mag_kernel(DeviceProduct* __restrict__ prods,
                                     const int* __restrict__ task_beg,
                                     const int* __restrict__ task_end) {
    const int beg = task_beg[blockIdx.x];
    const int end = task_end[blockIdx.x];
    int extent[3] = {1, 1, 1};
    double magnitude = 0;
    int full = 0, live = 0;
    for (int i = beg; i < end; ++i) {
        const auto& q = prods[i];
        int degree = 0;
        for (int d = 0; d < 3; ++d) {
            const int l = q.la[d] + q.lb[d];
            degree += l;
            if (q.weight != 0)
                extent[d] = max(extent[d], l + 1);
        }
        full = max(full, degree);
        if (q.weight != 0)
            live = max(live, degree);
        magnitude = fmax(magnitude, fabs(q.weight));
    }
    double peak = 0;
    const int count = extent[0] * extent[1] * extent[2];
    for (int j = threadIdx.x; live && j < count; j += kGroupThreads) {
        const int powers[3] = {j / (extent[1] * extent[2]),
                               j / extent[2] % extent[1], j % extent[2]};
        if (powers[0] + powers[1] + powers[2] > live)
            continue;
        double coefficient = 0;
        for (int i = beg; i < end; ++i) {
            const auto& q = prods[i];
            double term = q.weight;
            for (int d = 0; d < 3 && term != 0; ++d) {
                // Coefficient of x^power in (x+P-A)^la (x+P-B)^lb.
                const int power = powers[d];
                double axis = 0;
                for (int k = max(0, power - q.lb[d]); k <= min(power, q.la[d]);
                     ++k)
                    axis +=
                        shifted_power(q.la[d], k, q.pc[d] - q.ra[d])
                        * shifted_power(q.lb[d], power - k, q.pc[d] - q.rb[d]);
                term *= axis;
            }
            coefficient += term;
        }
        peak = fmax(peak, fabs(coefficient));
    }
    using Reduce = cub::BlockReduce<double, kGroupThreads>;
    __shared__ Reduce::TempStorage storage;
    const double largest = Reduce(storage).Reduce(
        peak, [](double a, double b) { return fmax(a, b); });
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = beg; i < end; ++i) {
            prods[i].mag = magnitude;
            prods[i].L_win = live;
            prods[i].integration_L = full;
            prods[i].coefficient_max = largest;
        }
    }
}

/// @brief Sequential product loop matching host scatter order.
///
/// One thread walks all products so V accumulation is bit-identical to the
/// host twin (atomicAdd over shared (μ,ν) is non-associative and can thrash
/// dual-channel O₂ UKS DIIS). Throughput is fine for Γ product lists.
__global__ void
scatter_acc_kernel(const DeviceProductGeom* __restrict__ geom,
                   const DevicePrimRef* __restrict__ prims,
                   const DevicePrimContrib* __restrict__ contribs,
                   const double* __restrict__ acc, int nprod, int nb,
                   double w_grid, double* __restrict__ V) {
    if (blockIdx.x != 0 || threadIdx.x != 0)
        return;
    for (int ip = 0; ip < nprod; ++ip) {
        const double ig = acc[ip];
        if (ig == 0.0)
            continue;
        const DeviceProductGeom g = geom[ip];
        double* cell_V = V + static_cast<size_t>(g.cell) * nb * nb;
        const DevicePrimRef A = prims[g.ua];
        const DevicePrimRef B = prims[g.ub];
        const double sw = g.k * w_grid * ig;
        for (int i = 0; i < A.cn; ++i) {
            const DevicePrimContrib ca = contribs[A.cbeg + i];
            const double cas = ca.coeff * sw;
            for (int j = 0; j < B.cn; ++j) {
                const DevicePrimContrib cb = contribs[B.cbeg + j];
                // V(μ,ν) column-major index μ + ν·nb
                cell_V[ca.mu + cb.mu * nb] += cas * cb.coeff;
            }
        }
    }
}

/// @brief Block-reduce Σ P_i M_i into d_out (atomic).
__global__ void frobenius_kernel(const double* __restrict__ P,
                                 const double* __restrict__ M, long n,
                                 double* __restrict__ out) {
    __shared__ double s[256];
    const long i = static_cast<long>(blockIdx.x) * blockDim.x
                   + static_cast<long>(threadIdx.x);
    double v = 0.0;
    if (i < n)
        v = P[i] * M[i];
    s[threadIdx.x] = v;
    __syncthreads();
    for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0;
         stride >>= 1) {
        if (static_cast<int>(threadIdx.x) < stride)
            s[threadIdx.x] += s[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        atomicAdd(out, s[0]);
}

constexpr int kBlock = 256;

} // namespace

void ProductWeightPackDevice::build(cudaStream_t stream, int nb,
                                    const DevicePrimRef* d_prims,
                                    const DevicePrimContrib* d_contribs,
                                    int ncells) {
    destroy();
    if (nb < 1)
        throw std::invalid_argument(
            "ProductWeightPackDevice::build: nb must be >= 1");
    if (!d_prims || !d_contribs || ncells < 1)
        throw std::invalid_argument(
            "ProductWeightPackDevice::build: empty primitive tables or cells");
    stream_ = stream;
    nb_ = nb;
    d_prims_ = d_prims;
    d_contribs_ = d_contribs;
    v_bytes_ = static_cast<size_t>(ncells) * nb * nb * sizeof(double);
    check_cuda(ATV::cuda::device_malloc(&d_V_, v_bytes_), "malloc d_V");
    built_ = true;
}

void ProductWeightPackDevice::pack_weights(const double* d_P,
                                           const DeviceProductGeom* d_geom,
                                           DeviceProduct* d_prods, int nprod,
                                           double eps_drop) {
    ensure_built_();
    if (nprod <= 0 || d_P == nullptr || d_geom == nullptr || d_prods == nullptr)
        return;
    const int blocks = (nprod + kBlock - 1) / kBlock;
    pack_weights_kernel<<<blocks, kBlock, 0, stream_>>>(
        d_P, d_geom, d_prims_, d_contribs_, d_prods, nprod, nb_, eps_drop);
    check_cuda(cudaGetLastError(), "pack_weights_kernel");
}

void ProductWeightPackDevice::apply_group_max_mag(DeviceProduct* d_prods,
                                                  const int* d_task_beg,
                                                  const int* d_task_end,
                                                  int ntask) {
    ensure_built_();
    if (ntask <= 0 || d_prods == nullptr || d_task_beg == nullptr
        || d_task_end == nullptr)
        return;
    group_max_mag_kernel<<<ntask, kGroupThreads, 0, stream_>>>(
        d_prods, d_task_beg, d_task_end);
    check_cuda(cudaGetLastError(), "group_max_mag_kernel");
}

void ProductWeightPackDevice::scatter_acc_(const DeviceProductGeom* d_geom,
                                           const double* d_acc, int nprod,
                                           double w_grid, bool zero_first) {
    ensure_built_();
    if (nprod <= 0)
        return;
    if (zero_first)
        check_cuda(cudaMemsetAsync(d_V_, 0, v_bytes_, stream_), "zero d_V");
    // Single-thread sequential twin of host scatter (see kernel comment).
    scatter_acc_kernel<<<1, 1, 0, stream_>>>(d_geom, d_prims_, d_contribs_,
                                             d_acc, nprod, nb_, w_grid, d_V_);
    check_cuda(cudaGetLastError(), "scatter_acc_kernel");
}

void ProductWeightPackDevice::scatter_acc(const DeviceProductGeom* d_geom,
                                          const double* d_acc, int nprod,
                                          double w_grid) {
    scatter_acc_(d_geom, d_acc, nprod, w_grid, /*zero_first=*/true);
}

void ProductWeightPackDevice::scatter_acc_add(const DeviceProductGeom* d_geom,
                                              const double* d_acc, int nprod,
                                              double w_grid) {
    scatter_acc_(d_geom, d_acc, nprod, w_grid, /*zero_first=*/false);
}

void ProductWeightPackDevice::download_V(double* V_host) const {
    ensure_built_();
    check_cuda(cudaMemcpyAsync(V_host, d_V_, v_bytes_, cudaMemcpyDeviceToHost,
                               stream_),
               "D2H V");
    check_cuda(cudaStreamSynchronize(stream_), "sync D2H V");
}

void ProductWeightPackDevice::frobenius(const double* d_P, const double* d_M,
                                        double* d_out) const {
    ensure_built_();
    check_cuda(cudaMemsetAsync(d_out, 0, sizeof(double), stream_),
               "zero contraction");
    if (!d_P || !d_M)
        return;
    const long n = static_cast<long>(nb_) * nb_;
    const int blocks = static_cast<int>((n + kBlock - 1) / kBlock);
    frobenius_kernel<<<blocks, kBlock, 0, stream_>>>(d_P, d_M, n, d_out);
    check_cuda(cudaGetLastError(), "frobenius_kernel");
}

void ProductWeightPackDevice::upload_matrix(const double* M_host,
                                            double* d_M) const {
    ensure_built_();
    check_cuda(cudaMemcpyAsync(d_M, M_host,
                               static_cast<size_t>(nb_) * nb_ * sizeof(double),
                               cudaMemcpyHostToDevice, stream_),
               "H2D matrix");
}

void ProductWeightPackDevice::destroy() {
    d_prims_ = nullptr;
    d_contribs_ = nullptr;
    if (d_V_) {
        cudaFree(d_V_);
        d_V_ = nullptr;
    }
    stream_ = nullptr;
    nb_ = 0;
    v_bytes_ = 0;
    built_ = false;
}

void ProductWeightPackDevice::ensure_built_() const {
    if (!built_)
        throw std::runtime_error("ProductWeightPackDevice: build() not called");
}

} // namespace internal
} // namespace gpw
} // namespace cuda
} // namespace ATV
