#include "atomiverse/cpu/scf/internal/becke_grid.h"
#include "atomiverse/cpu/scf/xc_grid_engine.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/lsda_grid.cuh"
#include "atomiverse/cuda/xc/xc_lsda.cuh"
#include <atomiverse/cuda/device/compat/cub/block/block_reduce.cuh>
#include <atomiverse/cuda/device/compat/cub/device/device_reduce.cuh>
#include <atomiverse/cuda/device/compat/cub/device/device_scan.cuh>
#include <atomiverse/cuda/device/compat/cuda/functional.h>
#include <climits>
#include <map>

namespace ATV::cuda::scf::internal {
namespace {
using cpu::scf::GridLevel;
using cpu::scf::GridPoint;
using cpu::scf::XCGridBasis;
using cpu::scf::internal::BeckeGrid;
constexpr int B = XCGridBasis::kBlockSize;
struct Parent {
    int atom, point;
};
struct Pair {
    int a, b;
    double inverse, adjustment;
};

__global__ void partition(GridPoint* raw, const GridPoint* templates,
                          const Parent* parent, const Pair* pairs, int np,
                          const double* xyz, int na, int count, double* dist,
                          double* product, int* keep) {
    int i = blockIdx.x * B + threadIdx.x;
    if (i >= count)
        return;
    auto p = templates[parent[i].point];
    int a = parent[i].atom;
    p.parent_atom = a;
    p.x += xyz[3 * a];
    p.y += xyz[3 * a + 1];
    p.z += xyz[3 * a + 2];
    for (int j = 0; j < na; ++j) {
        double x = p.x - xyz[3 * j], y = p.y - xyz[3 * j + 1],
               z = p.z - xyz[3 * j + 2];
        dist[j * count + i] = sqrt(x * x + y * y + z * z);
        product[j * count + i] = 1.;
    }
    for (int k = 0; k < np; ++k) {
        auto pair = pairs[k];
        int u = pair.a * count + i, v = pair.b * count + i;
        double m = (dist[u] - dist[v]) * pair.inverse;
        m += pair.adjustment * (1 - m * m);
        for (int r = 0; r < 3; ++r)
            m = (3 - m * m) * m * 0.5;
        product[u] *= 0.5 - 0.5 * m;
        product[v] *= 0.5 + 0.5 * m;
    }
    double sum = 0;
    for (int j = 0; j < na; ++j)
        sum += product[j * count + i];
    p.weight = (p.volume * product[a * count + i]) * (1. / sum);
    raw[i] = p;
    keep[i] = fabs(p.weight) > 1e-30;
}

__global__ void filter_points(const GridPoint* raw, const int* prefix,
                              int count, GridPoint* points) {
    int i = blockIdx.x * B + threadIdx.x;
    if (i < count && prefix[i + 1] != prefix[i])
        points[prefix[i]] = raw[i];
}

__global__ void evaluate(SCFWorkspace w, const GridPoint* points, int count,
                         double* values, double* weights, int* active) {
    int col = blockIdx.x, ao = col % w.n, i = col / w.n * B + threadIdx.x;
    double value = 0;
    if (i < count) {
        auto p = points[i];
        if (ao == 0)
            weights[i] = p.weight;
        int s = w.d_ao_shell[ao];
        auto center = w.d_shell_center + 3 * s;
        double r[] = {p.x - center[0], p.y - center[1], p.z - center[2]};
        double rr = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
        for (int k = s * w.n_prim; k < (s + 1) * w.n_prim; ++k)
            value += w.d_shell_coeff[k] * exp(-w.d_shell_alpha[k] * rr);
        if (w.d_shell_L[s])
            value *= r[w.d_ao_cart[ao]];
    }
    values[col * B + threadIdx.x] = value;
    using Reduce = cub::BlockReduce<double, B>;
    __shared__ typename Reduce::TempStorage tmp;
    double largest = Reduce(tmp).Reduce(fabs(value), ::cuda::maximum<>{});
    if (threadIdx.x == 0)
        active[col] = largest > XCGridBasis::kAoCutoff;
}

// Prefix differences give the local rank. Pad each block to n columns so
// that both GEMMs have fixed strides, including empty and final tiles.
__global__ void compact(int n, const int* prefix, const double* values,
                        double* phi, int* index, int* inverse) {
    int col = blockIdx.x, base = col / n * n;
    bool keep = prefix[col + 1] != prefix[col];
    int local = prefix[col] - prefix[base];
    if (threadIdx.x == 0)
        inverse[col] = keep ? local : -1;
    if (!keep)
        return;
    if (threadIdx.x == 0)
        index[base + local] = col % n;
    phi[(base + local) * B + threadIdx.x] = values[col * B + threadIdx.x];
}
__global__ void gather(int n, const int* index, const double* density,
                       double* blocks) {
    int base = blockIdx.x * n;
    for (int i = threadIdx.x; i < n * n; i += blockDim.x) {
        int a = index[base + i % n], b = index[base + i / n];
        blocks[base * n + i] = (a < 0 || b < 0) ? 0 : density[a + n * b];
    }
}
__global__ void density_rows(int n, const double* phi, const double* product,
                             double* rho) {
    int start = blockIdx.x * n * B + threadIdx.x;
    double sum = 0;
    for (int j = 0; j < n; ++j)
        sum += phi[start + B * j] * product[start + B * j];
    rho[blockIdx.x * B + threadIdx.x] = sum;
}
__global__ void weight_rows(int n, const double* weight, double* rho,
                            double* eps, const double* v, const double* phi,
                            double* product) {
    int i = blockIdx.x * B + threadIdx.x;
    rho[i] *= weight[i];
    eps[i] *= rho[i];
    for (int j = 0; j < n; ++j) {
        int k = (blockIdx.x * n + j) * B + threadIdx.x;
        product[k] = (weight[i] * v[i]) * phi[k];
    }
}
__global__ void assemble(int n, int count, const int* inverse,
                         const double* blocks, double* potential) {
    int i = blockIdx.x, a = i % n, b = i / n;
    if (a > b)
        return;
    double sum = 0;
    for (int k = threadIdx.x; k < count; k += B) {
        int u = inverse[k * n + a], v = inverse[k * n + b];
        if (u >= 0 && v >= 0)
            sum += blocks[(k * n + v) * n + u];
    }
    using Reduce = cub::BlockReduce<double, B>;
    __shared__ typename Reduce::TempStorage tmp;
    double total = Reduce(tmp).Sum(sum);
    if (threadIdx.x == 0)
        potential[i] = potential[a * n + b] = total;
}
} // namespace

void LsdaGrid::build(const cpu::scf::native::Atom* atoms,
                     const SCFWorkspace& ws, cudaStream_t stream) {
    n_ = ws.n;
    BeckeGrid grid(atoms, ws.natm, GridLevel::MatchPySCF);
    std::vector<Pair> pairs;
    for (auto& p : grid.pairs())
        pairs.push_back({p.a, p.b, p.inverse, p.adjustment});
    std::map<int, std::pair<int, int>> ranges;
    std::vector<GridPoint> templates;
    std::vector<Parent> parents;
    for (int a = 0; a < ws.natm; ++a) {
        int z = atoms[a].Z;
        if (!ranges.count(z)) {
            cpu::scf::native::Atom origin{z, {}};
            auto t = BeckeGrid(&origin, 1, GridLevel::MatchPySCF).raw_points();
            ranges[z] = {templates.size(), t.size()};
            templates.insert(templates.end(), t.begin(), t.end());
        }
        auto [start, size] = ranges.at(z);
        for (int j = 0; j < size; ++j)
            parents.push_back({a, start + j});
    }
    if (parents.empty() || parents.size() + B > INT_MAX / n_)
        throw std::overflow_error("RKS grid index range");
    int count = parents.size();
    thrust::device_vector<Pair> dp(pairs);
    thrust::device_vector<GridPoint> dt(templates), points(count);
    thrust::device_vector<Parent> da(parents);
    thrust::device_vector<double> dist(count * ws.natm), prod(dist.size());
    raw_.resize(count);
    thrust::device_vector<int> flags(count + 1), prefix(count + 1);
    partition<<<(count + B - 1) / B, B, 0, stream>>>(
        raw_.data().get(), dt.data().get(), da.data().get(), dp.data().get(),
        pairs.size(), ws.d_atom_pos, ws.natm, count, dist.data().get(),
        prod.data().get(), flags.data().get());
    auto scan = [&](int length) {
        size_t bytes = 0;
        ATV_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
            nullptr, bytes, flags.data().get(), prefix.data().get(), length + 1,
            stream));
        scratch_.resize(bytes);
        ATV_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
            scratch_.data().get(), bytes, flags.data().get(),
            prefix.data().get(), length + 1, stream));
    };
    scan(count);
    filter_points<<<(count + B - 1) / B, B, 0, stream>>>(
        raw_.data().get(), prefix.data().get(), count, points.data().get());
    int kept;
    ATV_CUDA_CHECK(cudaMemcpyAsync(&kept, prefix.data().get() + count,
                                   sizeof(int), cudaMemcpyDeviceToHost,
                                   stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (!kept)
        throw std::runtime_error("Empty RKS quadrature");
    blocks_ = (kept + B - 1) / B;
    int columns = blocks_ * n_, rows = blocks_ * B;
    if (columns > INT_MAX / n_)
        throw std::overflow_error("RKS block matrix index range");
    flags.resize(columns + 1);
    prefix.resize(columns + 1);
    weight_.resize(rows);
    rho_.resize(rows);
    eps_.resize(rows);
    v_.resize(rows);
    phi_.resize(columns * B);
    product_.resize(columns * B);
    matrices_.resize(columns * n_);
    index_.assign(columns, -1);
    inverse_.resize(columns);
    evaluate<<<columns, B, 0, stream>>>(
        ws, points.data().get(), kept, product_.data().get(),
        weight_.data().get(), flags.data().get());
    scan(columns);
    compact<<<columns, B, 0, stream>>>(
        n_, prefix.data().get(), product_.data().get(), phi_.data().get(),
        index_.data().get(), inverse_.data().get());
    size_t bytes = 0;
    ATV_CUDA_CHECK(cub::DeviceReduce::Sum(nullptr, bytes, rho_.data().get(),
                                          v_.data().get(), rows, stream));
    scratch_.resize(bytes);
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void LsdaGrid::integrate(const double* density, double* potential,
                         double* totals, cublasHandle_t blas,
                         cudaStream_t stream) {
    int n = n_, rows = blocks_ * B;
    double one = 1, zero = 0;
    auto phi = phi_.data().get(), product = product_.data().get(),
         mat = matrices_.data().get();
    auto rho = rho_.data().get(), eps = eps_.data().get(), v = v_.data().get();
    gather<<<blocks_, B, 0, stream>>>(n, index_.data().get(), density, mat);
    if (cublasDgemmStridedBatched(blas, CUBLAS_OP_N, CUBLAS_OP_N, B, n, n, &one,
                                  phi, B, B * n, mat, n, n * n, &zero, product,
                                  B, B * n, blocks_)
        != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("RKS density GEMM");
    density_rows<<<blocks_, B, 0, stream>>>(n, phi, product, rho);
    xc::xc_lsda_grid(rho, v, eps, rows, stream);
    weight_rows<<<blocks_, B, 0, stream>>>(n, weight_.data().get(), rho, eps, v,
                                           phi, product);
    size_t bytes = scratch_.size();
    ATV_CUDA_CHECK(cub::DeviceReduce::Sum(scratch_.data().get(), bytes, rho,
                                          totals, rows, stream));
    ATV_CUDA_CHECK(cub::DeviceReduce::Sum(scratch_.data().get(), bytes, eps,
                                          totals + 1, rows, stream));
    if (cublasDgemmStridedBatched(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, B, &one,
                                  phi, B, B * n, product, B, B * n, &zero, mat,
                                  n, n * n, blocks_)
        != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("RKS potential GEMM");
    assemble<<<n * n, B, 0, stream>>>(n, blocks_, inverse_.data().get(), mat,
                                      potential);
    ATV_CUDA_CHECK(cudaGetLastError());
}
} // namespace ATV::cuda::scf::internal
