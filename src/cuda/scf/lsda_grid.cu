#include "atomiverse/cpu/scf/internal/becke_grid.h"
#include "atomiverse/cpu/scf/xc_grid_engine.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/lsda_grid.cuh"
#include "atomiverse/cuda/xc/xc_lsda.cuh"
#include "atomiverse/cuda/xc/xc_pbe.cuh"
#include <array>
#include <atomiverse/cuda/device/compat/cub/block/block_reduce.cuh>
#include <atomiverse/cuda/device/compat/cub/device/device_reduce.cuh>
#include <atomiverse/cuda/device/compat/cub/device/device_scan.cuh>
#include <atomiverse/cuda/device/compat/cuda/functional.h>
#include <climits>

namespace ATV::cuda::scf::internal {
namespace {
using cpu::scf::GridLevel;
using cpu::scf::GridPoint;
using cpu::scf::XCGridBasis;
using cpu::scf::internal::BeckeGrid;
constexpr int B = XCGridBasis::kBlockSize;
struct Parent {
    int start, point;
};
__global__ void partition(GridPoint* raw, const GridPoint* templates,
                          const Parent* parent, const BeckeGrid::Pair* pairs,
                          int np, const double* xyz, int na, int count,
                          double* dist, double* product, int* keep) {
    int i = blockIdx.x * B + threadIdx.x;
    if (i >= count)
        return;
    int a = 0, end = na;
    while (a + 1 < end) {
        int mid = (a + end) / 2;
        if (parent[mid].start <= i)
            a = mid;
        else
            end = mid;
    }
    auto p = templates[parent[a].point + i - parent[a].start];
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
        const auto& pair = pairs[k];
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
                              int count, GridPoint* points, int na,
                              const double* products, double* fractions) {
    int i = blockIdx.x * B + threadIdx.x;
    if (i < count && prefix[i + 1] != prefix[i]) {
        int j = prefix[i];
        points[j] = raw[i];
        if (fractions) {
            double sum = 0;
            for (int a = 0; a < na; ++a)
                sum += products[a * count + i];
            for (int a = 0; a < na; ++a)
                fractions[j * na + a] = products[a * count + i] / sum;
        }
    }
}

__global__ void evaluate(SCFWorkspace w, const GridPoint* points, int count,
                         double* values, double* weights, int* active,
                         int stride) {
    int col = blockIdx.x, ao = col % w.n, i = col / w.n * B + threadIdx.x;
    double value = 0, grad[3] = {};
    if (i < count) {
        auto p = points[i];
        if (ao == 0)
            weights[i] = p.weight;
        int s = w.d_ao_shell[ao];
        auto center = w.d_shell_center + 3 * s;
        double r[] = {p.x - center[0], p.y - center[1], p.z - center[2]};
        double rr = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
        double radial = 0;
        for (int k = s * w.n_prim; k < (s + 1) * w.n_prim; ++k) {
            double t = w.d_shell_coeff[k] * exp(-w.d_shell_alpha[k] * rr);
            value += t;
            radial -= 2 * w.d_shell_alpha[k] * t;
        }
        int axis = w.d_shell_L[s] ? w.d_ao_cart[ao] : -1;
        double poly = axis < 0 ? 1 : r[axis];
        if (stride)
            for (int d = 0; d < 3; ++d)
                grad[d] = poly * radial * r[d] + (axis == d ? value : 0);
        value *= poly;
    }
    int k = col * B + threadIdx.x;
    values[k] = value;
    double bound = fabs(value);
    if (stride)
        for (int d = 0; d < 3; ++d) {
            values[k + (d + 1) * stride] = grad[d];
            bound = fmax(bound, fabs(grad[d]));
        }
    using Reduce = cub::BlockReduce<double, B>;
    __shared__ typename Reduce::TempStorage tmp;
    double largest = Reduce(tmp).Reduce(bound, ::cuda::maximum<>{});
    if (threadIdx.x == 0)
        active[col] = largest > XCGridBasis::kAoCutoff;
}

// Prefix differences give the local rank. Pad each block to n columns so
// that both GEMMs have fixed strides, including empty and final tiles.
__global__ void compact(int n, const int* prefix, const double* values,
                        double* phi, int* index, int* inverse, int channels) {
    int col = blockIdx.x, base = col / n * n;
    bool keep = prefix[col + 1] != prefix[col];
    int local = prefix[col] - prefix[base];
    if (threadIdx.x == 0)
        inverse[col] = keep ? local : -1;
    if (!keep)
        return;
    if (threadIdx.x == 0)
        index[base + local] = col % n;
    for (int d = 0; d < channels; ++d) {
        int offset = d * gridDim.x * B + threadIdx.x;
        phi[(base + local) * B + offset] = values[col * B + offset];
    }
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
                             double* rho, double* flux) {
    int start = blockIdx.x * n * B + threadIdx.x;
    double sum = 0;
    for (int j = 0; j < n; ++j)
        sum += phi[start + B * j] * product[start + B * j];
    int i = blockIdx.x * B + threadIdx.x, rows = gridDim.x * B;
    rho[i] = sum;
    if (flux)
        for (int d = 0; d < 3; ++d) {
            double g = 0;
            for (int j = 0; j < n; ++j)
                g += phi[start + B * j + (d + 1) * rows * n]
                     * product[start + B * j];
            flux[d * rows + i] = 2 * g;
        }
}
__global__ void weight_rows(int n, const double* weight, double* rho,
                            double* eps, const double* v, const double* phi,
                            double* product, const double* flux) {
    int i = blockIdx.x * B + threadIdx.x;
    rho[i] *= weight[i];
    eps[i] *= rho[i];
    for (int j = 0; j < n; ++j) {
        int k = (blockIdx.x * n + j) * B + threadIdx.x;
        double t = v[i] * phi[k];
        int rows = gridDim.x * B;
        if (flux)
            for (int d = 0; d < 3; ++d)
                t += 2 * flux[d * rows + i] * phi[k + (d + 1) * rows * n];
        product[k] = weight[i] * t;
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
            sum +=
                0.5
                * (blocks[(k * n + v) * n + u] + blocks[(k * n + u) * n + v]);
    }
    using Reduce = cub::BlockReduce<double, B>;
    __shared__ typename Reduce::TempStorage tmp;
    double total = Reduce(tmp).Sum(sum);
    if (threadIdx.x == 0)
        potential[i] = potential[a * n + b] = total;
}
} // namespace

void LsdaGrid::build(const cpu::scf::native::Atom* atoms,
                     const SCFWorkspace& ws, cudaStream_t stream, bool pbe) {
    pbe_ = pbe;
    int channels = pbe ? 4 : 1;
    n_ = ws.n;
    BeckeGrid grid(atoms, ws.natm, GridLevel::MatchPySCF);
    const auto atomic = grid.atomic_templates();
    std::array<int, atomic.size()> offsets{};
    std::vector<GridPoint> templates;
    for (size_t z = 0; z < atomic.size(); ++z) {
        offsets[z] = templates.size();
        templates.insert(templates.end(), atomic[z].begin(), atomic[z].end());
    }
    std::vector<Parent> parents;
    size_t total = 0;
    for (int a = 0; a < ws.natm; ++a) {
        int z = atoms[a].Z;
        parents.push_back({static_cast<int>(total), offsets[z]});
        total += atomic[z].size();
        if (total > INT_MAX / ws.natm)
            throw std::overflow_error("RKS partition index range");
    }
    if (!total || total + B > INT_MAX / n_)
        throw std::overflow_error("RKS grid index range");
    int count = total;
    thrust::device_vector<BeckeGrid::Pair> dp(grid.pairs());
    thrust::device_vector<GridPoint> dt(templates), raw(count), points(count);
    thrust::device_vector<Parent> da(parents);
    thrust::device_vector<double> dist(count * ws.natm), prod(dist.size());
    thrust::device_vector<int> flags(count + 1), prefix(count + 1);
    partition<<<(count + B - 1) / B, B, 0, stream>>>(
        raw.data().get(), dt.data().get(), da.data().get(), dp.data().get(),
        dp.size(), ws.d_atom_pos, ws.natm, count, dist.data().get(),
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
    if (pbe)
        fractions_.resize(prod.size());
    filter_points<<<(count + B - 1) / B, B, 0, stream>>>(
        raw.data().get(), prefix.data().get(), count, points.data().get(),
        ws.natm, prod.data().get(), fractions_.data().get());
    int kept;
    ATV_CUDA_CHECK(cudaMemcpyAsync(&kept, prefix.data().get() + count,
                                   sizeof(int), cudaMemcpyDeviceToHost,
                                   stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (!kept)
        throw std::runtime_error("Empty RKS quadrature");
    blocks_ = (kept + B - 1) / B;
    int columns = blocks_ * n_, rows = blocks_ * B;
    if (columns > INT_MAX / n_ || rows > INT_MAX / n_ / channels)
        throw std::overflow_error("RKS block matrix index range");
    flags.resize(columns + 1);
    prefix.resize(columns + 1);
    weight_.resize(rows);
    rho_.resize(rows);
    eps_.resize(rows);
    v_.resize(rows);
    phi_.resize(columns * B * channels);
    if (pbe) {
        flux_.resize(3 * rows);
        weighted_.resize(columns * B);
    }
    product_.resize(columns * B * channels);
    matrices_.resize(columns * n_);
    index_.assign(columns, -1);
    inverse_.resize(columns);
    evaluate<<<columns, B, 0, stream>>>(
        ws, points.data().get(), kept, product_.data().get(),
        weight_.data().get(), flags.data().get(), pbe ? columns * B : 0);
    scan(columns);
    compact<<<columns, B, 0, stream>>>(
        n_, prefix.data().get(), product_.data().get(), phi_.data().get(),
        index_.data().get(), inverse_.data().get(), channels);
    if (pbe) {
        points_.swap(points);
        pairs_.swap(dp);
        kept_ = kept;
    }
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
    auto flux = flux_.data().get();
    density_rows<<<blocks_, B, 0, stream>>>(n, phi, product, rho, flux);
    if (pbe_)
        xc::xc_pbe_grid(cpu::xc::XCType::PBE, rho, flux, flux + rows,
                        flux + 2 * rows, v, eps, rows, stream);
    else
        xc::xc_lsda_grid(rho, v, eps, rows, stream);
    auto weighted = pbe_ ? weighted_.data().get() : product;
    weight_rows<<<blocks_, B, 0, stream>>>(n, weight_.data().get(), rho, eps, v,
                                           phi, weighted, flux);
    size_t bytes = scratch_.size();
    ATV_CUDA_CHECK(cub::DeviceReduce::Sum(scratch_.data().get(), bytes, rho,
                                          totals, rows, stream));
    ATV_CUDA_CHECK(cub::DeviceReduce::Sum(scratch_.data().get(), bytes, eps,
                                          totals + 1, rows, stream));
    if (cublasDgemmStridedBatched(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, B, &one,
                                  phi, B, B * n, weighted, B, B * n, &zero, mat,
                                  n, n * n, blocks_)
        != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("RKS potential GEMM");
    assemble<<<n * n, B, 0, stream>>>(n, blocks_, inverse_.data().get(), mat,
                                      potential);
    ATV_CUDA_CHECK(cudaGetLastError());
}
namespace {
// Differentiate both factors of rho and grad rho. Translating the parent
// moves the quadrature point in the opposite sense to moving the AO centre.
__global__ void ao_response(SCFWorkspace w, const GridPoint* points, int kept,
                            const int* index, const double* phi,
                            const double* product, const double* v,
                            const double* flux) {
    int col = blockIdx.x, i = col / w.n * B + threadIdx.x, ao = index[col];
    if (i >= kept || ao < 0)
        return;
    auto p = points[i];
    int s = w.d_ao_shell[ao], a = w.d_shell_atom[s];
    if (a == p.parent_atom)
        return;
    auto center = w.d_shell_center + 3 * s;
    double r[] = {p.x - center[0], p.y - center[1], p.z - center[2]};
    double rr = r[0] * r[0] + r[1] * r[1] + r[2] * r[2], first = 0, second = 0;
    for (int k = s * w.n_prim; k < (s + 1) * w.n_prim; ++k) {
        double alpha = w.d_shell_alpha[k],
               t = -2 * alpha * w.d_shell_coeff[k] * exp(-alpha * rr);
        first += t;
        second -= 2 * alpha * t;
    }
    int axis = w.d_shell_L[s] ? w.d_ao_cart[ao] : -1;
    double poly = axis < 0 ? 1 : r[axis];
    int stride = gridDim.x * B, rows = stride / w.n, k = col * B + threadIdx.x;
    for (int d = 0; d < 3; ++d) {
        double g = phi[k + (1 + d) * stride], t = v[i] * g * product[k];
        for (int e = 0; e < 3; ++e) {
            double h =
                poly * (second * r[d] * r[e] + (d == e ? first : 0))
                + first * ((axis == d ? r[e] : 0) + (axis == e ? r[d] : 0));
            t += flux[e * rows + i]
                 * (h * product[k] + g * product[k + (1 + e) * stride]);
        }
        double x = 2 * p.weight * t;
        atomicAdd(w.d_gradient + d * w.natm + a, -x);
        atomicAdd(w.d_gradient + d * w.natm + p.parent_atom, x);
    }
}
__device__ double response_inverse(double x) {
    return fabs(x) > 1e-14 ? 1 / x : 0;
}
// d log(w_parent) = d log(q_parent) - sum_a fraction_a d log(q_a).
__global__ void partition_response(SCFWorkspace w, const GridPoint* points,
                                   int kept, const BeckeGrid::Pair* pairs,
                                   const double* fractions,
                                   const double* energy) {
    int i = blockIdx.x * B + threadIdx.x;
    if (i >= kept || energy[i] == 0)
        return;
    auto pair = pairs[blockIdx.y];
    auto p = points[i];
    int a = pair.a, b = pair.b, c = p.parent_atom;
    auto A = w.d_atom_pos + 3 * a, Bpos = w.d_atom_pos + 3 * b;
    double r[] = {p.x, p.y, p.z}, ra = 0, rb = 0;
    for (int d = 0; d < 3; ++d) {
        ra += (r[d] - A[d]) * (r[d] - A[d]);
        rb += (r[d] - Bpos[d]) * (r[d] - Bpos[d]);
    }
    ra = sqrt(ra);
    rb = sqrt(rb);
    double g = (ra - rb) * pair.inverse, m = g + pair.adjustment * (1 - g * g),
           t = 0.5 * (1 - 2 * pair.adjustment * g);
    for (int l = 0; l < 3; ++l) {
        t *= 1.5 * (1 - m * m);
        m = (3 - m * m) * m * 0.5;
    }
    double scale = energy[i] * t * pair.inverse
                   * ((fractions[i * w.natm + a] - (a == c))
                          * response_inverse(0.5 - 0.5 * m)
                      + ((b == c) - fractions[i * w.natm + b])
                            * response_inverse(0.5 + 0.5 * m));
    if (!scale)
        return;
    for (int d = 0; d < 3; ++d) {
        double length = g * (A[d] - Bpos[d]) * pair.inverse;
        double da = scale * ((A[d] - r[d]) * response_inverse(ra) - length);
        double db = scale * ((Bpos[d] - r[d]) * response_inverse(rb) - length);
        auto out = w.d_gradient + d * w.natm;
        if (a != c) {
            atomicAdd(out + a, da);
            atomicAdd(out + c, -da);
        }
        if (b != c) {
            atomicAdd(out + b, -db);
            atomicAdd(out + c, db);
        }
    }
}
} // namespace
void LsdaGrid::gradient(const SCFWorkspace& w, cublasHandle_t blas,
                        cudaStream_t stream) {
    int n = n_, stride = blocks_ * B * n;
    auto mat = matrices_.data().get(), phi = phi_.data().get(),
         product = product_.data().get();
    gather<<<blocks_, B, 0, stream>>>(n, index_.data().get(), w.P, mat);
    double one = 1, zero = 0;
    for (int d = 1; d <= 3; ++d)
        if (cublasDgemmStridedBatched(blas, CUBLAS_OP_N, CUBLAS_OP_N, B, n, n,
                                      &one, phi + d * stride, B, B * n, mat, n,
                                      n * n, &zero, product + d * stride, B,
                                      B * n, blocks_)
            != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("RKS derivative GEMM");
    ao_response<<<blocks_ * n, B, 0, stream>>>(
        w, points_.data().get(), kept_, index_.data().get(), phi, product,
        v_.data().get(), flux_.data().get());
    if (!pairs_.empty())
        partition_response<<<dim3(blocks_, pairs_.size()), B, 0, stream>>>(
            w, points_.data().get(), kept_, pairs_.data().get(),
            fractions_.data().get(), eps_.data().get());
    ATV_CUDA_CHECK(cudaGetLastError());
}
} // namespace ATV::cuda::scf::internal
