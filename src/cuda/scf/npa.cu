#include "atomiverse/cpu/scf/internal/cartesian_shell_pack.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/npa_device.cuh"
#include "atomiverse/cuda/scf/internal/uhf_scf_cycle.cuh"
#include "atomiverse/cuda/scf/npa.cuh"
#include "atomiverse/cuda/scf/rhf.cuh"
#include "atomiverse/cuda/scf/uhf.cuh"
#include <algorithm>
#include <atomiverse/cuda/device/compat/cub/block/block_reduce.cuh>
#include <atomiverse/cuda/device/compat/cub/device/device_reduce.cuh>
#include <numeric>

namespace ATV::cuda::scf {
namespace internal {
struct NpaBlock {
    int start, weight, d, core, minimal;
};
namespace {
using Basis = cpu::scf::internal::NpaBasis;
constexpr int threads = 128;
using Sum = cub::BlockReduce<double, threads>;

void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("NPA cuBLAS error " + std::to_string(status));
}
void check(cusolverStatus_t status) {
    if (status != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("NPA cuSOLVER error "
                                 + std::to_string(status));
}

// Each CTA contracts the magnetic components of one (atom,l) group.
__global__ void gather(const NpaBlock* blocks, const int* rows,
                       const double* weights, int n, int r,
                       const double* overlap, const double* density,
                       double* metric, double* p) {
    const int b = blockIdx.x;
    const auto g = blocks[b];
    for (int ij = threadIdx.x; ij < r * r; ij += blockDim.x) {
        double s = 0, q = 0;
        for (int m = 0; m < g.d; ++m)
            for (int k = 0; k < g.d; ++k) {
                const double w = weights[g.weight + m * g.d + k];
                const int a = rows[g.start + ij % r * g.d + m],
                          c = rows[g.start + ij / r * g.d + k];
                s += w * overlap[a + n * c];
                q += w * density[a + n * c];
            }
        metric[b * r * r + ij] = s;
        p[b * r * r + ij] = q;
    }
}

// Scale the eigenvectors of Sbar to whiten the radial problem, or
// retain an unscaled copy for the symmetric Gram inverse square root.
__global__ void scale(const double* u, double* scaled, const double* eigen,
                      int r, int elements, const int* info, int* error,
                      bool gram) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elements)
        return;
    if (i % (r * r) == 0 && (info[i / (r * r)] || (gram && info[1])))
        atomicOr(error, 1);
    const double e = eigen[i / r];
    if (!(e > (gram ? Basis::rank_cutoff : 0.0)) || !isfinite(e))
        atomicOr(error, 2);
    scaled[i] = u[i] / sqrt(e);
}

__global__ void scatter(const NpaBlock* blocks, const int* indices, int n,
                        int r, const double* v, const double* occ,
                        const int* info, double* x, int* error) {
    const int b = blockIdx.x;
    const auto g = blocks[b];
    if (info[b])
        atomicOr(error, 1);
    for (int t = threadIdx.x; t < r * r * g.d; t += blockDim.x) {
        const int m = t % g.d, i = t / g.d % r, j = t / g.d / r;
        const int k = r - 1 - j;
        const double e = occ[b * r + k];
        if (!isfinite(e)
            || (j > 0 && (j == g.core || j == g.minimal)
                && occ[b * r + k + 1] - e <= Basis::occupation_tolerance))
            atomicOr(error, 4);
        const double w = j >= g.core && j < g.minimal ? e : 1.;
        const int row = indices[g.start + i * g.d + m],
                  col = indices[n + g.start + j * g.d + m];
        x[row + n * col] = w * v[b * r * r + i + r * k];
    }
}

__global__ void squared_residual(double* gram, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * n) {
        const double e = gram[i] - double(i % n == i / n);
        gram[i] = e * e;
    }
}

constexpr int occupied_tile = 32;
__global__ void populations(const int* offsets, const int* columns,
                            const double* a, const double* b, int n, int na,
                            int nb, double* out, const int* error,
                            const double* norm_squared) {
    __shared__ Sum::TempStorage storage;
    const int atom = blockIdx.x, spin = blockIdx.y;
    const int start = offsets[atom], count = offsets[atom + 1] - start;
    const int first = blockIdx.z * occupied_tile;
    const int occupied = spin ? nb : na;
    const int width = min(occupied_tile, occupied - first);
    double value = 0;
    for (int i = threadIdx.x; i < count * width; i += blockDim.x) {
        const double y =
            (spin ? b
                  : a)[columns[start + i % count] + n * (first + i / count)];
        value += y * y;
    }
    const double total = Sum(storage).Sum(value);
    if (threadIdx.x == 0) {
        if (gridDim.z == 1)
            out[atom * gridDim.y + spin] = total;
        else if (width > 0)
            atomicAdd(out + atom * gridDim.y + spin, total);
        if (!atom && !spin && !blockIdx.z) {
            constexpr double tol = Basis::orthogonality_tolerance;
            out[gridDim.y * gridDim.x] =
                *error | (*norm_squared < tol * tol ? 0 : 8);
        }
    }
}
} // namespace

NpaDevice::~NpaDevice() {
    for (int i = 0; i < 3; ++i)
        gram_[i].destroy(ctx_, spaces_[i]);
    if (params_)
        cusolverDnDestroySyevjInfo(params_);
    if (solver_)
        cusolverDnDestroy(solver_);
    if (blas_)
        cublasDestroy(blas_);
    cudaFree(indices_);
    cudaFree(blocks_);
    cudaFree(weights_);
    cudaFree(info_);
    cudaFree(scratch_);
    cudaFree(work_);
    cudaFree(output_);
    if (host_)
        cudaFreeHost(host_);
}

void NpaDevice::build(cpu::scf::BasisSet basis, const std::vector<int>& species,
                      int n) {
    Basis layout;
    layout.species = species;
    layout.spherical = cpu::scf::angular_convention(basis)
                       == cpu::scf::basis_data::AngularConvention::Spherical;
    Basis::GroupIndex index(species.size());
    cpu::scf::internal::for_each_contracted_shell(
        basis, species.data(), species.size(), [&](int atom, const auto& sh) {
            const int l = sh.l;
            auto& g = layout.group(index, atom, l);
            const int d = layout.spherical ? 2 * l + 1 : cpu::scf::n_cart_of(l);
            auto& rows = g.radial.emplace_back(d);
            std::iota(rows.begin(), rows.end(), layout.dimension);
            layout.dimension += d;
        });
    if (layout.dimension != n)
        throw std::invalid_argument("NPA: device basis dimension mismatch");
    build(layout);
}

void NpaDevice::build(const Basis& basis) {
    const int n = n_ = basis.dimension, nn = n * n;
    atoms_ = basis.species.size();
    auto stream = static_cast<cudaStream_t>(ctx_.stream);
    std::vector<NpaBlock> blocks;
    std::vector<double> weights;
    // Three n-element maps (AO rows, scatter targets, columns by atom),
    // then the atoms + 1 offsets into the third map.
    std::vector<int> indices(3 * n + atoms_ + 1);
    std::vector<std::vector<int>> owners(atoms_);
    std::vector<int> starts;
    int offset = 0;
    for (const auto& g : basis.groups) {
        starts.push_back(offset);
        for (const auto& row : g.radial)
            for (int a : row)
                indices[offset++] = a;
    }
    int col = 0;
    for (int space = 0; space < 3; ++space) {
        const int first = col;
        for (size_t i = 0; i < basis.groups.size(); ++i) {
            const auto& g = basis.groups[i];
            int pos = starts[i];
            for (int j = 0; j < int(g.radial.size()); ++j)
                for (size_t m = 0; m < g.radial[j].size(); ++m, ++pos)
                    if (g.space(j) == space) {
                        owners[g.atom].push_back(col);
                        indices[n + pos] = col++;
                    }
        }
        spaces_[space].n = col - first;
    }
    int end = 0;
    for (int i = 0; i < atoms_; ++i) {
        for (int j : owners[i])
            indices[2 * n + end++] = j;
        indices[3 * n + i + 1] = end;
    }
    std::vector<int> order(starts.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return basis.groups[a].radial.size() < basis.groups[b].radial.size();
    });
    for (int i : order) {
        const auto& g = basis.groups[i];
        const int r = g.radial.size(), d = g.radial.front().size();
        if (batches_.empty() || batches_.back().order != r)
            batches_.push_back({int(blocks.size()), 0, r});
        ++batches_.back().count;
        blocks.push_back(
            {starts[i], int(weights.size()), d, g.core, g.minimal});
        const auto& w = Basis::angular_weights(g.l);
        for (int m = 0; m < d; ++m)
            for (int k = 0; k < d; ++k)
                weights.push_back((basis.spherical ? double(m == k) : w(m, k))
                                  / (2 * g.l + 1));
    }
    auto upload = [&](auto*& dst, const auto& src) {
        const auto bytes = src.size() * sizeof(*dst);
        ATV_CUDA_CHECK(device_malloc(&dst, bytes));
        ATV_CUDA_CHECK(cudaMemcpyAsync(dst, src.data(), bytes,
                                       cudaMemcpyHostToDevice, stream));
    };
    upload(indices_, indices);
    upload(weights_, weights);
    upload(blocks_, blocks);
    ATV_CUDA_CHECK(device_malloc(&scratch_, (9 * nn + n) * sizeof(double)));
    ATV_CUDA_CHECK(device_malloc(&info_, (n + 1) * sizeof(int)));
    ATV_CUDA_CHECK(device_malloc(&output_, (2 * atoms_ + 1) * sizeof(double)));
    ATV_CUDA_CHECK(cudaMallocHost(&host_, (2 * atoms_ + 1) * sizeof(double)));
    check(cublasCreate(&blas_));
    check(cublasSetStream(blas_, stream));
    check(cusolverDnCreate(&solver_));
    check(cusolverDnSetStream(solver_, stream));
    check(cusolverDnCreateSyevjInfo(&params_));
    check(cusolverDnXsyevjSetTolerance(params_, 1e-15));
    check(cusolverDnXsyevjSetMaxSweeps(params_, 100));
    check(cusolverDnXsyevjSetSortEig(params_, 1));
    for (auto [first, count, r] : batches_) {
        int size = 0;
        check(cusolverDnDsyevjBatched_bufferSize(
            solver_, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, r,
            scratch_, r, scratch_ + 9 * nn, &size, params_, count));
        work_size_ = std::max(size, work_size_);
    }
    // The radial solves and final Gram check share one stream and workspace.
    ATV_CUDA_CHECK(cub::DeviceReduce::Sum(nullptr, reduce_bytes_, scratch_,
                                          scratch_ + nn, nn, stream));
    ATV_CUDA_CHECK(device_malloc(
        &work_, std::max(reduce_bytes_, work_size_ * sizeof(double))));
    for (int i = 0; i < 3; ++i) {
        auto& ws = spaces_[i];
        if (!ws.n)
            continue;
        ws.H = scratch_ + 5 * nn;
        ws.C = scratch_ + 6 * nn;
        ws.eig = scratch_ + 9 * nn;
        if (ws.n > linalg::EigenSolver::library_limit)
            gram_blocks_[i] = linalg::EigenSolver::jacobi_blocks(ws.n);
        else
            gram_[i].build(ctx_, ws);
    }
}

void NpaDevice::evaluate(const SCFWorkspace& ws, const UhfBeta* beta) {
    const int n = n_, nn = n * n, na = ws.n_occ, nb = beta ? beta->n_occ : na;
    auto stream = static_cast<cudaStream_t>(ctx_.stream);
    double *alpha = scratch_, *down = beta ? alpha + nn : alpha,
           *x = alpha + 2 * nn, *q = x + nn, *s = q + nn, *p = s + nn,
           *u = p + nn, *tmp = u + nn, *v = tmp + nn, *eig = v + nn;
    int* error = info_ + n;
    ATV_CUDA_CHECK(cudaMemsetAsync(error, 0, sizeof(int), stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(x, 0, nn * sizeof(double), stream));
    constexpr double one = 1, zero = 0;
    constexpr auto N = CUBLAS_OP_N, T = CUBLAS_OP_T;
    // q holds SDS until radial scatter completes. Only the occupied
    // products must survive through the final NAO projections.
    auto occupied = [&](const double* c, int k, double* sf, double factor,
                        double add) {
        if (!k)
            return;
        check(cublasDgemm(blas_, N, N, n, k, n, &one, ws.S, n, c, n, &zero, sf,
                          n));
        check(cublasDgemm(blas_, N, T, n, n, k, &factor, sf, n, sf, n, &add, q,
                          n));
    };
    if (!na && !nb)
        ATV_CUDA_CHECK(cudaMemsetAsync(q, 0, nn * sizeof(double), stream));
    occupied(ws.C, na, alpha, beta ? 1 : 2, 0);
    if (beta)
        occupied(beta->C, nb, down, 1, na ? 1 : 0);
    for (auto [first, count, r] : batches_) {
        const auto* blocks = blocks_ + first;
        gather<<<count, threads, 0, stream>>>(blocks, indices_, weights_, n, r,
                                              ws.S, q, s, p);
        auto diagonalize = [&](double* a) {
            check(cusolverDnDsyevjBatched(
                solver_, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, r, a,
                r, eig, work_, work_size_, info_, params_, count));
        };
        auto product = [&](cublasOperation_t op, const double* a,
                           const double* b, double* c) {
            check(cublasDgemmStridedBatched(blas_, op, N, r, r, r, &one, a, r,
                                            r * r, b, r, r * r, &zero, c, r,
                                            r * r, count));
        };
        diagonalize(s);
        const int elements = count * r * r;
        scale<<<(elements + threads - 1) / threads, threads, 0, stream>>>(
            s, u, eig, r, elements, info_, error, false);
        product(N, p, u, tmp);
        product(T, u, tmp, p);
        diagonalize(p);
        product(N, u, p, v);
        scatter<<<count, threads, 0, stream>>>(blocks, indices_, n, r, v, eig,
                                               info_, x, error);
    }
    int first = 0;
    for (int i = 0; i < 3; ++i) {
        auto& space = spaces_[i];
        const int m = space.n;
        if (!m)
            continue;
        auto* a = x + first * n;
        check(cublasDgemm(blas_, N, N, n, m, n, &one, ws.S, n, a, n, &zero, s,
                          n));
        if (first) {
            constexpr double minus = -1.;
            check(cublasDgemm(blas_, T, N, first, m, n, &one, q, n, s, n, &zero,
                              p, first));
            check(cublasDgemm(blas_, N, N, n, m, first, &minus, q, n, p, first,
                              &one, a, n));
            check(cublasDgemm(blas_, N, N, n, m, n, &one, ws.S, n, a, n, &zero,
                              s, n));
        }
        check(cublasDgemm(blas_, T, N, m, m, n, &one, a, n, s, n, &zero, p, m));
        const int* status = info_;
        if (gram_blocks_[i]) {
            // tmp and v are both dead until scaling starts.
            linalg::EigenSolver::launch_jacobi(m, space.H, space.C, space.eig,
                                               stream, gram_blocks_[i], tmp,
                                               info_, false);
        } else {
            status = gram_[i].enqueue(ctx_, space);
        }
        scale<<<(m * m + threads - 1) / threads, threads, 0, stream>>>(
            u, tmp, eig, m, m * m, status, error, true);
        check(
            cublasDgemm(blas_, N, T, m, m, m, &one, tmp, m, u, m, &zero, v, m));
        check(cublasDgemm(blas_, N, N, n, m, m, &one, a, n, v, m, &zero,
                          q + first * n, n));
        first += m;
    }
    check(cublasDgemm(blas_, N, N, n, n, n, &one, ws.S, n, q, n, &zero, s, n));
    check(cublasDgemm(blas_, T, N, n, n, n, &one, q, n, s, n, &zero, p, n));
    squared_residual<<<(nn + threads - 1) / threads, threads, 0, stream>>>(p,
                                                                           n);
    ATV_CUDA_CHECK(
        cub::DeviceReduce::Sum(work_, reduce_bytes_, p, eig, nn, stream));
    if (na)
        check(cublasDgemm(blas_, T, N, n, na, n, &one, q, n, alpha, n, &zero, s,
                          n));
    if (beta && nb)
        check(cublasDgemm(blas_, T, N, n, nb, n, &one, q, n, down, n, &zero, p,
                          n));
    const int tiles =
        (std::max({na, nb, 1}) + occupied_tile - 1) / occupied_tile;
    // RHF shares one occupied subspace. Reducing it twice can turn
    // differences in atomic addition order into a spurious spin.
    spins_ = beta ? 2 : 1;
    const int traces = spins_ * atoms_;
    if (tiles > 1)
        ATV_CUDA_CHECK(
            cudaMemsetAsync(output_, 0, traces * sizeof(double), stream));
    populations<<<dim3(atoms_, spins_, tiles), threads, 0, stream>>>(
        indices_ + 3 * n, indices_ + 2 * n, s, p, n, na, nb, output_, error,
        eig);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaMemcpyAsync(host_, output_,
                                   (traces + 1) * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream));
}

std::vector<std::array<double, 2>> NpaDevice::result() const {
    const int flags = host_[spins_ * atoms_];
    if (flags & 1)
        throw std::runtime_error("NPA: eigensolve failed");
    if (flags & 2)
        throw std::runtime_error("NPA: rank-deficient overlap");
    if (flags & 4)
        throw std::runtime_error("NPA: ambiguous radial occupation");
    if (flags & 8)
        throw std::runtime_error("NPA: nonorthogonal natural orbitals");
    std::vector<std::array<double, 2>> values(atoms_);
    for (int i = 0; i < atoms_; ++i)
        values[i] = {host_[spins_ * i], host_[spins_ * (i + 1) - 1]};
    return values;
}
} // namespace internal

template <class Method>
void NPA<Method>::run(cpu::Frame& frame) {
    using Basis = cpu::scf::internal::NpaBasis;
    Basis::validate_columns(frame);
    std::vector<std::array<double, 2>> values;
    if constexpr (std::is_same_v<Method, RHF>)
        method_.run_(frame, {}, &values);
    else
        method_.run_(frame, &values);
    const auto& z = method_.host_Z_;
    const int electrons =
        std::accumulate(z.begin(), z.end(), 0) - method_.charge;
    int spin = 0;
    if constexpr (std::is_same_v<Method, UHF>)
        spin = method_.n_alpha - method_.n_beta;
    Basis::publish(frame, z, values, electrons, method_.charge, spin);
}
template class NPA<RHF>;
template class NPA<UHF>;
} // namespace ATV::cuda::scf
