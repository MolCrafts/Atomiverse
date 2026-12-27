#include "atomiverse/cpu/observe/internal/esp_units.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/graph_ring.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/observe/esp_charges.cuh"
#include "atomiverse/cuda/observe/resp_charges.cuh"
#include <algorithm>
#include <cmath>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <limits>
#include <thrust/device_vector.h>

namespace ATV::cuda {
namespace {
void library(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("RESP cuBLAS failure "
                                 + std::to_string(status));
}
void library(cusolverStatus_t status) {
    if (status != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("RESP cuSOLVER failure "
                                 + std::to_string(status));
}

struct Resources {
    cublasHandle_t blas{};
    cusolverDnHandle_t solver{};
    cudaStream_t stream{}, body{};
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    ~Resources() {
        if (exec)
            cudaGraphExecDestroy(exec);
        if (graph)
            cudaGraphDestroy(graph);
        if (solver)
            cusolverDnDestroy(solver);
        if (blas)
            cublasDestroy(blas);
        if (body)
            cudaStreamDestroy(body);
        if (stream)
            cudaStreamDestroy(stream);
    }
};

struct State {
    int invalid, factor, solve, rank, iteration;
    double total, delta;
    bool converged;
};

// One column per probe, including the potential as the final row.
__global__ void samples(const double3* probes, const double3* sites,
                        const double* v, int n, int count, double* panel,
                        State* s) {
    size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= size_t(count) * (n + 1))
        return;
    int i = k % (n + 1), j = k / (n + 1);
    if (i == n) {
        panel[k] = v[j];
        return;
    }
    auto p = probes[j], a = sites[i];
    double x = p.x - a.x, y = p.y - a.y, z = p.z - a.z;
    double r2 = x * x + y * y + z * z;
    if (!(r2 > 0) || !isfinite(r2)) {
        atomicExch(&s->invalid, 1);
        r2 = 1.;
    }
    panel[k] = units::kBohrInAngstrom / sqrt(r2);
}

__global__ void exempt_gram(const double* gram, int dim, const int* indices,
                            int h, double* sub) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < h && j <= i)
        sub[i + size_t(j) * h] =
            gram[indices[i] + size_t(indices[j]) * dim] + 1.;
}

__global__ void begin_fit(State* s, const double* eigen, int h, double cutoff,
                          cudaGraphConditionalHandle loop) {
    if (h > 1 && !(eigen[0] > cutoff * eigen[h - 1]))
        s->rank = 1;
    cudaGraphSetConditional(loop, !s->rank && !s->invalid);
}

// Rebuild the bordered system from the immutable lower triangle.
__global__ void assemble(const double* gram, const double* weight,
                         const double* q, int n, double total, double* a,
                         double* rhs, State* s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i > n || j > n)
        return;
    int dim = n + 1;
    double x = i == n || j == n ? double(i != j)
                                : gram[max(i, j) + size_t(min(i, j)) * dim];
    if (i == j) {
        if (i < n)
            x += s->iteration ? weight[i] / sqrt(q[i] * q[i] + .01) : weight[i];
        rhs[i] = i == n ? total : gram[n + size_t(i) * dim];
    }
    a[i + size_t(j) * dim] = x;
}

__global__ void update(const double* rhs, double* q, int n, State* s) {
    using Pair = ::cuda::std::array<double, 2>;
    using Reduce = cub::BlockReduce<Pair, kDefaultBlock>;
    __shared__ typename Reduce::TempStorage temp;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    Pair values{};
    if (i < n) {
        double diff = rhs[i] - q[i];
        values = {rhs[i], diff * diff};
        q[i] = rhs[i];
    }
    auto sums = Reduce(temp).Reduce(values, SumComponents<double, 2>{});
    if (threadIdx.x == 0) {
        atomicAdd(&s->total, sums[0]);
        atomicAdd(&s->delta, sums[1]);
    }
}

__global__ void advance(State* s, int n, double total,
                        cudaGraphConditionalHandle loop) {
    if (!isfinite(s->delta) || !(fabs(s->total - total) <= 1e-10))
        s->solve = 1;
    s->converged = s->iteration > 1 && sqrt(s->delta) / n < 1e-6;
    s->total = s->delta = 0;
    ++s->iteration;
    cudaGraphSetConditional(loop, !s->factor && !s->solve && !s->converged
                                      && s->iteration <= 24);
}
} // namespace

RESPCharges::RESPCharges(double qwt, bool ihfree) : qwt_(qwt), ihfree_(ihfree) {
    if (!std::isfinite(qwt) || qwt < 0)
        throw std::invalid_argument("RESP requires finite nonnegative qwt");
}

std::vector<double>
RESPCharges::fit_potential(const std::vector<double>& values,
                           const std::vector<std::array<double, 3>>& grid,
                           const cpu::Frame& frame, double q_tot,
                           std::optional<units::Unit> potential_unit,
                           std::optional<units::Unit> grid_unit) const {
    const int n = frame.nlocal();
    constexpr int limit = std::numeric_limits<int>::max() - kDefaultBlock;
    if (n <= 0 || n >= limit || grid.empty() || grid.size() > limit
        || grid.size() != values.size())
        throw std::invalid_argument("RESP requires atoms and one potential per "
                                    "probe within solver limits");
    const auto source = cpu::internal::esp_data_units(frame);
    const auto native = units::PhysicalUnits::from_style("electronic");
    const units::Conversion site(source.length(), native.length()),
        probe(grid_unit.value_or(source.length()), native.length()),
        charge(source.charge(), native.charge());
    auto v = values;
    cpu::internal::esp_to_atomic_potential(v, frame, source, potential_unit);
    double total = charge(q_tot);
    if (!std::isfinite(total)
        || !std::ranges::all_of(v, [](double x) { return std::isfinite(x); }))
        throw std::invalid_argument(
            "RESP requires finite potentials and total charge");
    const auto x = frame.span(kAtom_x), y = frame.span(kAtom_y),
               z = frame.span(kAtom_z);
    const auto species = frame.span(kAtom_atomic_number);
    std::vector<double3> sites(n), probes(grid.size());
    std::vector<double> weights(n), q(n);
    std::vector<int> exempt;
    for (int i = 0; i < n; ++i) {
        if (species[i] < 1 || species[i] > 118)
            throw std::invalid_argument(
                "RESP requires atoms.atomic_number in 1..118");
        sites[i] = {site(x[i]), site(y[i]), site(z[i])};
        weights[i] = ihfree_ && species[i] == 1 ? 0. : qwt_;
        if (!weights[i])
            exempt.push_back(i);
    }
    for (size_t i = 0; i < grid.size(); ++i)
        probes[i] = {probe(grid[i][0]), probe(grid[i][1]), probe(grid[i][2])};
    const int h = exempt.size(), dim = n + 1;
    const size_t size = size_t(dim) * dim;
    const int block = std::min<size_t>(grid.size(), 16384);
    thrust::device_vector<double3> ds(sites), dp(probes);
    thrust::device_vector<double> dv(v), panel(size_t(block) * dim),
        gram(h < n ? size : 0);
    thrust::device_vector<State> status(1);
    State* s = status.data().get();
    Resources r;
    if (h < n)
        library(cublasCreate(&r.blas));
    const double one = 1.;
    for (size_t start = 0; start < grid.size(); start += block) {
        int count = std::min<size_t>(block, grid.size() - start);
        samples<<<(size_t(count) * dim + kDefaultBlock - 1) / kDefaultBlock,
                  kDefaultBlock>>>(dp.data().get() + start, ds.data().get(),
                                   dv.data().get() + start, n, count,
                                   panel.data().get(), s);
        ATV_CUDA_CHECK(cudaGetLastError());
        if (h < n)
            library(cublasDsyrk(r.blas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                                dim, count, &one, panel.data().get(), dim, &one,
                                gram.data().get(), dim));
    }
    State result{};
    if (h == n || (h > 1 && grid.size() < size_t(h - 1))) {
        ATV_CUDA_CHECK(
            cudaMemcpy(&result, s, sizeof(result), cudaMemcpyDeviceToHost));
        if (result.invalid)
            throw std::invalid_argument(
                "RESP requires finite, positive probe-site distances");
        // The h exempt sites need at least h rows including total charge.
        if (h != n)
            throw std::runtime_error("Singular RESP system");
        q = MKCharges{}.fit_potential(values, grid, frame, q_tot,
                                      potential_unit, grid_unit);
        double sum = 0.;
        for (double qi : q)
            sum += charge(qi);
        if (!(std::abs(sum - total) <= 1e-10))
            throw std::runtime_error("RESP failed the total charge constraint");
        return q;
    }

    thrust::device_vector<double> a(size), rhs(dim), dq(n), dw(weights),
        eigen(h);
    thrust::device_vector<int> pivots(dim), indices(exempt);
    library(cusolverDnCreate(&r.solver));
    int lu = 0, eig = 0;
    library(cusolverDnDgetrf_bufferSize(r.solver, dim, dim, a.data().get(), dim,
                                        &lu));
    if (h > 1)
        library(cusolverDnDsyevd_bufferSize(
            r.solver, CUSOLVER_EIG_MODE_NOVECTOR, CUBLAS_FILL_MODE_LOWER, h,
            a.data().get(), h, eigen.data().get(), &eig));
    thrust::device_vector<double> work(std::max(lu, eig));
    const dim3 tile(16, 16);
    if (h > 1) {
        dim3 blocks(grid_size(h, 16), grid_size(h, 16));
        exempt_gram<<<blocks, tile>>>(gram.data().get(), dim,
                                      indices.data().get(), h, a.data().get());
        ATV_CUDA_CHECK(cudaGetLastError());
        library(cusolverDnDsyevd(r.solver, CUSOLVER_EIG_MODE_NOVECTOR,
                                 CUBLAS_FILL_MODE_LOWER, h, a.data().get(), h,
                                 eigen.data().get(), work.data().get(), eig,
                                 &s->rank));
    }
    ATV_CUDA_CHECK(cudaStreamCreate(&r.stream));
    ATV_CUDA_CHECK(cudaStreamCreate(&r.body));
    library(cusolverDnSetStream(r.solver, r.body));
    ATV_CUDA_CHECK(
        cudaStreamBeginCapture(r.stream, cudaStreamCaptureModeThreadLocal));
    graph_capture::splice_conditional(
        r.stream, r.body, cudaGraphCondTypeWhile,
        [&](cudaGraphConditionalHandle loop) {
            begin_fit<<<1, 1, 0, r.stream>>>(
                s, eigen.data().get(), h,
                (grid.size() + 1) * std::numeric_limits<double>::epsilon(),
                loop);
        },
        [&](cudaStream_t stream, cudaGraphConditionalHandle loop) {
            dim3 blocks(grid_size(dim, 16), grid_size(dim, 16));
            assemble<<<blocks, tile, 0, stream>>>(
                gram.data().get(), dw.data().get(), dq.data().get(), n, total,
                a.data().get(), rhs.data().get(), s);
            library(cusolverDnDgetrf(r.solver, dim, dim, a.data().get(), dim,
                                     work.data().get(), pivots.data().get(),
                                     &s->factor));
            library(cusolverDnDgetrs(r.solver, CUBLAS_OP_N, dim, 1,
                                     a.data().get(), dim, pivots.data().get(),
                                     rhs.data().get(), dim, &s->solve));
            update<<<grid_size(n), kDefaultBlock, 0, stream>>>(
                rhs.data().get(), dq.data().get(), n, s);
            advance<<<1, 1, 0, stream>>>(s, n, total, loop);
            ATV_CUDA_CHECK(cudaGetLastError());
        });
    ATV_CUDA_CHECK(cudaStreamEndCapture(r.stream, &r.graph));
    ATV_CUDA_CHECK(cudaGraphInstantiate(&r.exec, r.graph, 0));
    ATV_CUDA_CHECK(cudaGraphLaunch(r.exec, r.stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(r.stream));
    ATV_CUDA_CHECK(
        cudaMemcpy(&result, s, sizeof(result), cudaMemcpyDeviceToHost));
    if (result.invalid)
        throw std::invalid_argument(
            "RESP requires finite, positive probe-site distances");
    if (result.rank || result.factor)
        throw std::runtime_error("Singular RESP system");
    if (result.solve)
        throw std::runtime_error("RESP solve or charge constraint failed");
    if (!result.converged)
        throw std::runtime_error("RESP did not converge in 24 iterations");
    ATV_CUDA_CHECK(cudaMemcpy(q.data(), dq.data().get(), n * sizeof(double),
                              cudaMemcpyDeviceToHost));
    for (auto& qi : q)
        qi = charge.inverse(qi);
    return q;
}
} // namespace ATV::cuda
