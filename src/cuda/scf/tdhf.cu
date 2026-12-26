#include "atomiverse/cuda/scf/tdhf.cuh"

#include "atomiverse/core/units.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/device_integrals.cuh"
#include "atomiverse/cuda/scf/internal/uhf_scf_cycle.cuh"
#include "cublas_dispatch.cuh"

#include <algorithm>
#include <limits>

namespace ATV::cuda::scf {
namespace {

struct Spin {
    const double *c, *eig;
    int no, nv, offset;
    __host__ __device__ int size() const { return no * nv; }
};

struct Orbitals {
    const double* c;
    int count;
};

// PySCF tdscf/uhf.py:get_ab/add_hf_. Each thread owns one lower entry.
// Coulomb initializes it (including the gap), then exchange subtracts.
__global__ void scatter(double* matrix, int d, const double* block, Spin row,
                        Spin col, bool exchange) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    const int q = blockIdx.y * blockDim.y + threadIdx.y;
    if (p >= row.size() || q >= col.size() || row.offset + p < col.offset + q)
        return;
    double& entry = matrix[row.offset + p + d * (col.offset + q)];
    const int a = p % row.nv, i = p / row.nv;
    if (exchange) {
        const int b = q % row.nv, j = q / row.nv;
        entry -= block[a + row.nv * (b + row.nv * (i + row.no * j))];
    } else {
        entry = block[p + row.size() * q];
        if (row.offset + p == col.offset + q)
            entry += row.eig[row.no + a] - row.eig[i];
    }
}

// Eigenvalues are ascending. A block copies a contiguous eigenvector.
// Invalid solves still initialize every input of the following GEMM.
__global__ void select_roots(const double* a, const double* w, int d, int* info,
                             double* x, double* energy) {
    const int root = blockIdx.x;
    int lo = 0, hi = d;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (w[mid] <= .001)
            lo = mid + 1;
        else
            hi = mid;
    }
    const int j = lo + root;
    const bool valid = info[0] == 0 && j < d && isfinite(w[j]) && w[j] > .001;
    if (!threadIdx.x) {
        energy[root] = valid ? w[j] : 0.;
        if (!valid)
            atomicOr(info + 1, 1);
    }
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        double v = valid ? a[i + d * j] : 0.;
        if (!isfinite(v) || !isfinite(w[i]))
            atomicOr(info + 1, 2);
        x[i + d * root] = v;
    }
}

__global__ void properties(double* energy, double* strength,
                           const double* dipoles, int* info, int count) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= count)
        return;
    const double* m = dipoles + 3 * r;
    strength[r] =
        (2. / 3.) * energy[r] * (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
    energy[r] *= units::kHartreeInEv;
    if (!isfinite(strength[r]) || !isfinite(energy[r]))
        atomicOr(info + 1, 2);
}

void check_library(int status, const char* operation) {
    if (status != 0)
        throw std::runtime_error(std::string("UHF-TDA: ") + operation
                                 + " failed with status "
                                 + std::to_string(status));
}

// Molecular SCF bounds N^4 by INT_MAX and the response bounds D by 512.
// All arena offsets below use size_t, including the two N^4 scratch slabs.
struct Response {
    cublasHandle_t blas{};
    cusolverDnHandle_t solver{};
    double *arena{}, *work{}, *host{};
    int *info{}, *status{};
    ~Response() {
        if (blas)
            cublasDestroy(blas);
        if (solver)
            cusolverDnDestroy(solver);
        cudaFree(arena);
        cudaFree(work);
        cudaFree(info);
        if (host)
            cudaFreeHost(host);
        if (status)
            cudaFreeHost(status);
    }
};

} // namespace

cpu::scf::ExcitedStatesResult TDA<UHF>::run(int count) {
    void* raw;
    const auto& cycle = mf_.reference_(raw);
    auto stream = static_cast<cudaStream_t>(raw);
    const auto& ws = cycle.workspace();
    const auto& beta = cycle.beta();
    const int n = ws.n;
    const Spin alpha{ws.C, ws.eig, ws.n_occ, n - ws.n_occ, 0};
    const Spin b{beta.C, beta.eig, beta.n_occ, n - beta.n_occ, alpha.size()};
    const int d = alpha.size() + b.size();
    if (!d || d > 512)
        throw std::runtime_error("UHF-TDA requires 1 to 512 singles");
    if (count < 1 || count > d)
        throw std::invalid_argument("UHF-TDA: n_states outside singles space");

    Response r;
    check_library(cublasCreate(&r.blas), "cublasCreate");
    check_library(cublasSetStream(r.blas, stream), "cublasSetStream");
    check_library(cusolverDnCreate(&r.solver), "cusolverDnCreate");
    check_library(cusolverDnSetStream(r.solver, stream), "cusolverDnSetStream");
    const std::size_t nn = std::size_t(n) * n;
    const std::size_t slab = std::max(nn * nn, 3 * nn);
    const std::size_t output = (d + 5) * count;
    const auto elements = 2 * slab + d * d + 4 * d + output;
    if (elements > std::numeric_limits<std::size_t>::max() / sizeof(double))
        throw std::length_error("UHF-TDA: workspace overflow");
    ATV_CUDA_CHECK(device_malloc(&r.arena, elements * sizeof(double)));
    ATV_CUDA_CHECK(device_malloc(&r.info, 2 * sizeof(int)));
    ATV_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&r.host),
                                  output * sizeof(double)));
    ATV_CUDA_CHECK(
        cudaMallocHost(reinterpret_cast<void**>(&r.status), 2 * sizeof(int)));
    double *first = r.arena, *second = first + slab, *a = second + slab,
           *w = a + d * d, *position = w + d, *x = position + 3 * d,
           *energy = x + d * count, *strength = energy + count,
           *mu = strength + count;
    int lwork = 0;
    constexpr auto mode = CUSOLVER_EIG_MODE_VECTOR;
    constexpr auto lower = CUBLAS_FILL_MODE_LOWER;
    check_library(
        detail::syevd_bufferSize(r.solver, mode, lower, d, a, d, w, &lwork),
        "syevd_bufferSize");
    if (lwork <= 0)
        throw std::runtime_error("UHF-TDA: invalid solver workspace");
    ATV_CUDA_CHECK(device_malloc(&r.work, std::size_t(lwork) * sizeof(double)));

    ATV_CUDA_CHECK(cudaMemsetAsync(r.info, 0, 2 * sizeof(int), stream));
    constexpr double one = 1., zero = 0.;
    auto contract = [&](const double* input, int rest, Orbitals mo,
                        double* out) {
        // T(n,rest)^T C(n,k) rotates the new orbital to the slowest axis.
        check_library(detail::gemm(r.blas, CUBLAS_OP_T, CUBLAS_OP_N, rest,
                                   mo.count, n, &one, input, n, mo.c, n, &zero,
                                   out, rest),
                      "ERI GEMM");
        return rest * mo.count / n;
    };
    for (Spin row : {alpha, b}) {
        if (!row.size())
            continue;
        const Orbitals va{row.c + n * row.no, row.nv}, oa{row.c, row.no};
        // All blocks in this spin row start with the same virtual index.
        // Keep it in the first slab. The third contraction fits behind it:
        // n^3 nv + n nv nv_col no <= n^4 since nv_col <= n and no + nv = n.
        const int rest = contract(ws.ERI, n * n * n, va, first);
        double* third = first + nn * n * row.nv;
        // Both Coulomb blocks also share the occupied contraction. Keep
        // that prefix in slab two (<= n^4/4), followed by the block
        // (<= n^4/16). Exchange can overwrite its second contraction.
        const int remaining = contract(first, rest, oa, second);
        auto scatter_block = [&](Spin col, bool exchange) {
            const Orbitals vb{col.c + n * col.no, col.nv}, ob{col.c, col.no};
            // Fastest axes are a,i,b,j for Coulomb and a,b,i,j for exchange.
            const int extent =
                exchange ? contract(first, rest, va, second) : remaining;
            const int last =
                contract(second, extent, exchange ? oa : vb, third);
            double* block = exchange ? second : second + nn * row.size();
            contract(third, last, ob, block);
            const dim3 grid((row.size() + 15) / 16, (col.size() + 15) / 16);
            scatter<<<grid, dim3(16, 16), 0, stream>>>(a, d, block, row, col,
                                                       exchange);
            ATV_CUDA_CHECK(cudaGetLastError());
        };
        scatter_block(row, false);
        if (row.offset)
            scatter_block(alpha, false);
        scatter_block(row, true);
    }
    check_library(
        detail::syevd(r.solver, mode, lower, d, a, d, w, r.work, lwork, r.info),
        "syevd");
    select_roots<<<count, 128, 0, stream>>>(a, w, d, r.info, x, energy);
    ATV_CUDA_CHECK(cudaGetLastError());

    launch_position_integrals(first, ws, nullptr, stream);
    ATV_CUDA_CHECK(cudaGetLastError());
    for (Spin s : {alpha, b}) {
        if (!s.size())
            continue;
        // Three Cartesian components, each C_v^T R C_o, virtual-fast.
        check_library(cublasDgemmStridedBatched(r.blas, CUBLAS_OP_N,
                                                CUBLAS_OP_N, n, s.no, n, &one,
                                                first, n, n * n, s.c, n, 0,
                                                &zero, second, n, n * s.no, 3),
                      "position AO-occupied");
        check_library(cublasDgemmStridedBatched(
                          r.blas, CUBLAS_OP_T, CUBLAS_OP_N, s.nv, s.no, n, &one,
                          s.c + n * s.no, n, 0, second, n, n * s.no, &zero,
                          position + s.offset, s.nv, d, 3),
                      "position virtual-occupied");
    }
    check_library(detail::gemm(r.blas, CUBLAS_OP_T, CUBLAS_OP_N, 3, count, d,
                               &one, position, d, x, d, &zero, mu, 3),
                  "transition dipoles");
    properties<<<(count + 127) / 128, 128, 0, stream>>>(energy, strength, mu,
                                                        r.info, count);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaMemcpyAsync(r.host, x, output * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(r.status, r.info, 2 * sizeof(int),
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (r.status[0])
        throw std::runtime_error("UHF-TDA: diagonalization failed");
    if (r.status[1] & 2)
        throw std::runtime_error("UHF-TDA: nonfinite response");
    if (r.status[1] & 1)
        throw std::runtime_error(
            "UHF-TDA: insufficient positive roots above 0.001 Ha");

    cpu::scf::ExcitedStatesResult result;
    result.tda = true;
    result.alda = false;
    const double* e = r.host + d * count;
    result.energy_ev.assign(e, e + count);
    result.oscillator_strength.assign(e + count, e + 2 * count);
    result.transition_dipole_au.resize({std::size_t(count), 3});
    std::copy_n(e + 2 * count, 3 * count, result.transition_dipole_au.begin());
    for (Spin s : {alpha, b}) {
        auto& block = x_[s.c == alpha.c ? 0 : 1];
        block.resize(
            {std::size_t(count), std::size_t(s.no), std::size_t(s.nv)});
        for (int j = 0; j < count && s.size(); ++j)
            std::copy_n(r.host + j * d + s.offset, s.size(),
                        block.data() + j * s.size());
    }
    return result;
}
} // namespace ATV::cuda::scf
