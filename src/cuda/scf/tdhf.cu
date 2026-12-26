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
    auto transform = [&](Spin row, Spin col, bool exchange) {
        if (!row.size() || !col.size())
            return;
        const Orbitals va{row.c + n * row.no, row.nv}, oa{row.c, row.no},
            vb{col.c + n * col.no, col.nv}, ob{col.c, col.no};
        // T(n,rest)^T C(n,k) -> T'(rest,k). Each GEMM rotates the
        // contracted axis to the back, leaving the next AO contiguous.
        // After four rotations the fastest axes are a,i,b,j or a,b,i,j.
        const double* input = ws.ERI;
        double* out = first;
        int rest = n * n * n;
        for (auto mo : {va, exchange ? vb : oa, exchange ? oa : vb, ob}) {
            check_library(detail::gemm(r.blas, CUBLAS_OP_T, CUBLAS_OP_N, rest,
                                       mo.count, n, &one, input, n, mo.c, n,
                                       &zero, out, rest),
                          "ERI GEMM");
            rest = rest * mo.count / n;
            input = out;
            out = out == first ? second : first;
        }
        const dim3 grid((row.size() + 15) / 16, (col.size() + 15) / 16);
        scatter<<<grid, dim3(16, 16), 0, stream>>>(a, d, input, row, col,
                                                   exchange);
        ATV_CUDA_CHECK(cudaGetLastError());
    };
    for (Spin s : {alpha, b}) {
        transform(s, s, false);
        transform(s, s, true);
    }
    transform(b, alpha, false);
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

#ifndef ATV_GPU_HIP
#include "atomiverse/core/log.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/cartesian_shell_pack.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/scf/device_integrals.cuh"
#include "atomiverse/cuda/scf/internal/tdhf_integrals.cuh"
#include "atomiverse/cuda/scf/tdhf.cuh"
#include "response_scratch.cuh"
#include <cmath>

namespace ATV::cuda::scf {
namespace {

struct Root {
    double omega, mu[3], metric, plus, minus, norm, floor;
    int info;
};

// Each final contraction is a batch over i with contiguous (a,j,b)
// or (j,a,b). OVOV also contains the permuted exchange (ib|ja).
__global__ void assemble(double* plus, double* minus, const double* ovov,
                         const double* oovv, const double* eig, int o, int v,
                         bool singlet) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, m = o * v;
    if (t >= m * m)
        return;
    int p = t % m, q = t / m, i = p % o, a = p / o, j = q % o, b = q / o;
    const double direct = ovov[a + v * (q + m * i)];
    const double coupling = ovov[b + v * (j + o * a + m * i)];
    const double diagonal = (p == q ? eig[o + a] - eig[i] : 0.)
                            - oovv[j + o * (a + v * (b + v * i))];
    plus[t] = diagonal + (singlet ? 4 * direct : 0.) - coupling;
    minus[t] = diagonal + coupling;
}

// U diag(sqrt(lambda)) and U diag(1/sqrt(lambda)) share one solve.
// Invalid spectra are reported at retrieval, never fed into a square root.
__global__ void factors(double* L, double* invT, const double* lambda, int m) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= m * m)
        return;
    double d = lambda[t / m];
    double scale = d > 1e-10 ? sqrt(d) : 1.;
    invT[t] = L[t] / scale;
    L[t] *= scale;
}

__global__ void normalize(double* P, double* Q, const double* w2, int m,
                          int k) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= m * k)
        return;
    double d = w2[t / m];
    double scale = d > 1e-10 ? sqrt(sqrt(d)) : 1.;
    P[t] /= scale;
    Q[t] *= scale;
}

__global__ void diagnostics(Root* out, const double* P, const double* Q,
                            const double* MP, const double* MQ,
                            const double* w2, const double* lambda,
                            const double* mu, const int* info, int m, int k) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= m * k)
        return;
    int r = t / m;
    Root& root = out[r];
    double w = w2[r] > 1e-10 ? sqrt(w2[r]) : 0.;
    if (t % m == 0) {
        root.omega = w2[r] > 1e-10 ? w : w2[r];
        root.floor = lambda[0];
        root.info = info[0] ? info[0] : info[1];
        if (mu)
            for (int d = 0; d < 3; ++d)
                root.mu[d] = mu[r + k * d];
    }
    double p = P[t], q = Q[t], rp = MP[t] - w * q, rm = MQ[t] - w * p;
    atomicAdd(&root.metric, p * q);
    atomicAdd(&root.plus, rp * rp);
    atomicAdd(&root.minus, rm * rm);
    atomicAdd(&root.norm, 0.5 * (p * p + q * q));
}
} // namespace

cpu::scf::ExcitedStatesResult
TDHF<RHF>::run(int k, cpu::scf::ExcitationChannel channel) const {
    const auto& ws = mf_.reference_();
    int n = ws.n, o = ws.n_occ, v = n - o;
    if (n > 215 || o <= 0 || v <= 0 || k < 1 || k > o * v)
        throw std::invalid_argument("CUDA TDHF: invalid orbital or root count");
    bool singlet = channel == cpu::scf::ExcitationChannel::singlet;
    if (!singlet && channel != cpu::scf::ExcitationChannel::triplet)
        throw std::invalid_argument("CUDA TDHF: invalid channel");
    auto pack = cpu::scf::internal::pack_cartesian_shells(
        mf_.basis, mf_.host_Z_.data(), static_cast<int>(mf_.host_Z_.size()));
    if (pack.n_ao != n || pack.n_shells != ws.n_shells)
        throw std::invalid_argument(
            "CUDA TDHF requires Cartesian RHF orbitals");
    pack.prim_off.push_back(static_cast<int>(pack.alpha.size()));
    const int m = o * v, n2 = n * n, mm = m * m, mk = m * k;
    internal::ResponseScratch<Root> s;
    s.initialize();
    auto stream = s.stream;
    // Reuse transformation storage for spectral factors, reduced matrix,
    // amplitudes and independent Hessian actions.
    const internal::TdhfIntegrals integrals(ws);
    const size_t transform = integrals.scratch_size() + 2 * mm;
    const size_t solve = 4 * mm + 4 * mk;
    const size_t count =
        2 * mm + 2 * m + std::max(transform, solve) + 3 * (n2 + n * o + m + k);
    size_t free, total;
    ATV_CUDA_CHECK(cudaMemGetInfo(&free, &total));
    if (count * sizeof(double) > free)
        throw std::length_error("CUDA TDHF: insufficient device memory");
    ATV_CUDA_CHECK(device_malloc(&s.data, count * sizeof(double)));
    ATV_CUDA_CHECK(
        device_malloc(&s.status, (2 + pack.prim_off.size()) * sizeof(int)));
    ATV_CUDA_CHECK(device_malloc(&s.device, k * sizeof(Root)));
    ATV_CUDA_CHECK(cudaMallocHost(&s.host, k * sizeof(Root)));
    double *plus = s.data, *minus = plus + mm, *lambda = minus + mm,
           *w2 = lambda + m, *first = w2 + m,
           *J = first + integrals.scratch_size(), *K = J + mm;
    double *L = first, *invT = L + mm, *tmp = invT + mm, *Z = tmp + mm,
           *P = Z + mm, *Q = P + mk, *MP = Q + mk, *MQ = MP + mk;
    constexpr auto vec = CUSOLVER_EIG_MODE_VECTOR;
    constexpr auto lower = CUBLAS_FILL_MODE_LOWER;
    int work = 0;
    internal::check_library(cusolverDnDsyevd_bufferSize(s.solver, vec, lower, m,
                                                        L, m, lambda, &work),
                            "metric workspace");
    ATV_CUDA_CHECK(device_malloc(&s.work, sizeof(double) * work));
    ATV_CUDA_CHECK(cudaMemsetAsync(s.device, 0, k * sizeof(Root), stream));
    const double one = 1, zero = 0;
    constexpr auto N = CUBLAS_OP_N, T = CUBLAS_OP_T;
    const double *co = ws.C, *cv = co + n * o;
    integrals.transform(s.blas, first, J, K);
    assemble<<<(mm + 255) / 256, 256, 0, stream>>>(plus, minus, J, K, ws.eig, o,
                                                   v, singlet);
    ATV_CUDA_CHECK(cudaMemcpyAsync(L, minus, mm * sizeof(double),
                                   cudaMemcpyDeviceToDevice, stream));
    internal::check_library(cusolverDnDsyevd(s.solver, vec, lower, m, L, m,
                                             lambda, s.work, work, s.status),
                            "metric spectrum");
    factors<<<(mm + 255) / 256, 256, 0, stream>>>(L, invT, lambda, m);
    auto multiply = [&](const double* a, const double* b, double* c, int cols,
                        cublasOperation_t op = CUBLAS_OP_N) {
        internal::check_library(cublasDgemm(s.blas, op, N, m, cols, m, &one, a,
                                            m, b, m, &zero, c, m),
                                "RPA product");
    };
    multiply(plus, L, tmp, m);
    multiply(L, tmp, Z, m, T);
    internal::check_library(cusolverDnDsyevd(s.solver, vec, lower, m, Z, m, w2,
                                             s.work, work, s.status + 1),
                            "reduced RPA spectrum");
    multiply(L, Z, P, k);
    multiply(invT, Z, Q, k);
    normalize<<<(mk + 255) / 256, 256, 0, stream>>>(P, Q, w2, m, k);
    multiply(plus, P, MP, k);
    multiply(minus, Q, MQ, k);
    double* mu = nullptr;
    if (singlet) {
        double *ao = MQ + mk, *proj = ao + 3 * n2, *R = proj + 3 * n * o;
        mu = R + 3 * m;
        ATV_CUDA_CHECK(cudaMemcpyAsync(s.status + 2, pack.prim_off.data(),
                                       pack.prim_off.size() * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
        launch_position_integrals(ao, ws, s.status + 2, stream);
        internal::check_library(
            cublasDgemmStridedBatched(s.blas, T, N, o, n, n, &one, co, n, 0, ao,
                                      n, n2, &zero, proj, o, o * n, 3),
            "occupied projection");
        internal::check_library(
            cublasDgemmStridedBatched(s.blas, N, N, o, v, n, &one, proj, o,
                                      o * n, cv, n, 0, &zero, R, o, m, 3),
            "virtual projection");
        const double scale = std::sqrt(2.);
        internal::check_library(cublasDgemm(s.blas, T, N, k, 3, m, &scale, P, m,
                                            R, m, &zero, mu, k),
                                "dipoles");
    }
    diagnostics<<<(mk + 255) / 256, 256, 0, stream>>>(
        s.device, P, Q, MP, MQ, w2, lambda, mu, s.status, m, k);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaMemcpyAsync(s.host, s.device, k * sizeof(Root),
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    cpu::scf::ExcitedStatesResult result;
    result.channel = channel;
    result.transition_dipole_au.resize({size_t(k), size_t(3)});
    for (int i = 0; i < k; ++i) {
        const auto& r = s.host[i];
        if (r.info)
            throw std::runtime_error(
                "CUDA TDHF: eigensolver failed to converge");
        if (!(r.floor > 1e-10))
            throw std::runtime_error("CUDA TDHF: unstable A-B metric");
        if (r.omega < -1e-10)
            throw std::runtime_error("CUDA TDHF: unstable A+B block");
        if (!(r.omega > 1e-10))
            throw std::runtime_error(
                "CUDA TDHF: numerically zero or invalid curvature");
        double rp = std::sqrt(r.plus), rm = std::sqrt(r.minus),
               full = std::sqrt(.5 * (r.plus + r.minus)),
               scaled = full / std::sqrt(r.norm);
        ATV_SCF_DEBUG("TDHF residual {} {}/{} metric={:.17g} plus={:.17g} "
                      "minus={:.17g} full={:.17g} scaled={:.17g} Ha",
                      singlet ? "singlet" : "triplet", i + 1, k, r.metric, rp,
                      rm, full, scaled);
        if (!(std::abs(r.metric - 1) <= 1e-10 && rp < 1e-9 && rm < 1e-9
              && full < 1e-9 && scaled < 1e-9))
            throw std::runtime_error(
                "CUDA TDHF: metric or residual did not converge");
        result.energy_ev.push_back(r.omega * units::kHartreeInEv);
        double strength = 0;
        for (int d = 0; d < 3; ++d) {
            result.transition_dipole_au(i, d) = r.mu[d];
            strength += r.mu[d] * r.mu[d];
        }
        if (!std::isfinite(strength))
            throw std::runtime_error("CUDA TDHF: invalid moment");
        result.oscillator_strength.push_back(2. / 3 * r.omega * strength);
    }
    return result;
}
} // namespace ATV::cuda::scf
#endif
