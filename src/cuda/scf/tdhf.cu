#include "atomiverse/core/log.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/cartesian_shell_pack.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/scf/device_integrals.cuh"
#include "atomiverse/cuda/scf/tdhf.cuh"
#include "response_scratch.cuh"
#include <cmath>

namespace ATV::cuda::scf {
namespace {
using internal::check_library;
struct Root {
    double omega, mu[3], metric, plus, minus, norm, floor;
    int info;
};

struct Jacobi {
    syevjInfo_t params{};
    ~Jacobi() {
        if (params)
            cusolverDnDestroySyevjInfo(params);
    }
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
    const int m = o * v, n2 = n * n, n3 = n * n2, mm = m * m, mk = m * k;
    internal::ResponseScratch<Root> s;
    s.initialize();
    auto stream = s.stream;
    // Reuse transformation storage for spectral factors, reduced matrix,
    // amplitudes and independent Hessian actions.
    const size_t first_size = size_t(n3) * o,
                 second_size = size_t(n2) * o * std::max(o, v);
    const size_t transform =
        first_size + second_size + size_t(m) * n * o + 2 * mm;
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
           *w2 = lambda + m, *first = w2 + m, *second = first + first_size,
           *third = second + second_size, *J = third + size_t(m) * n * o,
           *K = J + mm;
    double *L = first, *invT = L + mm, *tmp = invT + mm, *Z = tmp + mm,
           *P = Z + mm, *Q = P + mk, *MP = Q + mk, *MQ = MP + mk;
    constexpr auto vec = CUSOLVER_EIG_MODE_VECTOR;
    constexpr auto lower = CUBLAS_FILL_MODE_LOWER;
    int work = 0;
    check_library(cusolverDnDsyevd_bufferSize(s.solver, vec, lower, m, L, m,
                                              lambda, &work),
                  "metric workspace");
    Jacobi jacobi;
    if (m > 512) {
        check_library(cusolverDnCreateSyevjInfo(&jacobi.params),
                      "Jacobi setup");
        check_library(cusolverDnXsyevjSetTolerance(jacobi.params, 1e-15),
                      "Jacobi tolerance");
        check_library(cusolverDnXsyevjSetMaxSweeps(jacobi.params, 100),
                      "Jacobi sweeps");
        int jw = 0;
        check_library(cusolverDnDsyevj_bufferSize(s.solver, vec, lower, m, Z, m,
                                                  w2, &jw, jacobi.params),
                      "Jacobi workspace");
        work = std::max(work, jw);
    }
    ATV_CUDA_CHECK(device_malloc(&s.work, sizeof(double) * work));
    ATV_CUDA_CHECK(cudaMemsetAsync(s.device, 0, k * sizeof(Root), stream));
    const double one = 1, zero = 0;
    constexpr auto N = CUBLAS_OP_N, T = CUBLAS_OP_T;
    const double *co = ws.C, *cv = co + n * o;
    check_library(cublasDgemm(s.blas, N, N, n3, o, n, &one, ws.ERI, n3, co, n,
                              &zero, first, n3),
                  "mu");
    for (bool direct : {true, false}) {
        int x = direct ? v : o, y = direct ? o : v;
        check_library(cublasDgemm(s.blas, T, N, x, n2 * o, n, &one,
                                  direct ? cv : co, n, first, n, &zero, second,
                                  x),
                      "nu");
        check_library(cublasDgemmStridedBatched(
                          s.blas, N, N, x, y, n, &one, second, x, x * n,
                          direct ? co : cv, n, 0, &zero, third, x, m, n * o),
                      "lambda");
        check_library(cublasDgemmStridedBatched(
                          s.blas, N, N, m, v, n, &one, third, m, m * n, cv, n,
                          0, &zero, direct ? J : K, m, m * v, o),
                      "sigma");
    }
    assemble<<<(mm + 255) / 256, 256, 0, stream>>>(plus, minus, J, K, ws.eig, o,
                                                   v, singlet);
    ATV_CUDA_CHECK(cudaMemcpyAsync(L, minus, mm * sizeof(double),
                                   cudaMemcpyDeviceToDevice, stream));
    check_library(cusolverDnDsyevd(s.solver, vec, lower, m, L, m, lambda,
                                   s.work, work, s.status),
                  "metric spectrum");
    factors<<<(mm + 255) / 256, 256, 0, stream>>>(L, invT, lambda, m);
    auto multiply = [&](const double* a, const double* b, double* c, int cols,
                        cublasOperation_t op = CUBLAS_OP_N) {
        check_library(cublasDgemm(s.blas, op, N, m, cols, m, &one, a, m, b, m,
                                  &zero, c, m),
                      "RPA product");
    };
    multiply(plus, L, tmp, m);
    multiply(L, tmp, Z, m, T);
    if (jacobi.params)
        check_library(cusolverDnDsyevj(s.solver, vec, lower, m, Z, m, w2,
                                       s.work, work, s.status + 1,
                                       jacobi.params),
                      "iterative RPA");
    else
        check_library(cusolverDnDsyevd(s.solver, vec, lower, m, Z, m, w2,
                                       s.work, work, s.status + 1),
                      "dense RPA");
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
        check_library(cublasDgemmStridedBatched(s.blas, T, N, o, n, n, &one, co,
                                                n, 0, ao, n, n2, &zero, proj, o,
                                                o * n, 3),
                      "occupied projection");
        check_library(cublasDgemmStridedBatched(s.blas, N, N, o, v, n, &one,
                                                proj, o, o * n, cv, n, 0, &zero,
                                                R, o, m, 3),
                      "virtual projection");
        const double scale = std::sqrt(2.);
        check_library(cublasDgemm(s.blas, T, N, k, 3, m, &scale, P, m, R, m,
                                  &zero, mu, k),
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
