#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/cartesian_shell_pack.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/device_integrals.cuh"
#include "atomiverse/cuda/scf/tda.cuh"
#include <algorithm>
#include <cmath>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <stdexcept>
#include <string>

namespace ATV::cuda::scf {
namespace {
struct Root {
    double energy, strength, mu[3];
    int info;
};

struct Scratch {
    Scratch() = default;
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;

    cudaStream_t stream{};
    cublasHandle_t blas{};
    cusolverDnHandle_t solver{};
    double *data{}, *work{};
    int* status{};
    Root *device{}, *host{};
    ~Scratch() {
        if (solver)
            cusolverDnDestroy(solver);
        if (blas)
            cublasDestroy(blas);
        cudaFree(data);
        cudaFree(work);
        cudaFree(status);
        cudaFree(device);
        if (host)
            cudaFreeHost(host);
        if (stream)
            cudaStreamDestroy(stream);
    }
};

void check_library(int status, const char* operation) {
    if (status)
        throw std::runtime_error(std::string(operation) + " failed with status "
                                 + std::to_string(status));
}

// Coulomb slab is [a,j,b], exchange is [j,a,b], first index contiguous.
__global__ void scatter(double* A, const double* slab, const double* eig, int o,
                        int v, int i, bool direct, bool singlet) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    int a = blockIdx.y * blockDim.y + threadIdx.y;
    int p = a * o + i, m = o * v;
    if (a >= v || q > p)
        return;
    int j = q % o, b = q / o;
    double& cell = A[p + m * q];
    if (direct)
        cell = 2 * slab[a + v * q];
    else
        cell = (singlet ? cell : 0) - slab[j + o * (a + v * b)]
               + (p == q ? eig[o + a] - eig[i] : 0);
}

__global__ void publish(Root* out, const double* omega, const double* mu,
                        const int* info, int k) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= k)
        return;
    Root r{};
    r.info = *info;
    r.energy = omega[t] * units::kHartreeInEv;
    if (mu) {
        double norm = 0;
        for (int d = 0; d < 3; ++d) {
            r.mu[d] = mu[t + k * d];
            norm += r.mu[d] * r.mu[d];
        }
        r.strength = (2.0 / 3.0) * omega[t] * norm;
    }
    if (!isfinite(r.energy) || !isfinite(r.strength))
        r.info = -1;
    out[t] = r;
}
} // namespace

cpu::scf::ExcitedStatesResult
TDA<RHF>::run(int k, cpu::scf::ExcitationChannel channel) const {
    const auto& ws = mf_.reference_();
    const int n = ws.n, o = ws.n_occ, v = n - o;
    // n^3 must fit the int GEMV interface. With this bound all scratch
    // products below fit size_t and the dense index fits int for m <= 512.
    if (n > 1290 || o <= 0 || v <= 0 || k < 1 || k > o * v)
        throw std::invalid_argument("CUDA TDA: invalid orbital or root count");
    const int m = o * v, n2 = n * n, n3 = n2 * n;
    if (m > 512)
        throw std::length_error("CUDA TDA: dense limit is 512 orbital pairs");
    const bool singlet = channel == cpu::scf::ExcitationChannel::singlet;
    if (!singlet && channel != cpu::scf::ExcitationChannel::triplet)
        throw std::invalid_argument("CUDA TDA: invalid spin channel");
    auto pack = cpu::scf::internal::pack_cartesian_shells(
        mf_.basis, mf_.host_Z_.data(), static_cast<int>(mf_.host_Z_.size()));
    if (pack.n_ao != n || pack.n_shells != ws.n_shells)
        throw std::invalid_argument("CUDA TDA requires Cartesian RHF orbitals");
    if (singlet)
        pack.prim_off.push_back(static_cast<int>(pack.alpha.size()));

    Scratch s;
    ATV_CUDA_CHECK(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));
    check_library(cublasCreate(&s.blas), "cublasCreate");
    check_library(cublasSetStream(s.blas, s.stream), "cublasSetStream");
    check_library(cusolverDnCreate(&s.solver), "cusolverDnCreate");
    check_library(cusolverDnSetStream(s.solver, s.stream),
                  "cusolverDnSetStream");
    // After the first contraction the next two slabs have x*n² and
    // x*y*n elements. Direct and exchange swap x and y, with x*y = m.
    const size_t second_size = size_t(singlet ? std::max(o, v) : o) * n2;
    const size_t count = size_t(m) * m + m + n3 + second_size + m * n + m * v
                         + (singlet ? 3 * n2 + 3 * m + 3 * k : 0);
    const size_t ints = 1 + (singlet ? pack.prim_off.size() : 0);
    size_t free, total;
    ATV_CUDA_CHECK(cudaMemGetInfo(&free, &total));
    if (count * sizeof(double) + ints * sizeof(int) + k * sizeof(Root) > free)
        throw std::length_error("CUDA TDA: insufficient device memory");
    ATV_CUDA_CHECK(device_malloc(&s.data, count * sizeof(double)));
    double *A = s.data, *omega = A + m * m, *first = omega + m,
           *second = first + n3, *third = second + second_size,
           *slab = third + m * n;
    int lwork = 0;
    constexpr auto vectors = CUSOLVER_EIG_MODE_VECTOR;
    constexpr auto lower = CUBLAS_FILL_MODE_LOWER;
    check_library(cusolverDnDsyevd_bufferSize(s.solver, vectors, lower, m, A, m,
                                              omega, &lwork),
                  "Dsyevd_bufferSize");
    ATV_CUDA_CHECK(device_malloc(&s.work, sizeof(double) * lwork));
    ATV_CUDA_CHECK(device_malloc(&s.status, ints * sizeof(int)));
    ATV_CUDA_CHECK(device_malloc(&s.device, sizeof(Root) * k));
    ATV_CUDA_CHECK(cudaMallocHost(&s.host, sizeof(Root) * k));
    if (singlet)
        ATV_CUDA_CHECK(cudaMemcpyAsync(s.status + 1, pack.prim_off.data(),
                                       (ints - 1) * sizeof(int),
                                       cudaMemcpyHostToDevice, s.stream));

    const double one = 1, zero = 0;
    const double *co = ws.C, *cv = co + n * o;
    constexpr auto N = CUBLAS_OP_N, T = CUBLAS_OP_T;
    for (int i = 0; i < o; ++i) {
        check_library(cublasDgemv(s.blas, T, n, n3, &one, ws.ERI, n, co + i * n,
                                  1, &zero, first, 1),
                      "contract mu");
        for (int branch = singlet ? 0 : 1; branch < 2; ++branch) {
            const bool direct = branch == 0;
            const int x = direct ? v : o, y = direct ? o : v;
            check_library(cublasDgemm(s.blas, T, N, x, n2, n, &one,
                                      direct ? cv : co, n, first, n, &zero,
                                      second, x),
                          "contract nu");
            check_library(cublasDgemmStridedBatched(
                              s.blas, N, N, x, y, n, &one, second, x, x * n,
                              direct ? co : cv, n, 0, &zero, third, x, m, n),
                          "contract lambda");
            check_library(cublasDgemm(s.blas, N, N, m, v, n, &one, third, m, cv,
                                      n, &zero, slab, m),
                          "contract sigma");
            scatter<<<dim3((m + 31) / 32, (v + 7) / 8), dim3(32, 8), 0,
                      s.stream>>>(A, slab, ws.eig, o, v, i, direct, singlet);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
    }
    check_library(cusolverDnDsyevd(s.solver, vectors, lower, m, A, m, omega,
                                   s.work, lwork, s.status),
                  "Dsyevd");
    double* mu = nullptr;
    if (singlet) {
        double *ao = slab + m * v, *R = ao + 3 * n2;
        mu = R + 3 * m;
        launch_position_integrals(ao, ws, s.status + 1, s.stream);
        ATV_CUDA_CHECK(cudaGetLastError());
        for (int d = 0; d < 3; ++d) {
            check_library(cublasDgemm(s.blas, T, N, o, n, n, &one, co, n,
                                      ao + d * n2, n, &zero, first, o),
                          "occupied projection");
            check_library(cublasDgemm(s.blas, N, N, o, v, n, &one, first, o, cv,
                                      n, &zero, R + d * m, o),
                          "virtual projection");
        }
        const double scale = std::sqrt(2.0);
        check_library(cublasDgemm(s.blas, T, N, k, 3, m, &scale, A, m, R, m,
                                  &zero, mu, k),
                      "transition dipoles");
    }
    publish<<<(k + 127) / 128, 128, 0, s.stream>>>(s.device, omega, mu,
                                                   s.status, k);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaMemcpyAsync(s.host, s.device, k * sizeof(Root),
                                   cudaMemcpyDeviceToHost, s.stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(s.stream));
    cpu::scf::ExcitedStatesResult result;
    result.tda = true;
    result.channel = channel;
    result.energy_ev.reserve(k);
    result.oscillator_strength.reserve(k);
    result.transition_dipole_au.resize({size_t(k), size_t(3)});
    for (int t = 0; t < k; ++t) {
        const Root& r = s.host[t];
        if (r.info)
            throw std::runtime_error(
                "CUDA TDA: invalid spectrum or solver failure "
                + std::to_string(r.info));
        result.energy_ev.push_back(r.energy);
        result.oscillator_strength.push_back(r.strength);
        for (int d = 0; d < 3; ++d)
            result.transition_dipole_au(t, d) = r.mu[d];
    }
    return result;
}
} // namespace ATV::cuda::scf
