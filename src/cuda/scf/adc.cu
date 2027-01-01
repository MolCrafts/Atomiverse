#include "atomiverse/core/units.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/blas_error.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/ip_adc.cuh"
#include "atomiverse/cuda/scf/internal/post_hf.cuh"
#include "atomiverse/cuda/scf/rhf.cuh"
#include <algorithm>
#include <atomiverse/cuda/device/compat/cub/block/block_reduce.cuh>
#include <atomiverse/cuda/device/compat/cub/device/device_reduce.cuh>
#include <atomiverse/cuda/device/compat/cuda/functional.h>
#include <cmath>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <utility>

namespace ATV::cuda::scf
{
namespace
{
/// @brief One IP-ADC request on the converged orbitals of an RHF run.
struct IpAdc final : internal::PostHF
{
    explicit IpAdc(internal::IpRequest wanted) : request(std::move(wanted)) {}
    void prepare(const SCFWorkspace& ws, const internal::UhfBeta* /*beta*/, cuda::Context& ctx, cuda::Frame& frame,
                 bool /*nested*/) override
    {
        device.emplace(ws, request, internal::SolverContext{ctx.stream, frame, 0});
    }
    void evaluate(const SCFWorkspace& ws, cuda::Context& /*ctx*/, cuda::Frame& /*frame*/) override
    {
        if (!device)
            throw std::logic_error("CUDA ADC: evaluate before prepare");
        device->evaluate(ws);
    }
    void release() noexcept override { device.reset(); }

    internal::IpRequest request;
    std::optional<internal::IpAdcDevice> device;
};
} // namespace

cpu::scf::IPADC2Result ADC::ip_adc2(const cpu::Frame& frame, int n_states) const
{
    IpAdc method({0, n_states, {}});
    hf_.run_readonly_(frame, &method);
    return std::move(method.request.result);
}

cpu::scf::IPADC2Result ADC::cvs_ip_adc2(const cpu::Frame& frame, int n_core, int n_states) const
{
    if (n_core < 1)
        throw std::invalid_argument("ADC requires positive n_core");
    IpAdc method({n_core, n_states, {}});
    hf_.run_readonly_(frame, &method);
    return std::move(method.request.result);
}

namespace internal
{
namespace
{
using Space = ATV::scf::internal::IpAdcSpace;
constexpr int threads = 256;
constexpr int panel = 64;
using Reduce = cub::BlockReduce<double, threads>;

// Layout [a,j,b,i] with a fast. X_i=(2g_iajb-g_ibja)/denom. Half of X^T g plus
// its transpose is the second-order correction.
__global__ void amplitudes(int o, int v, const double* eps, const double* g, double* x, double* terms, int* error)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= o * v * o * v)
        return;
    int a = t % v;
    int j = t / v % o;
    int b = t / (v * o) % v;
    int i = t / (v * o * v);
    double den = eps[i] + eps[j] - eps[o + a] - eps[o + b];
    if (!isfinite(den) || den >= -1e-12)
    {
        atomicExch(error, 1);
        x[t] = terms[t] = 0;
        return;
    }
    double w = (2 * g[t] - g[b + v * (j + o * (a + v * i))]) / den;
    x[t] = w;
    terms[t] = w * g[t];
}

__global__ void pack(Space space, int v, const double* eps, const double* ovoo, const double* raw, double* m,
                     double* coupling, double* diag)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int c = space.core();
    int o = space.occupied();
    int d = space.dimension() - c;
    if (t < c * c)
    {
        int i = t % c;
        int j = t / c;
        m[t] = -0.5 * (raw[t] + raw[j + i * c]) - (i == j ? eps[i] : 0.);
        if (i == j)
            diag[i] = m[t];
    }
    if (t >= d * c)
        return;
    int row = t % d;
    int i = t / d;
    auto [a, j, k] = space.unpack(c + row);
    if (!i)
        diag[c + row] = eps[o + a] - eps[j] - eps[k];
    double direct = ovoo[a + v * (k + o * (i + c * j))];
    double exchange = ovoo[a + v * (j + o * (i + c * k))];
    // sqrt(2I-P) has eigenvalues 1 (symmetric) and sqrt(3) (antisymmetric).
    coupling[t] = -0.5 * ((direct + exchange) + std::numbers::sqrt3 * (direct - exchange));
}

struct Candidate
{
    double energy;
    int row;
};
struct Lower
{
    __device__ Candidate operator()(Candidate a, Candidate b) const
    {
        return a.energy < b.energy || (a.energy == b.energy && a.row < b.row) ? a : b;
    }
};

// Include low 2h1p coordinates even when symmetry decouples them from 1h.
__global__ void seed(int n, int c, int count, const double* diag, double* q)
{
    using Min = cub::BlockReduce<Candidate, threads>;
    __shared__ Min::TempStorage temp;
    __shared__ int selected[panel];
    for (int col = c; col < count; ++col)
    {
        Candidate best{HUGE_VAL, n};
        for (int i = c + threadIdx.x; i < n; i += threads)
        {
            bool used = false;
            for (int j = c; j < col; ++j)
                used |= selected[j] == i;
            if (!used)
                best = Lower{}(best, {diag[i], i});
        }
        auto winner = Min(temp).Reduce(best, Lower{});
        if (!threadIdx.x)
            selected[col] = winner.row;
        __syncthreads();
    }
    for (int t = threadIdx.x; t < n * count; t += threads)
    {
        int j = t / n;
        q[t] = static_cast<double>(t % n == (j < c ? j : selected[j]));
    }
}

__global__ void diagonal(int n, int c, int width, const double* diag, const double* q, double* aq)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n * width && t % n >= c)
        aq[t] += diag[t % n] * q[t];
}

// Zero columns represent locked or dependent directions. Exclude them from
// the low spectrum without resizing the preconfigured Jacobi problem.
__global__ void pad(int m, const int* active, double* projected)
{
    int i = threadIdx.x;
    // The infinity norm bounds the spectrum. Keep padding close enough
    // that it does not dominate the relative Jacobi stopping criterion.
    __shared__ Reduce::TempStorage temp;
    __shared__ double bound;
    double sum = 0;
    if (i < m)
    {
        for (int j = 0; j < m; ++j)
            sum += fabs(projected[i + j * m]);
    }
    double largest = Reduce(temp).Reduce(sum, ::cuda::maximum<>{});
    if (!i)
        bound = largest + 1;
    __syncthreads();
    if (i < m && !active[i])
        projected[i * (m + 1)] = bound;
}

// Jacobi sorts the real spectrum. Padded columns sort last and must
// never stand in for missing physical roots. Shift each row in place.
__global__ void select_roots(int m, int roots, const int* active, double* eig, double* vectors, int* state,
                             double* packet)
{
    __shared__ int first;
    if (!threadIdx.x)
    {
        first = 0;
        if (!state[0] && !Space::eligible_root(eig[0]))
        {
            int count = 0;
            for (int i = 0; i < m; ++i)
                count += active[i];
            while (first < count && !Space::eligible_root(eig[first]))
                ++first;
            if (count - first < roots)
            {
                state[0] = -1;
                packet[roots + 1] = -1;
                first = 0;
            }
        }
    }
    __syncthreads();
    if (!first)
        return;
    for (int row = threadIdx.x; row < m; row += blockDim.x)
    {
        for (int j = 0; j < roots; ++j)
        {
            vectors[row + j * m] = vectors[row + (j + first) * m];
            if (!row)
                eig[j] = eig[j + first];
        }
    }
}

__global__ void residuals(int n, const double* diag, const double* eig, const double* y, double* r, int* state,
                          double* packet)
{
    if (state[0])
        return;
    int j = blockIdx.x;
    __shared__ Reduce::TempStorage temp;
    double sum = 0;
    for (int i = threadIdx.x; i < n; i += threads)
    {
        int t = i + n * j;
        double diff = r[t] - eig[j] * y[t];
        sum += diff * diff;
        double delta = eig[j] - diag[i];
        r[t] = diff / (fabs(delta) < 1e-10 ? copysign(1e-10, delta) : delta);
    }
    double norm2 = Reduce(temp).Sum(sum);
    if (!threadIdx.x)
    {
        state[4 + j] = static_cast<int>(norm2 < 1e-20);
        packet[j + 1] = eig[j];
    }
}

__global__ void check_roots(int roots, int* state, double* packet)
{
    if (state[0])
        return;
    if (state[1] || state[2] || state[3])
    {
        state[0] = -1;
        return;
    }
    for (int i = 0; i < roots; ++i)
    {
        if (!state[4 + i])
            return;
    }
    packet[roots + 1] = 1;
    state[0] = 1;
}

// Two-pass modified Gram-Schmidt. One CTA owns a correction block, so rank
// decisions and dependencies between successive columns stay on device.
__global__ void expand(int n, int used, int roots, double* q, const double* r, const int* state, int* active)
{
    if (state[0])
        return;
    __shared__ Reduce::TempStorage temp;
    __shared__ double scale;
    for (int j = 0; j < roots; ++j)
    {
        double* x = q + (used + j) * n;
        for (int i = threadIdx.x; i < n; i += threads)
            x[i] = state[4 + j] ? 0 : r[i + n * j];
        __syncthreads();
        for (int pass = 0; pass < 2; ++pass)
        {
            for (int k = 0; k < used + j; ++k)
            {
                const double* b = q + k * n;
                double dot = 0;
                for (int i = threadIdx.x; i < n; i += threads)
                    dot += b[i] * x[i];
                double total = Reduce(temp).Sum(dot);
                if (!threadIdx.x)
                    scale = total;
                __syncthreads();
                for (int i = threadIdx.x; i < n; i += threads)
                    x[i] -= scale * b[i];
                __syncthreads();
            }
        }
        double sum = 0;
        for (int i = threadIdx.x; i < n; i += threads)
            sum += x[i] * x[i];
        double norm2 = Reduce(temp).Sum(sum);
        if (!threadIdx.x)
        {
            active[used + j] = static_cast<int>(norm2 > 1e-24);
            scale = norm2 > 1e-24 ? rsqrt(norm2) : 0;
        }
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += threads)
            x[i] *= scale;
        __syncthreads();
    }
}

__global__ void initialize(int n, int m, int count, double* q, int* active, bool dense)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < m)
        active[t] = static_cast<int>(t < count);
    if (t < n * m && (dense || t >= count * n))
        q[t] = static_cast<double>(dense && t % n == t / n);
}
} // namespace

double* IpAdcDevice::allocate(std::size_t count)
{
    buffers_.push_back(nullptr);
    ATV_CUDA_CHECK(device_malloc(&buffers_.back(), count * sizeof(double)));
    return buffers_.back();
}

IpAdcDevice::IpAdcDevice(const SCFWorkspace& ws, IpRequest& request, SolverContext ctx)
    : request_(request), ctx_(ctx), space_(ws.n_occ, ws.n - ws.n_occ, request.core ? request.core : ws.n_occ)
{
    const int n = ws.n;
    const int o = ws.n_occ;
    const int v = n - o;
    const int c = space_.core();
    const int dim = space_.dimension();
    const int roots = request.roots;
    const bool dense = dim <= EigenSolver::jacobi_limit;
    if (roots < 1 || roots > (request.core ? dim : o) || (!dense && roots > 16))
        throw std::invalid_argument("IP-ADC root count outside supported range");
    if (!ws.C || !ws.ERI || !ws.eig)
        throw std::runtime_error("IP-ADC requires device RHF orbitals and ERIs");
    int m = projected_.n = dense ? dim : panel;
    auto* stream = static_cast<cudaStream_t>(ctx.stream);
    try
    {
        check_blas(cublasCreate(&blas_));
        check_blas(cublasSetStream(blas_, stream));
        constexpr size_t work = 4 * 1024 * 1024;
        check_blas(cublasSetWorkspace(blas_, allocate(work / sizeof(double)), work));
        first_ = allocate(n * n * n);
        second_ = allocate(v * n * n);
        int terms = o * v * o * v;
        ovvo_ = allocate(terms);
        ovoo_ = allocate(v * o * c * o);
        weighted_ = allocate(terms);
        terms_ = allocate(terms);
        matrix_ = allocate(c * c);
        coupling_ = allocate((dim - c) * c);
        diag_ = allocate(dim);
        basis_ = allocate(dim * m);
        action_ = allocate(dim * m);
        ritz_ = allocate(dim * roots);
        residual_ = allocate(dim * roots);
        projected_.H = allocate(m * m);
        projected_.C = allocate(m * m);
        projected_.eig = allocate(m);
        packet_ = allocate(roots + 2);
        status_ = reinterpret_cast<int*>(allocate(4 + roots + m));
        ATV_CUDA_CHECK(cudaMemsetAsync(status_, 0, (4 + roots + m) * sizeof(int), stream));
        ATV_CUDA_CHECK(cudaMemsetAsync(packet_, 0, (roots + 2) * sizeof(double), stream));
        ATV_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&host_), (roots + 2) * sizeof(double), 0));
        ATV_CUDA_CHECK(cub::DeviceReduce::Sum(nullptr, bytes_, terms_, packet_, terms, stream));
        scratch_ = allocate((bytes_ + 7) / 8);
        solver_.build(ctx_, projected_);
    }
    catch (...)
    {
        release();
        throw;
    }
}

IpAdcDevice::~IpAdcDevice() { release(); }
void IpAdcDevice::release() noexcept
{
    solver_.destroy();
    if (blas_)
        cublasDestroy(blas_);
    for (auto* p : buffers_)
        cudaFree(p);
    if (host_)
        cudaFreeHost(host_);
}

void IpAdcDevice::evaluate(const SCFWorkspace& ws)
{
    auto* stream = static_cast<cudaStream_t>(ctx_.stream);
    int n = ws.n;
    int o = ws.n_occ;
    int v = n - o;
    int c = space_.core();
    int dim = space_.dimension();
    int d = dim - c;
    const double one = 1;
    const double zero = 0;
    const auto N = CUBLAS_OP_N;
    const auto T = CUBLAS_OP_T;
    const double* cv = ws.C + o * n;
    const int tile = v * o * v;
    for (int i = 0; i < o; ++i)
    {
        // [nu,lambda,sigma] -> [a,lambda,sigma] -> [a,j,sigma].
        check_blas(cublasDgemv(blas_, T, n, n * n * n, &one, ws.ERI, n, ws.C + i * n, 1, &zero, first_, 1));
        check_blas(cublasDgemm(blas_, T, N, v, n * n, n, &one, cv, n, first_, n, &zero, second_, v));
        check_blas(cublasDgemmStridedBatched(blas_, N, N, v, o, n, &one, second_, v, v * n, ws.C, n, 0, &zero, first_,
                                             v, v * o, n));
        check_blas(cublasDgemm(blas_, N, N, v * o, v, n, &one, first_, v * o, cv, n, &zero, ovvo_ + tile * i, v * o));
        check_blas(
            cublasDgemm(blas_, N, N, v * o, c, n, &one, first_, v * o, ws.C, n, &zero, ovoo_ + v * o * c * i, v * o));
    }
    auto blocks = [](int count) { return (count + threads - 1) / threads; };
    amplitudes<<<blocks(tile * o), threads, 0, stream>>>(o, v, ws.eig, ovvo_, weighted_, terms_, status_ + 1);
    ATV_CUDA_CHECK(cub::DeviceReduce::Sum(scratch_, bytes_, terms_, packet_, tile * o, stream));
    check_blas(cublasDgemm(blas_, T, N, c, c, tile, &one, weighted_, tile, ovvo_, tile, &zero, first_, c));
    pack<<<blocks(d * c), threads, 0, stream>>>(space_, v, ws.eig, ovoo_, first_, matrix_, coupling_, diag_);

    int m = projected_.n;
    int roots = request_.roots;
    bool dense = m == dim;
    int used = dense ? m : std::max(2 * roots, std::min(c + 12, 32));
    int* active = status_ + 4 + roots;
    initialize<<<blocks(dim * m), threads, 0, stream>>>(dim, m, used, basis_, active, dense);
    if (!dense)
        seed<<<1, threads, 0, stream>>>(dim, c + roots <= used ? c : 0, used, diag_, basis_);
    for (int step = 0; step < (dense ? 1 : 48); ++step)
    {
        // [M B^T; B D] Q, with the transformed signs already in M and B.
        check_blas(cublasDgemm(blas_, N, N, c, m, c, &one, matrix_, c, basis_, dim, &zero, action_, dim));
        check_blas(cublasDgemm(blas_, T, N, c, m, d, &one, coupling_, d, basis_ + c, dim, &one, action_, dim));
        check_blas(cublasDgemm(blas_, N, N, d, m, c, &one, coupling_, d, basis_, dim, &zero, action_ + c, dim));
        diagonal<<<blocks(dim * m), threads, 0, stream>>>(dim, c, m, diag_, basis_, action_);
        check_blas(cublasDgemm(blas_, T, N, m, m, dim, &one, basis_, dim, action_, dim, &zero, projected_.H, m));
        if (!dense)
            pad<<<1, threads, 0, stream>>>(m, active, projected_.H);
        solver_.launch(ctx_, projected_, status_ + 2);
        select_roots<<<1, threads, 0, stream>>>(m, roots, active, projected_.eig, projected_.C, status_, packet_);
        check_blas(cublasDgemm(blas_, N, N, dim, roots, m, &one, basis_, dim, projected_.C, m, &zero, ritz_, dim));
        check_blas(cublasDgemm(blas_, N, N, dim, roots, m, &one, action_, dim, projected_.C, m, &zero, residual_, dim));
        residuals<<<roots, threads, 0, stream>>>(dim, diag_, projected_.eig, ritz_, residual_, status_, packet_);
        check_roots<<<1, 1, 0, stream>>>(roots, status_, packet_);
        if (dense)
            break;
        if (used + roots > m)
        {
            used = roots;
            ATV_CUDA_CHECK(
                cudaMemcpyAsync(basis_, ritz_, sizeof(double) * dim * roots, cudaMemcpyDeviceToDevice, stream));
            initialize<<<blocks(dim * m), threads, 0, stream>>>(dim, m, used, basis_, active, false);
        }
        expand<<<1, threads, 0, stream>>>(dim, used, roots, basis_, residual_, status_, active);
        used += roots;
    }
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaMemcpyAsync(host_, packet_, sizeof(double) * (roots + 2), cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (host_[roots + 1] == -1)
        throw std::runtime_error("IP-ADC returned fewer real roots than requested");
    if (host_[roots + 1] != 1 || !std::isfinite(host_[0]))
        throw std::runtime_error("IP-ADC invalid denominator or unconverged eigensolve");
    request_.result.e_corr_mp2_ha = host_[0];
    for (int j = 0; j < roots; ++j)
        request_.result.energy_ev.push_back(host_[j + 1] * units::kHartreeInEv);
}
} // namespace internal
} // namespace ATV::cuda::scf
