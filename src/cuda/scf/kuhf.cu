/// @file cuda/scf/kuhf.cu
/// @brief KUHF with FFT density fitting.
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/kpoint_hf.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/kpoint_jacobi.cuh"
#include "atomiverse/cuda/scf/kuhf.cuh"

#include <algorithm>
#include <atomiverse/cuda/device/compat/cub/device/device_radix_sort.cuh>
#include <atomiverse/cuda/device/compat/cub/device/device_reduce.cuh>
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <atomiverse/cuda/device/compat/cufft.h>
#include <climits>
#include <thrust/complex.h>
#include <utility>

namespace ATV::cuda::scf
{
namespace
{
using Z = thrust::complex<double>;
using ATV::scf::Phase;

struct Result
{
    double energy, electronic, delta;
    int iteration, accepted, failed;
};

// Matrices are column major with stride n*n even at reduced rank.
// AO and pair products are contiguous along the FFT grid.
struct Arrays
{
    int nk, n, g, modes;
    double volume, enuc;
    double *coords, *points, *cj, *ck, *terms, *sum, *eps, *sorted;
    int *rank, *valid, *order, *occ, *snapshot;
    Z *ao, *h, *x, *dm, *f, *j, *ex, *work, *weighted, *source, *phase, *vectors, *tmp, *projected, *coeff;
    Result* result;
};

__global__ void charge_density(Arrays a)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= a.g)
        return;
    double rho = 0;
    for (int k = 0; k < a.nk; k++)
    {
        auto* ao = a.ao + k * a.n * a.g + r;
        auto* d = a.dm + k * a.n * a.n;
        for (int j = 0; j < a.n; j++)
        {
            Z v{};
            for (int i = 0; i < a.n; i++)
            {
                int t = j * a.n + i;
                v += ao[i * a.g] * (d[t] + d[t + a.nk * a.n * a.n]);
            }
            rho += (v * conj(ao[j * a.g])).real();
        }
    }
    a.work[r] = Z(rho / a.nk, 0);
}

__global__ void scale_fft(Z* data, const double* coul, int g, int count)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < count)
        data[t] *= coul[t % g] / g;
}

__global__ void weight_j(Arrays a, int k)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < a.n * a.g)
        a.weighted[t] = a.ao[k * a.n * a.g + t] * a.work[t % a.g].real();
}

__global__ void exchange_source(Arrays a, int k)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= 2 * a.n * a.g)
        return;
    int spin = t / (a.g * a.n);
    int i = t / a.g % a.n;
    int r = t % a.g;
    auto* d = a.dm + (spin * a.nk + k) * a.n * a.n;
    Z v{};
    for (int j = 0; j < a.n; j++)
        v += d[j * a.n + i] * conj(a.ao[(k * a.n + j) * a.g + r]);
    a.source[t] = v;
}

__global__ void phase_shift(Arrays a, int k, int l)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= a.g)
        return;
    double angle = 0;
    for (int i = 0; i < 3; i++)
        angle += a.coords[3 * r + i] * (a.points[3 * l + i] - a.points[3 * k + i]);
    a.phase[r] = Z(cos(angle), sin(angle));
}

__global__ void pair_products(Arrays a, int k, int l)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= a.n * a.n * a.g)
        return;
    int r = t % a.g;
    int i = t / a.g / a.n;
    int j = t / a.g % a.n;
    a.work[t] = conj(a.ao[(k * a.n + i) * a.g + r] * a.phase[r]) * a.ao[(l * a.n + j) * a.g + r];
}

__global__ void contract_pair(Arrays a)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int size = a.n * a.g;
    if (t >= size)
        return;
    int r = t % a.g;
    int i = t / a.g;
    Z alpha{};
    Z beta{};
    for (int j = 0; j < a.n; j++)
    {
        Z v = a.work[(i * a.n + j) * a.g + r];
        alpha += v * a.source[j * a.g + r];
        beta += v * a.source[size + j * a.g + r];
    }
    a.weighted[t] = alpha * a.phase[r];
    a.weighted[size + t] = beta * a.phase[r];
}

__global__ void assemble(Arrays a)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int size = a.nk * a.n * a.n;
    if (t >= 2 * size)
        return;
    int b = t % size;
    int bt = b + (b % a.n - b / a.n % a.n) * (a.n - 1);
    int tr = t - b + bt;
    Z v = (a.j[b] - a.ex[t] + conj(a.j[bt] - a.ex[tr])) * 0.5;
    a.f[t] = a.h[b] + v;
    a.terms[t] = (a.dm[tr] * (a.h[b] + v * 0.5)).real() / a.nk;
}

// One independent small Hermitian matrix per lane. Apply U^H A U,
// U = [c s; -conj(s) c]. A fixed sweep budget avoids host info polling.
__global__ void jacobi(Arrays a)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= 2 * a.nk || a.result->accepted)
        return;
    int n = a.n;
    int m = a.rank[b % a.nk];
    auto* h = a.projected + b * n * n;
    auto* v = a.vectors + b * n * n;
    internal::kpoint_jacobi(h, v, n, m, &a.result->failed);
}

__global__ void spectrum(Arrays a, int spin)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < a.modes)
    {
        int i = a.valid[t] + spin * a.nk * a.n;
        a.eps[t] = a.projected[i * a.n + i % a.n].real();
    }
}
__global__ void occupy(Arrays a, int spin, int count)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < a.modes)
        a.occ[spin * a.nk * a.n + a.order[t]] = static_cast<int>(t < count);
}
__global__ void mask_columns(Arrays a)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < 2 * a.nk * a.n * a.n && !a.occ[t / a.n])
        a.coeff[t] = Z{};
}
__global__ void save_population(Arrays a)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < 2 * a.modes && !a.result->accepted)
        a.snapshot[t] = a.occ[t / a.modes * a.nk * a.n + a.valid[t % a.modes]];
}
__global__ void check_energy(Arrays a, double tol)
{
    auto& r = *a.result;
    if (r.accepted)
        return;
    r.electronic = *a.sum;
    double e = r.electronic + a.enuc;
    r.delta = r.iteration ? fabs(e - r.energy) : HUGE_VAL;
    r.energy = e;
    ++r.iteration;
    if (!isfinite(e))
        r.failed = 1;
    r.accepted = static_cast<int>(r.failed == 0 && r.delta < tol);
}

void require_fft(cufftResult status)
{
    if (status != CUFFT_SUCCESS)
        throw std::runtime_error("KUHF cuFFT error " + std::to_string(status));
}
void require_blas(cublasStatus_t status)
{
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("KUHF cuBLAS error " + std::to_string(status));
}

constexpr int threads = 128;
int blocks(int n) { return (n - 1) / threads + 1; }

struct Engine
{
    Arrays a{};
    int counts[2]{};
    cudaStream_t stream{};
    std::vector<void*> storage;
    cufftHandle jplan{}, kplan{};
    cublasHandle_t blas{};
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    void* scratch{};
    size_t bytes{};
    Engine() = default;
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    ~Engine()
    {
        if (exec)
            cudaGraphExecDestroy(exec);
        if (graph)
            cudaGraphDestroy(graph);
        if (blas)
            cublasDestroy(blas);
        if (jplan)
            cufftDestroy(jplan);
        if (kplan)
            cufftDestroy(kplan);
        for (auto* ptr : storage)
            cudaFree(ptr);
    }
    template <class T>
    void allocate(T*& p, size_t n, const void* data = nullptr)
    {
        ATV_CUDA_CHECK(device_malloc(&p, n * sizeof(T)));
        storage.push_back(p);
        if (data)
        {
            ATV_CUDA_CHECK(cudaMemcpyAsync(p, data, n * sizeof(T), cudaMemcpyHostToDevice, stream));
        }
        else
        {
            ATV_CUDA_CHECK(cudaMemsetAsync(p, 0, n * sizeof(T), stream));
        }
    }

    void plan(cufftHandle& handle, int* mesh, int count)
    {
        require_fft(cufftCreate(&handle));
        require_fft(cufftSetAutoAllocation(handle, 0));
        size_t size = 0;
        require_fft(cufftMakePlanMany(handle, 3, mesh, nullptr, 1, a.g, nullptr, 1, a.g, CUFFT_Z2Z, count, &size));
        require_fft(cufftSetStream(handle, stream));
        if (size)
        {
            char* work = nullptr;
            allocate(work, size);
            require_fft(cufftSetWorkArea(handle, work));
        }
    }

    void open(cpu::scf::internal::KrhfStatic& s, const KUHF& method, cudaStream_t st)
    {
        stream = st;
        counts[0] = method.n_alpha();
        counts[1] = method.n_beta();
        int n = a.n = s.nao;
        int k = a.nk = s.nk;
        int g = a.g = s.ng;
        if (1LL * n * n * g > INT_MAX || 2LL * k * n * n > INT_MAX || 2LL * k * n * g > INT_MAX ||
            1LL * k * k * g > INT_MAX)
            throw std::runtime_error("KUHF grid exceeds device indexing capacity");
        int size = k * n * n;
        a.volume = s.vol;
        a.enuc = s.enuc;
        std::vector<int> valid;
        for (int b = 0; b < k; b++)
        {
            for (int i = 0; i < s.nmo[b]; i++)
                valid.push_back(b * n + i);
        }
        a.modes = static_cast<int>(valid.size());
        allocate(a.valid, a.modes, valid.data());
        allocate(a.rank, k, s.nmo.data());
        allocate(a.coords, 3 * g, s.coords.data());
        allocate(a.points, 3 * k, s.kpts.data());
        allocate(a.cj, g, s.coul_j.data());
        allocate(a.ck, k * k * g, s.coul_k.data());
        std::vector<Z> ao(k * n * g);
        std::vector<Z> h(size);
        std::vector<Z> x(size);
        for (int b = 0; b < k; b++)
        {
            for (int i = 0; i < n; i++)
            {
                for (int r = 0; r < g; r++)
                    ao[(b * n + i) * g + r] = Z(s.ao[(b * g + r) * n + i]);
                for (int j = 0; j < n; j++)
                {
                    h[(b * n + i) * n + j] = Z(s.H[(b * n + j) * n + i]);
                    x[(b * n + i) * n + j] = Z(s.X[(b * n + j) * n + i]);
                }
            }
        }
        allocate(a.ao, ao.size(), ao.data());
        allocate(a.h, size, h.data());
        allocate(a.x, size, x.data());
        allocate(a.dm, 2 * size);
        allocate(a.f, 2 * size);
        allocate(a.j, size);
        allocate(a.ex, 2 * size);
        allocate(a.work, n * n * g);
        allocate(a.weighted, 2 * n * g);
        allocate(a.source, 2 * n * g);
        allocate(a.phase, g);
        allocate(a.vectors, 2 * size);
        allocate(a.tmp, 2 * size);
        allocate(a.projected, 2 * size);
        allocate(a.coeff, 2 * size);
        allocate(a.result, 1);
        allocate(a.terms, 2 * size);
        allocate(a.sum, 1);
        allocate(a.eps, a.modes);
        allocate(a.sorted, a.modes);
        allocate(a.order, a.modes);
        allocate(a.occ, 2 * k * n);
        allocate(a.snapshot, 2 * a.modes);
        size_t sort_bytes = 0;
        ATV_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, a.eps, a.sorted, a.valid, a.order, a.modes,
                                                       0, 64, stream));
        ATV_CUDA_CHECK(cub::DeviceReduce::Sum(nullptr, bytes, a.terms, a.sum, 2 * size, stream));
        bytes = std::max(bytes, sort_bytes);
        char* temp = nullptr;
        allocate(temp, bytes);
        scratch = temp;
        plan(jplan, s.mesh, 1);
        plan(kplan, s.mesh, n * n);
        require_blas(cublasCreate(&blas));
        require_blas(cublasSetStream(blas, stream));
        char* workspace = nullptr;
        constexpr size_t workspace_size = 4 << 20;
        allocate(workspace, workspace_size);
        require_blas(cublasSetWorkspace(blas, workspace, workspace_size));
        // Core guess and warm-up before capture. Fock does not change D.
        diagonalize(a.h);
        density();
        fock();
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Square AO output. Repeated inputs use a zero batch stride.
    void gemm(cublasOperation_t left, cublasOperation_t right, int inner, Z* lhs, int ld, int ls, Z* rhs, int rd,
              int rs, Z* out, int count, double scale = 1, bool add = false) const
    {
        cuDoubleComplex alpha{scale, 0};
        cuDoubleComplex beta{add ? 1. : 0., 0};
        int n = a.n;
        require_blas(cublasZgemmStridedBatched(blas, left, right, n, n, inner, &alpha,
                                               reinterpret_cast<cuDoubleComplex*>(lhs), ld, ls,
                                               reinterpret_cast<cuDoubleComplex*>(rhs), rd, rs, &beta,
                                               reinterpret_cast<cuDoubleComplex*>(out), n, n * n, count));
    }
    void convolve(cufftHandle plan, const double* coul, int count) const
    {
        auto* w = reinterpret_cast<cufftDoubleComplex*>(a.work);
        require_fft(cufftExecZ2Z(plan, w, w, CUFFT_FORWARD));
        scale_fft<<<blocks(count), threads, 0, stream>>>(a.work, coul, a.g, count);
        require_fft(cufftExecZ2Z(plan, w, w, CUFFT_INVERSE));
    }

    void fock() const
    {
        int n = a.n;
        int k = a.nk;
        int g = a.g;
        int s = n * n;
        charge_density<<<blocks(g), threads, 0, stream>>>(a);
        convolve(jplan, a.cj, g);
        for (int i = 0; i < k; i++)
        {
            weight_j<<<blocks(n * g), threads, 0, stream>>>(a, i);
            gemm(CUBLAS_OP_C, CUBLAS_OP_N, g, a.ao + i * n * g, g, 0, a.weighted, g, 0, a.j + i * s, 1, a.volume / g);
        }
        for (int l = 0; l < k; l++)
        {
            exchange_source<<<blocks(2 * n * g), threads, 0, stream>>>(a, l);
            for (int i = 0; i < k; i++)
            {
                phase_shift<<<blocks(g), threads, 0, stream>>>(a, i, l);
                pair_products<<<blocks(s * g), threads, 0, stream>>>(a, i, l);
                convolve(kplan, a.ck + (l * k + i) * g, s * g);
                contract_pair<<<blocks(n * g), threads, 0, stream>>>(a);
                for (int sp = 0; sp < 2; sp++)
                {
                    gemm(CUBLAS_OP_T, CUBLAS_OP_N, g, a.weighted + sp * n * g, g, 0, a.ao + i * n * g, g, 0,
                         a.ex + (sp * k + i) * s, 1, a.volume / g / k, l != 0);
                }
            }
        }
        assemble<<<blocks(2 * k * s), threads, 0, stream>>>(a);
        size_t capacity = bytes;
        ATV_CUDA_CHECK(cub::DeviceReduce::Sum(scratch, capacity, a.terms, a.sum, 2 * k * s, stream));
        save_population<<<blocks(2 * a.modes), threads, 0, stream>>>(a);
    }

    void diagonalize(Z* f) const
    {
        int n = a.n;
        int k = a.nk;
        int s = n * n;
        for (int sp = 0; sp < 2; sp++)
        {
            int off = sp * k * s;
            gemm(CUBLAS_OP_N, CUBLAS_OP_N, n, f + (f == a.h ? 0 : off), n, s, a.x, n, s, a.tmp + off, k);
            gemm(CUBLAS_OP_C, CUBLAS_OP_N, n, a.x, n, s, a.tmp + off, n, s, a.projected + off, k);
        }
        jacobi<<<blocks(2 * k), threads, 0, stream>>>(a);
        for (int sp = 0; sp < 2; sp++)
        {
            int off = sp * k * s;
            gemm(CUBLAS_OP_N, CUBLAS_OP_N, n, a.x, n, s, a.vectors + off, n, s, a.coeff + off, k);
        }
    }
    void density()
    {
        for (int sp = 0; sp < 2; sp++)
        {
            spectrum<<<blocks(a.modes), threads, 0, stream>>>(a, sp);
            size_t capacity = bytes;
            ATV_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(scratch, capacity, a.eps, a.sorted, a.valid, a.order,
                                                           a.modes, 0, 64, stream));
            occupy<<<blocks(a.modes), threads, 0, stream>>>(a, sp, counts[sp]);
        }
        int n = a.n;
        int s = n * n;
        mask_columns<<<blocks(2 * a.nk * s), threads, 0, stream>>>(a);
        gemm(CUBLAS_OP_N, CUBLAS_OP_C, n, a.coeff, n, s, a.coeff, n, s, a.dm, 2 * a.nk);
    }
};

class EnergyDelta final : public cuda::Criterion
{
    double tol_;
    bool accepted_ = false;

  public:
    explicit EnergyDelta(double tol) : tol_(tol) {}
    [[nodiscard]] std::string name() const override { return "kuhf_energy_delta"; }
    [[nodiscard]] bool contributes_to_convergence() const override { return true; }
    /// @brief The decision that the device took for the last iteration.
    void set_accepted(bool accepted) { accepted_ = accepted; }
    void enqueue(Engine& e) const { check_energy<<<1, 1, 0, e.stream>>>(e.a, tol_); }
    Verdict verdict(const cuda::LoopState& /*state*/) override
    {
        return accepted_ ? Verdict::Converged : Verdict::Continue;
    }
};

class Stage final : public cuda::Component
{
    Engine*& engine_;
    Phase phase_;
    const char* name_;
    EnergyDelta& criterion_;

  public:
    Stage(Engine*& engine, Phase phase, const char* name, EnergyDelta& criterion)
        : engine_(engine), phase_(phase), name_(name), criterion_(criterion)
    {
    }
    [[nodiscard]] std::string name() const override { return name_; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    [[nodiscard]] Phase phase() const { return phase_; }
    void launch(const cuda::LaunchContext& ctx) override
    {
        if (!ctx.at(phase_))
            return;
        auto& e = *engine_;
        switch (phase_)
        {
        case Phase::fock:
            e.fock();
            break;
        case Phase::mix:
            break;
        case Phase::diagonalize:
            e.diagonalize(e.a.f);
            break;
        case Phase::density:
            e.density();
            break;
        case Phase::check:
            criterion_.enqueue(e);
            break;
        default:
            break;
        }
    }
};
} // namespace

struct KuhfLoop
{
    Engine* engine = nullptr;
    EnergyDelta criterion;
    Stage stages[ATV::slot_count<Phase>()]{{engine, Phase::fock, "kuhf_fock", criterion},
                                           {engine, Phase::mix, "kuhf_mix", criterion},
                                           {engine, Phase::diagonalize, "kuhf_diagonalize", criterion},
                                           {engine, Phase::density, "kuhf_density", criterion},
                                           {engine, Phase::check, "kuhf_check", criterion}};
    explicit KuhfLoop(double tol) : criterion(tol) {}
};

KUHF::KUHF(cpu::scf::BasisSet basis_in, int alpha, int beta, int charge_in, double tol_in, int max_iter_in)
    : basis_(basis_in), n_alpha_(alpha), n_beta_(beta), charge_(charge_in), tol_(tol_in), max_iter_(max_iter_in),
      loop_(std::make_unique<KuhfLoop>(tol_))
{
    if (!(tol_ > 0) || !std::isfinite(tol_) || max_iter_ < 1)
        throw std::invalid_argument("cuda::scf::KUHF: tol must be finite and > 0, max_iter at least 1");
    for (auto& stage : loop_->stages)
        on(stage.phase()).add_ref(stage);
    add_criterion_ref(loop_->criterion);
    build();
}
// NOLINTNEXTLINE(bugprone-exception-escape): moving a method while its loop dispatches has to end the program
KUHF::KUHF(KUHF&&) noexcept = default;
KUHF::~KUHF() { release_backend_(); }

void KUHF::set_k_points(const ATV::electronic::MonkhorstPack& mesh)
{
    cpu::scf::internal::require_full_mesh(mesh, "cuda::scf::KUHF");
    k_points_ = mesh;
}

void KUHF::release_backend_()
{
    if (loop_)
        loop_->engine = nullptr;
    if (!backend_)
        return;
    backend_->destroy_components();
    backend_->shutdown();
    backend_.reset();
    built_plugins_.clear();
}

void KUHF::solve(cpu::Frame& frame)
{
    // A single replayable iteration has no per-step host admission or
    // polling. Recompile to include mounts made after construction.
    if (criteria_.size() != 1 || criteria_.front() != &loop_->criterion)
        throw std::invalid_argument("KUHF: only kuhf_energy_delta can terminate the device loop");
    build();
    for (const auto& slot : plan().slots)
    {
        auto& stage = loop_->stages[slot.phase];
        for (const auto& op : slot.ops)
        {
            if (op.component != &stage || !op.component->graph_capturable() || op.scheduling != Scheduling::blocking ||
                op.frequency != 0 || op.frequency_phase != 0)
                throw std::invalid_argument("KUHF: unsupported device stage or schedule: " + op.component->name());
        }
        if (slot.ops.size() != 1)
            throw std::invalid_argument("KUHF: expected exactly one " + stage.name());
    }
    auto input = cpu::scf::internal::kuhf_assemble(frame, basis_, k_points_, n_alpha_, n_beta_, charge_);
    try
    {
        setup_pass(frame);
        auto& ctx = backend_->context();
        auto* stream = static_cast<cudaStream_t>(ctx.stream);
        Engine e;
        e.open(input, *this, stream);
        loop_->engine = &e;
        std::vector<int> masks(2 * e.a.modes);
        Result result{};
        ATV_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        try
        {
            for (const auto& slot : plan().slots)
            {
                cuda::LaunchContext lc{ctx, backend_->frame(), slot.phase, 0};
                slot.ops.front().component->launch(lc);
            }
            ATV_CUDA_CHECK(cudaGetLastError());
        }
        catch (...)
        {
            cudaStreamEndCapture(stream, &e.graph);
            throw;
        }
        ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &e.graph));
        ATV_CUDA_CHECK(cudaGraphInstantiate(&e.exec, e.graph, 0));
        ATV_CUDA_CHECK(cudaGraphUpload(e.exec, stream));
        for (int i = 0; i < max_iter_; i++)
            ATV_CUDA_CHECK(cudaGraphLaunch(e.exec, stream));
        ATV_CUDA_CHECK(cudaMemcpyAsync(&result, e.a.result, sizeof(result), cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(
            cudaMemcpyAsync(masks.data(), e.a.snapshot, masks.size() * sizeof(int), cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (result.failed)
            throw std::runtime_error("KUHF: nonfinite energy or Hermitian eigensolver failure");
        metrics_.energy = result.energy * units::kHartreeInEv;
        metrics_.energy_change = result.delta * units::kHartreeInEv;
        loop_->criterion.set_accepted(result.accepted != 0);
        if (poll_criteria_(result.iteration - 1) != Verdict::Converged)
            throw std::runtime_error("KUHF: SCF did not converge in " + std::to_string(max_iter_) + " iterations");
        energy_ha_ = result.energy;
        electronic_ha_ = result.electronic;
        iterations_ = result.iteration;
        occupations_ = std::move(masks);
    }
    catch (...)
    {
        release_backend_();
        throw;
    }
    release_backend_();
}
ATV::electronic::EnergyResult KUHF::calc_energy(const cpu::Frame& frame)
{
    auto scratch =
        units::needs_conversion(frame, "electronic") ? units::convert(frame, "electronic") : cpu::Frame(frame);
    solve(scratch);
    return {energy_ha_, true, iterations_};
}
ATV::electronic::EnergyResult KUHF::calc_energy(cpu::Frame& frame)
{
    if (units::needs_conversion(frame, "electronic"))
    {
        return units::evaluate_in(frame, "electronic", [&](cpu::Frame& native) { return calc_energy(native); });
    }
    solve(frame);
    frame.meta.get(kEnergy) = frame.meta.get(kEnergyElectronic) = energy_ha_ * units::kHartreeInEv;
    return {energy_ha_, true, iterations_};
}
cpu::scf::GradientResult KUHF::calc_forces(cpu::Frame& /*unused*/)
{
    throw std::runtime_error("KUHF: missing kernel kuhf_nuclear_forces");
}
} // namespace ATV::cuda::scf
