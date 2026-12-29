#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/scf/internal/cartesian_shell_pack.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/lsda_grid.cuh"
#include "atomiverse/cuda/scf/internal/rhf_scf_cycle.cuh"
#include "atomiverse/cuda/scf/internal/uhf_guess.cuh"
#include "atomiverse/cuda/scf/rks.cuh"
#include <atomiverse/cuda/device/compat/cub/block/block_reduce.cuh>
#include <climits>
#include <cmath>
#include <numeric>
#include <optional>

namespace ATV::cuda::scf
{
namespace
{
using ATV::scf::Phase;
using cpu::scf::BasisSet;
using internal::SolverContext;
struct Result
{
    double energy, count, exc;
    int iteration, error;
    bool polishing;
};
void require_blas(cublasStatus_t status)
{
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("RKS cuBLAS failure " + std::to_string(static_cast<int>(status)));
}
constexpr int threads = 256;
using Sum = cub::BlockReduce<double, threads>;

// The Coulomb and XC matrices are still physical here. CDIIS may subsequently
// overwrite work, so reduce the energy before handing it to the mixer.
__global__ void physical_fock(SCFWorkspace w, const double* v, double* energy)
{
    double sum = 0;
    for (int i = threadIdx.x; i < w.n * w.n; i += threads)
    {
        double j = w.P_old[i];
        w.work[i] = w.Hcore[i] + j + v[i];
        sum += w.P[i] * (w.Hcore[i] + 0.5 * j);
    }
    __shared__ Sum::TempStorage temp;
    double e = Sum(temp).Sum(sum);
    if (!threadIdx.x)
        *energy = e + *w.d_V_nuc;
}

// A candidate must survive a full unmixed density update. The second
// physical build supplies all three observables at that same density.
__global__ void criterion(Result* result, const double* totals, const double* error, int nn, int step, double tol,
                          double grad)
{
    if (result->iteration || result->error)
        return;
    double sum = 0;
    for (int i = threadIdx.x; i < nn; i += threads)
        sum += error[i] * error[i];
    __shared__ Sum::TempStorage temp;
    double norm2 = Sum(temp).Sum(sum);
    if (threadIdx.x)
        return;
    double energy = totals[2] + totals[1];
    if (!isfinite(energy) || !isfinite(norm2) || !isfinite(totals[0]))
    {
        result->error = 1;
        return;
    }
    bool candidate = step > 0 && fabs(energy - result->energy) < tol && norm2 < grad * grad;
    if (candidate && result->polishing)
        result->iteration = step;
    result->polishing = candidate;
    result->energy = energy;
    result->count = totals[0];
    result->exc = totals[1];
}
__global__ void select_fock(const Result* result, SCFWorkspace w)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < w.n * w.n && (result->polishing || result->error))
        w.H[i] = w.P_old[i];
}
__global__ void advance(Result* result, const int* info, SCFWorkspace w)
{
    if (result->iteration)
        return;
    if (info[0] || info[1])
    {
        if (!threadIdx.x && !blockIdx.x)
            result->error = 2;
        return;
    }
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < w.n * w.n)
        w.P[i] = w.P_old[i];
}
} // namespace

struct RKS::Cycle
{
    SolverContext ctx;
    SCFWorkspace w;
    internal::RHFFockDevice integrals;
    internal::EriPairOrder order;
    internal::DIISMixer mixer{8, 1};
    internal::EigenSolver solver;
    internal::LsdaGrid grid;
    std::optional<internal::UhfMinaoGuess> guess;
    cublasHandle_t blas = nullptr;
    Result *device = nullptr, *host = nullptr;
    double *v = nullptr, *totals = nullptr;
    const int* info = nullptr;
    double tol, grad;
    Cycle(SolverContext context, const cpu::scf::internal::CartesianShellPack& shells, int occ, double tolerance,
          double gradient)
        : ctx(context), integrals(shells.n_shells, shells.n_ao, shells.nprim.front(), shells.alpha.data(),
                                  shells.coeff.data(), shells.L.data(), shells.atom_of.data(), occ),
          tol(tolerance), grad(gradient)
    {
    }
    Cycle(const Cycle&) = delete;
    Cycle& operator=(const Cycle&) = delete;
    ~Cycle()
    {
        solver.destroy();
        mixer.destroy();
        integrals.destroy(w);
        internal::free_workspace_device(w);
        if (blas)
            cublasDestroy(blas);
        cudaFree(device);
        cudaFree(v);
        cudaFree(totals);
        if (host)
            cudaFreeHost(host);
    }
    void setup(const Box& box, const int* z, const cpu::scf::native::Atom* atoms)
    {
        auto* stream = static_cast<cudaStream_t>(ctx.stream);
        order.reserve(stream);
        ATV_CUDA_CHECK(device_malloc(&device, sizeof(Result)));
        ATV_CUDA_CHECK(cudaMemsetAsync(device, 0, sizeof(Result), stream));
        integrals.build(ctx, w);
        integrals.refresh(ctx, box, w, order, nullptr, &device->error);
        mixer.build(ctx, w);
        solver.build(ctx, w);
        require_blas(cublasCreate(&blas));
        require_blas(cublasSetStream(blas, stream));
        ATV_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&host), sizeof(Result)));
        ATV_CUDA_CHECK(device_malloc(&v, w.n * w.n * sizeof(double)));
        ATV_CUDA_CHECK(device_malloc(&totals, 3 * sizeof(double)));
        grid.build(atoms, w, stream);
        guess.emplace(z, w.natm);
        guess->build(w, stream);
        guess->seed(w, w.P_old, stream, &device->error);
        double one = 1;
        require_blas(cublasDaxpy(blas, w.n * w.n, &one, w.P_old, 1, w.P, 1));
    }
    void launch(Phase phase, int step)
    {
        auto* stream = static_cast<cudaStream_t>(ctx.stream);
        ctx.step = step;
        int n = w.n;
        int nn = n * n;
        int blocks = (nn + threads - 1) / threads;
        double one = 1;
        double zero = 0;
        double two = 2;
        switch (phase)
        {
        case Phase::fock:
            require_blas(cublasDgemv(blas, CUBLAS_OP_N, nn, nn, &one, w.ERI, nn, w.P, 1, &zero, w.P_old, 1));
            grid.integrate(w.P, v, totals, blas, stream);
            physical_fock<<<1, threads, 0, stream>>>(w, v, totals + 2);
            break;
        case Phase::mix:
            mixer.canonicalize(ctx, w);
            ATV_CUDA_CHECK(cudaMemcpyAsync(w.P_old, w.H, nn * sizeof(double), cudaMemcpyDeviceToDevice, stream));
            criterion<<<1, threads, 0, stream>>>(device, totals, mixer.error(), nn, step, tol, grad);
            mixer.step(ctx, w);
            select_fock<<<blocks, threads, 0, stream>>>(device, w);
            break;
        case Phase::diagonalize:
            info = solver.enqueue(ctx, w);
            break;
        case Phase::density:
            require_blas(
                cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, w.n_occ, n, &one, w.X, n, w.C, n, &zero, w.C_prime, n));
            require_blas(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, n, n, w.n_occ, &two, w.C_prime, n, w.C_prime, n,
                                     &zero, w.P_old, n));
            break;
        case Phase::check:
            advance<<<blocks, threads, 0, stream>>>(device, info, w);
            break;
        default:
            break;
        }
        ATV_CUDA_CHECK(cudaGetLastError());
    }
};

struct RKS::Stage : cuda::Component
{
    RKS& owner;
    Phase phase;
    Stage(RKS& method, Phase p) : owner(method), phase(p) {}
    [[nodiscard]] std::string name() const override { return "rks_" + std::to_string(ATV::slot_of(phase)); }
    void launch(const cuda::LaunchContext& ctx) override
    {
        if (ctx.at(phase))
            owner.cycle_->launch(phase, static_cast<int>(ctx.step));
    }
};

RKS::RKS(BasisSet basis, cpu::xc::XCType xc, int charge) : basis_(basis), xc_(xc), charge_(charge)
{
    if (basis != BasisSet::STO3G || xc != cpu::xc::XCType::LSDA)
        throw std::invalid_argument("CUDA RKS requires STO-3G and LSDA");
    for (auto p : {Phase::fock, Phase::mix, Phase::diagonalize, Phase::density, Phase::check})
        this->on(p).add(Stage(*this, p));
    this->build();
}

void RKS::set_convergence(double tol, std::optional<double> residual)
{
    if (!(tol > 0) || !std::isfinite(tol))
        throw std::invalid_argument("cuda::scf::RKS::set_convergence: tol must be finite and > 0");
    if (residual && (!(*residual > 0) || !std::isfinite(*residual)))
        throw std::invalid_argument("cuda::scf::RKS::set_convergence: residual must be finite and > 0");
    tol_ = tol;
    residual_ = residual;
}

void RKS::set_max_iter(int n)
{
    if (n < 1 || n == INT_MAX)
        throw std::invalid_argument("cuda::scf::RKS::set_max_iter: n must be at least 1 and below INT_MAX");
    max_iter_ = n;
}

ATV::electronic::EnergyResult RKS::calc_energy(const cpu::Frame& frame)
{
    cpu::Frame scratch(frame);
    return calc_energy(scratch);
}

ATV::electronic::EnergyResult RKS::calc_energy(cpu::Frame& frame)
{
    iterations_ = 0;
    mutable_outer_status().reset();
    if (units::needs_conversion(frame, "electronic"))
    {
        return units::evaluate_in(frame, "electronic", [&](cpu::Frame& native) { return calc_energy(native); });
    }
    const int na = frame.nlocal();
    if (na <= 0 || na > 215)
        throw std::invalid_argument("CUDA RKS takes 1 to 215 atoms");
    // The integrals see the molecule whole; the Frame keeps its coordinates.
    cpu::Frame whole(frame);
    const cpu::internal::OpenPositions open(whole);
    std::vector<int> z(na);
    std::vector<cpu::scf::native::Atom> atoms(na);
    for (int i = 0; i < na; ++i)
    {
        z[i] = frame.span(kAtom_atomic_number)[i];
        if (!internal::UhfMinaoData::supports(z[i]))
            throw std::invalid_argument("CUDA RKS needs MINAO data for Z=" + std::to_string(z[i]));
        atoms[i] = {z[i],
                    {whole.span(kAtom_x)[i] * units::kAngstromInBohr, whole.span(kAtom_y)[i] * units::kAngstromInBohr,
                     whole.span(kAtom_z)[i] * units::kAngstromInBohr}};
    }
    if (!cpu::scf::internal::sto3g_sp_uniform(BasisSet::STO3G, z.data(), na))
        throw std::invalid_argument("CUDA RKS requires STO-3G s/p shells");
    auto shells = cpu::scf::internal::pack_cartesian_shells(BasisSet::STO3G, z.data(), na);
    const size_t n = shells.n_ao;
    if (n > INT_MAX / n / n / n)
        throw std::overflow_error("CUDA RKS dense ERI index range");
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    ATV_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (n * n * n * n > free_bytes / sizeof(double))
        throw std::runtime_error("CUDA RKS dense ERIs exceed available memory");
    auto electrons = std::accumulate(z.begin(), z.end(), 0LL) - charge_;
    if (electrons <= 0 || electrons % 2 || electrons > 2 * shells.n_ao)
    {
        throw std::invalid_argument("CUDA RKS requires a positive closed-shell "
                                    "occupation within the basis");
    }
    try
    {
        setup_pass(frame);
        auto* stream = static_cast<cudaStream_t>(backend_->context().stream);
        Cycle cycle({stream, backend_->frame(), 0}, shells, static_cast<int>(electrons / 2), tol_, residual_tol());
        cycle.setup(backend_->context().host_box, z.data(), atoms.data());
        cycle_ = &cycle;
        for (int i = 0; i <= max_iter_; ++i)
            backend_->execute_phases(plan(), i, 0, static_cast<int>(plan().slots.size()));
        cycle_ = nullptr;
        ATV_CUDA_CHECK(cudaMemcpyAsync(cycle.host, cycle.device, sizeof(Result), cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        auto result = *cycle.host;
        if (result.error)
            throw std::runtime_error("CUDA RKS numerical failure " + std::to_string(result.error));
        if (!result.iteration)
            throw std::runtime_error("CUDA RKS did not converge within max_iter");
        backend_->destroy_components();
        backend_->shutdown();
        iterations_ = result.iteration;
        mutable_outer_status().converged = true;
        energy_ = result.energy;
        count_ = result.count;
        exc_ = result.exc;
        frame.meta.get(kEnergy) = frame.meta.get(kEnergyElectronic) = energy_ * units::kHartreeInEv;
    }
    catch (...)
    {
        cycle_ = nullptr;
        if (backend_)
        {
            backend_->destroy_components();
            backend_->shutdown();
        }
        throw;
    }
    return {energy_, true, iterations_};
}

double RKS::energy() const
{
    if (!iterations_)
        throw std::logic_error("CUDA RKS requires convergence");
    return energy_;
}
double RKS::grid_electrons() const
{
    if (!iterations_)
        throw std::logic_error("CUDA RKS requires convergence");
    return count_;
}
double RKS::grid_xc_energy() const
{
    if (!iterations_)
        throw std::logic_error("CUDA RKS requires convergence");
    return exc_;
}
} // namespace ATV::cuda::scf
