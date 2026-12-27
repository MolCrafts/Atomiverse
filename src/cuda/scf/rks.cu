#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/cartesian_shell_pack.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/device_integrals.cuh"
#include "atomiverse/cuda/scf/internal/lsda_grid.cuh"
#include "atomiverse/cuda/scf/internal/rhf_scf_cycle.cuh"
#include "atomiverse/cuda/scf/internal/uccsd.cuh"
#include "atomiverse/cuda/scf/internal/uhf_guess.cuh"
#include "atomiverse/cuda/scf/rks.cuh"
#include <atomiverse/cuda/device/compat/cub/block/block_reduce.cuh>
#include <atomiverse/cuda/device/compat/cub/device/device_reduce.cuh>
#include <climits>
#include <cmath>
#include <numeric>

namespace ATV::cuda::scf {
namespace {
using Phase = ATV::scf::Phase;
using cpu::scf::BasisSet;
using internal::SolverContext;
struct Result {
    double energy, count, exc;
    int iterations, failed;
    bool polishing;
};
void require_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("RKS cuBLAS failure "
                                 + std::to_string(int(status)));
}
constexpr int threads = 256;
using Sum = cub::BlockReduce<double, threads>;

// The Coulomb and XC matrices are still physical here. CDIIS may subsequently
// overwrite work, so reduce the energy before handing it to the mixer.
__global__ void physical_fock(SCFWorkspace w, const double* v, double* energy,
                              double* physical, const Result* result) {
    double sum = 0;
    for (int i = blockIdx.x * threads + threadIdx.x; i < w.n * w.n;
         i += threads * gridDim.x) {
        double j = w.P_old[i];
        w.work[i] = w.Hcore[i] + j + v[i];
        if (!result->iterations)
            physical[i] = w.work[i];
        sum += w.P[i] * (w.Hcore[i] + 0.5 * j);
    }
    __shared__ Sum::TempStorage temp;
    double e = Sum(temp).Sum(sum);
    if (!threadIdx.x)
        energy[blockIdx.x] = e + (blockIdx.x == 0 ? *w.d_V_nuc : 0);
}

// An LSDA candidate must survive a full unmixed density update. The second
// physical build supplies all three observables at that same density.
__global__ void squared_error(const double* error, int nn, double* partial) {
    int i = blockIdx.x * threads + threadIdx.x;
    __shared__ Sum::TempStorage temp;
    double x = i < nn ? error[i] : 0;
    double sum = Sum(temp).Sum(x * x);
    if (!threadIdx.x)
        partial[blockIdx.x] = sum;
}
__global__ void criterion(Result* result, const double* totals, int step,
                          double tol, double grad, bool pbe) {
    if (result->iterations || result->failed)
        return;
    double norm2 = totals[3];
    double energy = totals[2] + totals[1];
    if (!isfinite(energy) || !isfinite(norm2) || !isfinite(totals[0])) {
        result->failed = 1;
        return;
    }
    bool candidate =
        step > 0 && fabs(energy - result->energy) < tol && norm2 < grad * grad;
    if (candidate && (pbe || result->polishing))
        result->iterations = step + int(pbe);
    result->polishing = !pbe && candidate;
    result->energy = energy;
    result->count = totals[0];
    result->exc = totals[1];
}
__global__ void select_fock(const Result* result, SCFWorkspace w) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < w.n * w.n && (result->polishing || result->failed))
        w.H[i] = w.P_old[i];
}
__global__ void advance(Result* result, const int* info, SCFWorkspace w,
                        int step) {
    if (result->iterations && result->iterations <= step)
        return;
    if (info[0] || info[1]) {
        if (!threadIdx.x && !blockIdx.x)
            result->failed = 2;
        return;
    }
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < w.n * w.n)
        w.P[i] = w.P_old[i];
}
} // namespace

struct RKS::Cycle {
    SolverContext ctx;
    SCFWorkspace w;
    internal::RHFFockDevice integrals;
    internal::EriPairOrder order;
    internal::DIISMixer mixer{8, 1};
    internal::EigenSolver solver;
    internal::LsdaGrid grid;
    cublasHandle_t blas = nullptr;
    Result *device = nullptr, *host = nullptr;
    double *v = nullptr, *totals = nullptr;
    const int* info = nullptr;
    double *partial = nullptr, *physical = nullptr;
    void* scratch = nullptr;
    size_t bytes = 0;
    double tol, grad;
    bool gga = false;
    Cycle(SolverContext context,
          const cpu::scf::internal::CartesianShellPack& shells, int occ,
          double tolerance, double gradient)
        : ctx(context),
          integrals(shells.n_shells, shells.n_ao, shells.nprim.front(),
                    shells.alpha.data(), shells.coeff.data(), shells.L.data(),
                    shells.atom_of.data(), occ),
          tol(tolerance), grad(gradient) {}
    ~Cycle() {
        solver.destroy(ctx, w);
        mixer.destroy(ctx, w);
        integrals.destroy(ctx, w);
        internal::free_workspace_device(w);
        if (blas)
            cublasDestroy(blas);
        cudaFree(device);
        cudaFree(v);
        cudaFree(partial);
        cudaFree(physical);
        cudaFree(scratch);
        cudaFree(totals);
        if (host)
            cudaFreeHost(host);
    }
    void setup(const int* z, const cpu::scf::native::Atom* atoms, bool pbe) {
        auto stream = static_cast<cudaStream_t>(ctx.stream);
        order.reserve(stream);
        integrals.build(ctx, w, order);
        mixer.build(ctx, w);
        solver.build(ctx, w);
        require_blas(cublasCreate(&blas));
        require_blas(cublasSetStream(blas, stream));
        ATV_CUDA_CHECK(device_malloc(&device, sizeof(Result)));
        ATV_CUDA_CHECK(
            cudaMallocHost(reinterpret_cast<void**>(&host), sizeof(Result)));
        ATV_CUDA_CHECK(cudaMemsetAsync(device, 0, sizeof(Result), stream));
        ATV_CUDA_CHECK(device_malloc(&v, w.n * w.n * sizeof(double)));
        ATV_CUDA_CHECK(device_malloc(&totals, 4 * sizeof(double)));
        int blocks = (w.n * w.n + threads - 1) / threads;
        ATV_CUDA_CHECK(device_malloc(&physical, w.n * w.n * sizeof(double)));
        ATV_CUDA_CHECK(device_malloc(&partial, blocks * sizeof(double)));
        ATV_CUDA_CHECK(cub::DeviceReduce::Sum(nullptr, bytes, partial, totals,
                                              blocks, stream));
        ATV_CUDA_CHECK(device_malloc(&scratch, bytes));
        gga = pbe;
        grid.build(atoms, w, stream, pbe);
        internal::UhfMinaoGuess guess(z, w.natm);
        guess.build(w, stream);
        guess.seed(w, w.P_old, stream);
        double one = 1;
        require_blas(cublasDaxpy(blas, w.n * w.n, &one, w.P_old, 1, w.P, 1));
    }
    void launch(Phase phase, int step) {
        auto stream = static_cast<cudaStream_t>(ctx.stream);
        ctx.step = step;
        int n = w.n, nn = n * n, blocks = (nn + threads - 1) / threads;
        double one = 1, zero = 0, two = 2;
        switch (phase) {
        case Phase::fock:
            require_blas(cublasDgemv(blas, CUBLAS_OP_N, nn, nn, &one, w.ERI, nn,
                                     w.P, 1, &zero, w.P_old, 1));
            grid.integrate(w.P, v, totals, blas, stream);
            physical_fock<<<blocks, threads, 0, stream>>>(w, v, partial,
                                                          physical, device);
            ATV_CUDA_CHECK(cub::DeviceReduce::Sum(scratch, bytes, partial,
                                                  totals + 2, blocks, stream));
            break;
        case Phase::mix:
            mixer.canonicalize(ctx, w);
            ATV_CUDA_CHECK(cudaMemcpyAsync(w.P_old, w.H, nn * sizeof(double),
                                           cudaMemcpyDeviceToDevice, stream));
            squared_error<<<blocks, threads, 0, stream>>>(mixer.error(), nn,
                                                          partial);
            ATV_CUDA_CHECK(cub::DeviceReduce::Sum(scratch, bytes, partial,
                                                  totals + 3, blocks, stream));
            criterion<<<1, 1, 0, stream>>>(device, totals, step, tol, grad,
                                           gga);
            mixer.step(ctx, w);
            select_fock<<<blocks, threads, 0, stream>>>(device, w);
            break;
        case Phase::diagonalize:
            info = solver.enqueue(ctx, w);
            break;
        case Phase::density:
            require_blas(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, w.n_occ,
                                     n, &one, w.X, n, w.C, n, &zero, w.C_prime,
                                     n));
            require_blas(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, n, n,
                                     w.n_occ, &two, w.C_prime, n, w.C_prime, n,
                                     &zero, w.P_old, n));
            break;
        case Phase::check:
            advance<<<blocks, threads, 0, stream>>>(device, info, w, step);
            break;
        default:
            break;
        }
        ATV_CUDA_CHECK(cudaGetLastError());
    }
};

struct RKS::Stage : cuda::Component {
    RKS& owner;
    Phase phase;
    Stage(RKS& method, Phase p) : owner(method), phase(p) {}
    std::string name() const override {
        return "rks_" + std::to_string(ATV::slot_of(phase));
    }
    void launch(const cuda::LaunchContext& ctx) override {
        if (ctx.at(phase))
            owner.cycle_->launch(phase, ctx.step);
    }
};

RKS::RKS(BasisSet basis, cpu::xc::XCType xc, int charge)
    : basis(basis), xc(xc), charge(charge) {
    if (basis != BasisSet::STO3G
        || (xc != cpu::xc::XCType::LSDA && xc != cpu::xc::XCType::PBE))
        throw std::invalid_argument("CUDA RKS requires STO-3G and LSDA or PBE");
    for (auto p : {Phase::fock, Phase::mix, Phase::diagonalize, Phase::density,
                   Phase::check})
        this->on(p).add(Stage(*this, p));
    this->build();
}

void RKS::run(cpu::Frame& frame) { solve(frame, nullptr); }
cpu::scf::GradientResult RKS::forces(cpu::Frame& frame) {
    if (xc != cpu::xc::XCType::PBE)
        throw std::invalid_argument("CUDA RKS forces require PBE");
    cpu::scf::GradientResult result;
    solve(frame, &result);
    return result;
}
void RKS::solve(cpu::Frame& frame, cpu::scf::GradientResult* gradient) {
    iterations_ = 0;
    mutable_outer_status().reset();
    if (units::needs_conversion(frame, "electronic")) {
        units::evaluate_in(frame, "electronic", [&](cpu::Frame& native) {
            solve(native, gradient);
        });
        return;
    }
    const int na = frame.nlocal();
    if (na <= 0 || na > 215 || max_iter < 1 || max_iter >= INT_MAX
        || !std::isfinite(tol) || tol <= 0 || !std::isfinite(conv_tol_grad)
        || conv_tol_grad == 0)
        throw std::invalid_argument(
            "Invalid CUDA RKS size or convergence settings");
    std::vector<int> z(na);
    std::vector<cpu::scf::native::Atom> atoms(na);
    for (int i = 0; i < na; ++i) {
        z[i] = frame.span(kAtom_atomic_number)[i];
        if (!internal::UhfMinaoData::supports(z[i]))
            throw std::invalid_argument("CUDA RKS needs MINAO data for Z="
                                        + std::to_string(z[i]));
        atoms[i] = {z[i],
                    {frame.span(kAtom_x)[i] * units::kAngstromInBohr,
                     frame.span(kAtom_y)[i] * units::kAngstromInBohr,
                     frame.span(kAtom_z)[i] * units::kAngstromInBohr}};
    }
    if (!cpu::scf::internal::sto3g_sp_uniform(BasisSet::STO3G, z.data(), na))
        throw std::invalid_argument("CUDA RKS requires STO-3G s/p shells");
    auto shells = cpu::scf::internal::pack_cartesian_shells(BasisSet::STO3G,
                                                            z.data(), na);
    const size_t n = shells.n_ao;
    if (n > INT_MAX / n / n / n)
        throw std::overflow_error("CUDA RKS dense ERI index range");
    size_t free_bytes, total_bytes;
    ATV_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (n * n * n * n > free_bytes / sizeof(double))
        throw std::runtime_error("CUDA RKS dense ERIs exceed available memory");
    auto electrons = std::accumulate(z.begin(), z.end(), 0LL) - charge;
    if (electrons <= 0 || electrons % 2 || electrons > 2 * shells.n_ao)
        throw std::invalid_argument("CUDA RKS requires a positive closed-shell "
                                    "occupation within the basis");
    try {
        setup_pass(frame);
        auto stream = static_cast<cudaStream_t>(backend_->context().stream);
        Cycle cycle({stream, backend_->frame(), 0}, shells, electrons / 2, tol,
                    conv_tol_grad < 0 ? sqrt(tol) : conv_tol_grad);
        cycle.setup(z.data(), atoms.data(), xc == cpu::xc::XCType::PBE);
        internal::UccsdWindow<Result> window(stream);
        std::vector<double> raw(gradient ? 3 * na : 0);
        cycle_ = &cycle;
        const int last = max_iter - int(cycle.gga);
        for (int i = 0; i <= last && window.next();) {
            for (int k = 0; k < 4 && i <= last; ++k, ++i)
                backend_->execute_phases(plan(), i, 0, plan().slots.size());
            window.publish(cycle.device);
        }
        cycle_ = nullptr;
        if (gradient) {
            auto& w = cycle.w;
            // Spin-summed idempotent P gives W = P F P / 2.
            double one = 1, half = 0.5, zero = 0;
            require_blas(cublasDgemm(cycle.blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n,
                                     n, &one, w.P, n, cycle.physical, n, &zero,
                                     w.P_old, n));
            require_blas(cublasDgemm(cycle.blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n,
                                     n, &half, w.P_old, n, w.P, n, &zero, w.d_W,
                                     n));
            auto g = w.d_gradient;
            launch_rhf_forces_sp(g, g + na, g + 2 * na, w.P, w.d_W,
                                 w.d_shell_alpha, w.d_shell_coeff,
                                 w.d_shell_center, w.d_shell_atom, w.d_shell_L,
                                 w.d_ao_shell, w.d_ao_cart, w.d_atom_Z,
                                 w.d_atom_pos, w.n, w.n_prim, na, stream, true);
            // Like CPU DensityStage, PBE accepts the mixed occupied projector
            // and semicanonicalizes with the preceding physical Fock.
            cycle.grid.integrate(w.P, cycle.v, cycle.totals, cycle.blas,
                                 stream);
            cycle.grid.gradient(w, cycle.blas, stream);
            ATV_CUDA_CHECK(cudaMemcpyAsync(raw.data(), g,
                                           raw.size() * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream));
        }
        ATV_CUDA_CHECK(cudaMemcpyAsync(cycle.host, cycle.device, sizeof(Result),
                                       cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        auto result = *cycle.host;
        if (result.failed)
            throw std::runtime_error("CUDA RKS numerical failure "
                                     + std::to_string(result.failed));
        if (!result.iterations)
            throw std::runtime_error(
                "CUDA RKS did not converge within max_iter");
        if (gradient) {
            xt::xtensor<double, 2> values = xt::zeros<double>({na, 3});
            for (int a = 0; a < na; ++a)
                for (int d = 0; d < 3; ++d)
                    values(a, d) = raw[d * na + a];
            *gradient = cpu::scf::GradientResult(cpu::scf::FromHartreeBohr{},
                                                 values, result.energy);
            for (int a = 0; a < na; ++a) {
                frame.span(kAtom_fx)[a] = gradient->forces(a, 0);
                frame.span(kAtom_fy)[a] = gradient->forces(a, 1);
                frame.span(kAtom_fz)[a] = gradient->forces(a, 2);
            }
        }
        backend_->destroy_components();
        backend_->shutdown();
        iterations_ = result.iterations;
        mutable_outer_status().converged = true;
        energy_ = result.energy;
        count_ = result.count;
        exc_ = result.exc;
        frame.meta.get(kEnergy) = frame.meta.get(kEnergyElectronic) =
            energy_ * units::kHartreeInEv;
    } catch (...) {
        cycle_ = nullptr;
        if (backend_) {
            backend_->destroy_components();
            backend_->shutdown();
        }
        throw;
    }
}

double RKS::energy() const {
    if (!iterations_)
        throw std::logic_error("CUDA RKS requires convergence");
    return energy_;
}
double RKS::grid_electrons() const {
    if (!iterations_)
        throw std::logic_error("CUDA RKS requires convergence");
    return count_;
}
double RKS::grid_xc_energy() const {
    if (!iterations_)
        throw std::logic_error("CUDA RKS requires convergence");
    return exc_;
}
} // namespace ATV::cuda::scf
