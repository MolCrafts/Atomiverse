#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/units/frame.h"
/// @file cuda/scf/uhf.cu
/// @brief cuda::scf::UHF — device unrestricted HF.
///
/// STO-3G l ≤ 1: integrals, both Fock builds, CDIIS, diagonalization,
/// densities, and analytic forces stay on device. Other bases throw and
/// name `launch_eri_sp` / `launch_uhf_forces_sp`.

#ifdef ATV_HAS_HF

#include "atomiverse/cuda/scf/ccsd.cuh"
#include "atomiverse/cuda/scf/internal/npa_device.cuh"
#include "atomiverse/cuda/scf/uhf.cuh"

#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include <array>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/internal/cleanup.h"
#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cpu/scf/basis_data/accessors.h"
#include "atomiverse/cpu/scf/internal/basis_lookup.h"
#include "atomiverse/cpu/scf/scf_guess.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/scf/device_forces.cuh"
#include "atomiverse/cuda/scf/internal/delta_scf.cuh"
#include "atomiverse/cuda/scf/internal/lowdin.cuh"
#include "atomiverse/cuda/scf/internal/mp2_device.cuh"
#include "atomiverse/cuda/scf/internal/nuclear_charges.cuh"
#include "atomiverse/cuda/scf/internal/uhf_scf_cycle.cuh"
#include "atomiverse/cuda/scf/mp2.cuh"

namespace ATV::cuda::scf
{

namespace
{

bool device_sp_sto3g_ok(cpu::scf::BasisSet basis, const int* h_Z, int natm)
{
    if (basis != cpu::scf::BasisSet::STO3G || natm <= 0 || h_Z == nullptr)
        return false;
    int n_prim0 = -1;
    for (int i = 0; i < natm; ++i)
    {
        const int Z = h_Z[i];
        if (!cpu::scf::basis_data::is_sp_sto3g(Z))
            throw std::invalid_argument("cuda::scf::UHF: no s/p STO-3G target for Z=" + std::to_string(Z));
        const int np = cpu::scf::basis_data::sp_sto3g_n_prim(Z);
        if (n_prim0 < 0)
        {
            n_prim0 = np;
        }
        else if (np != n_prim0)
        {
            return false;
        }
    }
    return true;
}

std::unique_ptr<internal::UhfScfCycle> make_device_solver(const int* h_Z, int natm, int n_alpha, int n_beta, int charge,
                                                          double tol, double level_shift)
{
    int zsum = 0;
    for (int i = 0; i < natm; ++i)
        zsum += h_Z[i];
    const int n_elec = zsum - charge;
    if (n_alpha < 0 || n_beta < 0 || n_alpha + n_beta != n_elec)
    {
        throw std::invalid_argument("cuda::scf::UHF: n_alpha + n_beta must equal sum(Z) - charge "
                                    "(n_alpha=" +
                                    std::to_string(n_alpha) + ", n_beta=" + std::to_string(n_beta) +
                                    ", charge=" + std::to_string(charge) + ", sumZ=" + std::to_string(zsum) +
                                    ", n_electrons=" + std::to_string(n_elec) + ").");
    }

    int n_shells = 0;
    int n_ao = 0;
    int n_prim = -1;
    for (int a = 0; a < natm; ++a)
    {
        const auto& shells = cpu::scf::basis_data::sp_sto3g_shells(h_Z[a]);
        if (n_prim < 0)
            n_prim = cpu::scf::basis_data::sp_sto3g_n_prim(h_Z[a]);
        for (const auto& sh : shells)
        {
            ++n_shells;
            n_ao += cpu::scf::basis_data::n_cart_l(sh.l);
        }
    }
    std::vector<double> alpha_mol(static_cast<std::size_t>(n_shells) * static_cast<std::size_t>(n_prim));
    std::vector<double> coeff_mol(alpha_mol.size());
    std::vector<int> L_mol(static_cast<std::size_t>(n_shells));
    std::vector<int> atom_of(static_cast<std::size_t>(n_shells));
    int s = 0;
    for (int a = 0; a < natm; ++a)
    {
        const auto& shells = cpu::scf::internal::normalized_sto3g().at(h_Z[a]).shells;
        for (const auto& sh : shells)
        {
            L_mol[static_cast<std::size_t>(s)] = sh.l;
            atom_of[static_cast<std::size_t>(s)] = a;
            for (int p = 0; p < n_prim; ++p)
            {
                const auto k = static_cast<std::size_t>(s) * n_prim + p;
                alpha_mol[k] = sh.alpha[static_cast<std::size_t>(p)];
                coeff_mol[k] = sh.coeff[static_cast<std::size_t>(p)];
            }
            ++s;
        }
    }
    return std::make_unique<internal::UhfScfCycle>(n_shells, n_ao, n_prim, alpha_mol.data(), coeff_mol.data(),
                                                   L_mol.data(), atom_of.data(), n_alpha, n_beta, tol, level_shift, h_Z,
                                                   natm);
}

__global__ void uhf_add_mat_kernel(prec_t* __restrict__ out, const prec_t* __restrict__ a, const prec_t* __restrict__ b,
                                   int nn)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < nn)
        out[i] = static_cast<prec_t>(static_cast<work_t>(a[i]) + static_cast<work_t>(b[i]));
}

struct UhfEngineSlot
{
    std::unique_ptr<internal::UhfScfCycle> cycle;
    /// Frame of the mounted driver; a new one needs a new workspace.
    const cuda::Frame* frame = nullptr;
};

class UhfStage : public cuda::Component
{
  public:
    using Step = void (internal::UhfScfCycle::*)(void*, cuda::Frame&, int);
    UhfStage(UhfEngineSlot* slot, ATV::scf::Phase phase, const char* stage_name, Step step)
        : slot_(slot), phase_(phase), name_(stage_name), step_(step)
    {
    }
    [[nodiscard]] std::string name() const override { return name_; }
    void launch(const cuda::LaunchContext& ctx) override
    {
        if (!ctx.at(phase_) || !slot_ || !slot_->cycle)
            return;
        (slot_->cycle.get()->*step_)(ctx.runtime.stream, ctx.frame, static_cast<int>(ctx.step));
    }

  private:
    UhfEngineSlot* slot_ = nullptr;
    ATV::scf::Phase phase_ = ATV::scf::Phase::fock;
    const char* name_ = "";
    Step step_ = nullptr;
};

} // namespace

struct UhfLoopState
{
    UhfEngineSlot slot;
    CCSD<UHF>* correlation = nullptr;
    cpu::scf::MomStyle promotion = cpu::scf::MomStyle::Off;
    int from = 0, to = 0;
    cpu::scf::DeltaScfResult result;
    std::vector<double> positions_bohr;
    std::unique_ptr<cpu::scf::SlaterDeterminant> determinant;
    internal::EriPairOrder order;
    bool analyze = false;
    std::shared_ptr<const LowdinOutputs> populations;
    UhfStage fock;
    UhfStage mix;
    UhfStage diag;
    UhfStage density;
    UhfStage check;
    UhfLoopState()
        : fock(&slot, ATV::scf::Phase::fock, "scf_fock_stage", &internal::UhfScfCycle::step_fock),
          mix(&slot, ATV::scf::Phase::mix, "scf_mix_stage", &internal::UhfScfCycle::step_mix),
          diag(&slot, ATV::scf::Phase::diagonalize, "scf_diagonalize_stage", &internal::UhfScfCycle::step_diagonalize),
          density(&slot, ATV::scf::Phase::density, "scf_density_stage", &internal::UhfScfCycle::step_density),
          check(&slot, ATV::scf::Phase::check, "scf_check_stage", &internal::UhfScfCycle::step_check)
    {
    }
};

UHF::UHF(cpu::scf::BasisSet basis_in, int n_alpha_in, int n_beta_in, int charge_in, double tol_in, int max_iter_in,
         double level_shift_in, bool compute_force_in)
    : basis_(basis_in), n_alpha_(n_alpha_in), n_beta_(n_beta_in), charge_(charge_in), tol_(tol_in),
      max_iter_(max_iter_in), level_shift_(level_shift_in), compute_force_(compute_force_in),
      loop_(std::make_unique<UhfLoopState>())
{
    if (!(tol_ > 0) || !std::isfinite(tol_) || max_iter_ < 1 || !std::isfinite(level_shift_))
    {
        throw std::invalid_argument("cuda::scf::UHF: tol must be finite and > 0, max_iter at least 1 and level_shift "
                                    "finite");
    }
    wire_stages_();
}

void UHF::set_lowdin(bool enabled) { loop_->analyze = enabled; }

std::shared_ptr<const LowdinOutputs> UHF::result_handle() const
{
    if (!energy_available_ || !loop_->populations)
        throw std::logic_error("lowdin: call set_lowdin() before standalone run");
    return loop_->populations;
}

UHF::~UHF() { release_engine_(); }

// NOLINTNEXTLINE(bugprone-exception-escape): moving a method while its loop dispatches has to end the program
UHF::UHF(UHF&& other) noexcept
    : cuda::Driver<ATV::scf::Phase>(std::move(other)), basis_(other.basis_), n_alpha_(other.n_alpha_),
      n_beta_(other.n_beta_), charge_(other.charge_), tol_(other.tol_), max_iter_(other.max_iter_),
      level_shift_(other.level_shift_), compute_force_(other.compute_force_), loop_(std::move(other.loop_)),
      energy_ha_(other.energy_ha_), energy_available_(other.energy_available_), iterations_(other.iterations_),
      last_force_device_(other.last_force_device_), last_device_sp_(other.last_device_sp_),
      host_Z_(std::move(other.host_Z_))
{
    other.energy_ha_ = 0.0;
    other.energy_available_ = false;
    other.iterations_ = 0;
    other.compute_force_ = false;
    other.last_force_device_ = false;
    other.last_device_sp_ = false;
}

void UHF::wire_stages_()
{
    this->on(ATV::scf::Phase::fock).add_ref(loop_->fock);
    this->on(ATV::scf::Phase::mix).add_ref(loop_->mix);
    this->on(ATV::scf::Phase::diagonalize).add_ref(loop_->diag);
    this->on(ATV::scf::Phase::density).add_ref(loop_->density);
    this->on(ATV::scf::Phase::check).add_ref(loop_->check);
    this->build();
}

void UHF::cache_host_types(const cpu::Frame& frame)
{
    const int n = frame.nlocal();
    host_Z_.resize(static_cast<std::size_t>(n > 0 ? n : 0));
    if (n <= 0)
        return;
    const auto type = frame.span(kAtom_atomic_number);
    for (int i = 0; i < n; ++i)
        host_Z_[static_cast<std::size_t>(i)] = type[i];
}

const internal::UhfScfCycle& UHF::reference_(void*& stream) const
{
    if (!energy_available_ || !loop_ || !loop_->slot.cycle)
        throw std::runtime_error("TDA<UHF>: converge UHF with calc_energy(frame) first");
    stream = this->backend_->context().stream;
    return *loop_->slot.cycle;
}

void UHF::release_engine_()
{
    if (!loop_ || !loop_->slot.cycle)
        return;
    loop_->slot.cycle->destroy();
    loop_->slot.cycle.reset();
    loop_->slot.frame = nullptr;
}

void UHF::release_reference_()
{
    if (loop_->slot.cycle)
    {
        release_engine_();
        // A mounted method borrows the backend of its parent.
        if (this->backend_)
            this->backend_->shutdown();
    }
}

void UHF::shutdown()
{
    this->require_mutable_();
    release_engine_();
    cuda::Driver<ATV::scf::Phase>::shutdown();
}

void UHF::assemble_(cuda::Context& ctx, cuda::Frame& frame)
{
    const int natm = frame.n_atoms();
    if (natm <= 0)
    {
        throw std::invalid_argument("cuda::scf::UHF: device frame has no atoms");
    }
    if (!device_sp_sto3g_ok(basis_, host_Z_.data(), natm))
    {
        throw std::invalid_argument("cuda::scf::UHF: missing kernel launch_eri_sp (and "
                                    "launch_1e_integrals_sp) for this system. Device UHF covers "
                                    "STO-3G with l<=1 on every atom. Use cpu::scf::UHF.");
    }
    release_engine_();
    loop_->slot.frame = &frame;
    loop_->slot.cycle = make_device_solver(host_Z_.data(), natm, n_alpha_, n_beta_, charge_, tol_, level_shift_);
    loop_->order.reserve(ctx.stream);
    loop_->slot.cycle->build(ctx.stream, frame);
}

void UHF::mount_(cuda::Context& ctx, cuda::Frame& frame)
{
    internal::read_atomic_numbers(host_Z_, frame, ctx.stream, "UHF");
    assemble_(ctx, frame);
}

void UHF::assemble_forces_(cuda::Context& ctx, cuda::Frame& frame)
{
    const auto& ws = loop_->slot.cycle->workspace();
    const auto& beta = loop_->slot.cycle->beta();
    auto* stream = static_cast<cudaStream_t>(ctx.stream);
    const bool ready = ws.device_sp_shells && ws.n > 0 && (ws.P != nullptr) && (ws.C != nullptr) &&
                       (ws.eig != nullptr) && (beta.P != nullptr) && (beta.C != nullptr) && (beta.eig != nullptr) &&
                       (ws.d_shell_alpha != nullptr) && (ws.d_shell_atom != nullptr) && (ws.d_shell_L != nullptr) &&
                       (ws.d_ao_shell != nullptr) && (ws.d_ao_cart != nullptr) && (ws.d_atom_pos != nullptr) &&
                       (ws.d_W != nullptr) && (ws.work != nullptr) && (beta.work != nullptr) &&
                       (ws.d_gradient != nullptr) && (frame.atoms.fx != nullptr) && (frame.atoms.fy != nullptr) &&
                       (frame.atoms.fz != nullptr);
    if (!ready)
    {
        throw std::runtime_error("cuda::scf::UHF: missing kernel launch_uhf_forces_sp — the device "
                                 "s/p force workspace is incomplete (P/C/eig/shell maps).");
    }
    const int nn = ws.n * ws.n;
    // The check-stage residual scratch is no longer needed after convergence.
    // Reuse it for total density and beta energy-weighted density.
    prec_t* d_Ptot = ws.work;
    prec_t* d_Wb = beta.work;
    const int threads = 256;
    const int blocks = (nn + threads - 1) / threads;
    uhf_add_mat_kernel<<<blocks, threads, 0, stream>>>(d_Ptot, ws.P, beta.P, nn);
    launch_build_W_uhf(ws.d_W, ws.C, ws.eig, ws.n, ws.n_occ, stream);
    launch_build_W_uhf(d_Wb, beta.C, beta.eig, ws.n, beta.n_occ, stream);
    uhf_add_mat_kernel<<<blocks, threads, 0, stream>>>(ws.d_W, ws.d_W, d_Wb, nn);
    // The analytic gradient is assembled in FP64 and then published to the
    // Frame's fixed-point force columns (overwrite semantics).
    double* d_grad = ws.d_gradient;
    launch_uhf_forces_sp(d_grad, d_grad + ws.natm, d_grad + 2 * ws.natm, d_Ptot, ws.d_W, ws.P, beta.P, ws.d_shell_alpha,
                         ws.d_shell_coeff, ws.d_shell_center, ws.d_shell_atom, ws.d_shell_L, ws.d_ao_shell,
                         ws.d_ao_cart, ws.d_atom_Z, ws.d_atom_pos, ws.n, ws.n_prim, ws.natm, stream);
    cuda::store_forces(frame, d_grad, d_grad + ws.natm, d_grad + 2 * ws.natm, ws.natm, stream);
    ATV_CUDA_CHECK(cudaGetLastError());
    last_force_device_ = true;
    (void)ctx;
}

void UHF::pull_energy_(cuda::Context& ctx, cuda::Frame& frame)
{
    prec_t e_ev = 0;
    if (frame.scalars)
    {
        auto* stream = static_cast<cudaStream_t>(ctx.stream);
        ATV_CUDA_CHECK(cudaMemcpyAsync(&e_ev, &frame.scalars->energy, sizeof(prec_t), cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    energy_ha_ = static_cast<double>(e_ev) / units::kHartreeInEv;
}

void UHF::step_stages_(cuda::Context& ctx, cuda::Frame& frame, int step)
{
    if (this->backend_ && &this->backend_->context() == &ctx && &this->backend_->frame() == &frame)
    {
        // The standalone Backend has an SCF Plan: prepare_run therefore
        // does not perform the MD initial-force walk.
        this->step_once(step);
    }
    else
    {
        this->step_borrowed_(ctx, frame, step);
    }
}

int UHF::drive_loop_(cuda::Context& ctx, cuda::Frame& frame, int budget, bool host_current, MP2* mp2,
                     const cpu::scf::SCFInitialGuess* guess, Populations* populations)
{
    bool complete = false;
    const ATV::detail::ScopeExit guard([this, &ctx, &complete, parent_loop = ctx.loop] {
        ctx.loop = parent_loop;
        // A nested solve keeps its workspace for the next geometry.
        if (!complete)
        {
            release_engine_();
            last_device_sp_ = false;
            last_force_device_ = false;
        }
    });

    last_device_sp_ = false;
    last_force_device_ = false;
    energy_available_ = false;
    loop_->determinant.reset();
    this->status_.reset();
    if (!this->criteria_.empty())
    {
        throw std::invalid_argument("cuda::scf::UHF: the device decides when the SCF ends; set tol and "
                                    "max_iter instead of adding a criterion");
    }
    const bool retrieve = this->backend_ && &this->backend_->context() == &ctx && &this->backend_->frame() == &frame;
    loop_->populations.reset();
    if (loop_->analyze && (!retrieve || !frame.scalars))
        throw std::invalid_argument("lowdin: requires standalone HF retrieval");
    if (host_current)
    {
        assemble_(ctx, frame);
    }
    else if (loop_->slot.frame != &frame)
    {
        mount_(ctx, frame);
    }
    loop_->slot.cycle->refresh(ctx.stream, frame, ctx.host_box, loop_->order,
                               host_current && !loop_->positions_bohr.empty() ? loop_->positions_bohr.data() : nullptr);
    std::optional<internal::NpaDevice> npa;
    if (populations)
    {
        npa.emplace(internal::SolverContext{ctx.stream, frame, 0});
        npa->build(basis_, host_Z_, loop_->slot.cycle->workspace().n);
    }
    const auto& ws = loop_->slot.cycle->workspace();
    const auto& beta = loop_->slot.cycle->beta();
    auto* stream = static_cast<cudaStream_t>(ctx.stream);
    std::optional<internal::MP2Device> correlation;
    if (mp2)
    {
        correlation.emplace().build(ws, mp2->frozen(), mp2->os_scale(), mp2->ss_scale(), mp2->workspace_budget_bytes(),
                                    frame, stream, &beta);
    }
    internal::Lowdin analysis;
    if (loop_->analyze)
        analysis.build(stream, ws, &beta);
    loop_->slot.cycle->begin(ctx.stream);
    if (guess && (guess->has_alpha || guess->has_beta))
    {
        const std::size_t n = ws.n;
        const std::array<std::size_t, 2> shape{n, n};
        if (!guess->has_alpha || !guess->has_beta || guess->P_alpha.shape() != shape || guess->P_beta.shape() != shape)
        {
            throw std::invalid_argument("cuda::scf::MP2: provide both UHF "
                                        "densities with shape [n_AO,n_AO]");
        }
        // AO densities are symmetric, so row and column major layouts coincide.
        ATV_CUDA_CHECK(
            cudaMemcpyAsync(ws.P, guess->P_alpha.data(), n * n * sizeof(double), cudaMemcpyHostToDevice, stream));
        ATV_CUDA_CHECK(
            cudaMemcpyAsync(beta.P, guess->P_beta.data(), n * n * sizeof(double), cudaMemcpyHostToDevice, stream));
    }
    ctx.loop.status = &this->status_;
    ctx.loop.metrics = &this->metrics_;
    this->status_.reset();
    this->metrics_ = ConvergenceMetrics{};

    const int cap = budget > 0 ? budget : max_iter_;
    if (loop_->correlation || loop_->promotion != cpu::scf::MomStyle::Off)
    {
        auto& cycle = *loop_->slot.cycle;
        if (!loop_->correlation && loop_->to >= ws.n)
            throw std::invalid_argument("CUDA delta-SCF: virtual index outside basis");
        internal::DeltaScf delta(ws.n, n_alpha_, n_beta_, loop_->promotion, static_cast<cudaStream_t>(ctx.stream));
        cycle.set_delta(&delta);
        if (loop_->correlation)
        {
            loop_->correlation->solve(ctx, frame, cycle);
        }
        else
        {
            const auto step = [&](int i) { step_stages_(ctx, frame, i); };
            const auto ground = cycle.iterate(frame, cap, step);
            cycle.promote(ctx.stream, loop_->from, loop_->to);
            const auto excited = cycle.iterate(frame, cap, step);
            loop_->determinant = delta.retrieve(ws, beta);
            loop_->result = {ground.energy / units::kHartreeInEv,
                             excited.energy / units::kHartreeInEv,
                             excited.energy - ground.energy,
                             true,
                             excited.iterations,
                             ground.iterations};
            energy_ha_ = loop_->result.e_excited;
            iterations_ = excited.iterations;
        }
        cycle.set_delta(nullptr);
        this->status_.converged = energy_available_ = last_device_sp_ = complete = true;
        return iterations_;
    }
    this->iterations_ = loop_->slot.cycle->iterate(frame, cap, [&](int i) { step_stages_(ctx, frame, i); }).iterations;
    this->status_.converged = true;
    if (!populations && compute_force_ && ctx.exec.forces_requested)
        assemble_forces_(ctx, frame);
    if (npa)
        npa->evaluate(loop_->slot.cycle->workspace(), &loop_->slot.cycle->beta());
    if (retrieve && loop_->analyze)
        analysis.enqueue();
    if (mp2 && correlation)
    {
        correlation->begin(frame, false, stream);
        correlation->evaluate(ws, frame, stream);
        mp2->result_ = correlation->result(stream, energy_ha_);
    }
    else if (retrieve)
    {
        pull_energy_(ctx, frame);
    }
    if (retrieve && loop_->analyze)
        loop_->populations = analysis.result();
    if (npa)
        *populations = npa->result();
    energy_available_ = retrieve;
    last_device_sp_ = true;
    complete = true;
    return iterations_;
}

void UHF::build_on(cuda::Context& ctx, cuda::Frame& frame)
{
    release_reference_();
    this->build_borrowed_(ctx, frame);
    mount_(ctx, frame);
}

BigInt UHF::run_nested_erased(cuda::Context& ctx, cuda::Frame& frame, BigInt budget)
{
    return drive_loop_(ctx, frame, ATV::detail::iteration_cap(budget));
}

void UHF::destroy_on(cuda::Context& ctx, cuda::Frame& frame)
{
    release_engine_();
    this->destroy_borrowed_(ctx, frame);
}

const cpu::scf::SlaterDeterminant& UHF::determinant() const
{
    if (!energy_available_ || !loop_->determinant)
        throw std::logic_error("CUDA UHF: no successful delta-SCF determinant");
    return *loop_->determinant;
}

cpu::scf::DeltaScfResult UHF::delta_scf(cpu::Frame& frame, int from, int to, cpu::scf::MomStyle style)
{
    using cpu::scf::MomStyle;
    energy_available_ = last_device_sp_ = last_force_device_ = false;
    iterations_ = 0;
    this->status_.reset();
    loop_->determinant.reset();
    if ((style != MomStyle::IMOM && style != MomStyle::MOM) || from < 0 || from >= n_alpha_ || to < n_alpha_)
    {
        throw std::invalid_argument("CUDA delta-SCF requires MOM or IMOM and "
                                    "an occupied to virtual alpha promotion");
    }
    const ATV::detail::ScopeExit reset([&state = *loop_] {
        state.promotion = MomStyle::Off;
        state.positions_bohr.clear();
    });
    loop_->promotion = style;
    loop_->from = from;
    loop_->to = to;
    // Electronic evaluation publishes energies only. Device retrieval can
    // round coordinates and velocities to the classical storage precision.
    cpu::Frame work(frame);
    calc_energy(work);
    frame.meta.get(kEnergy) = work.meta.get(kEnergy);
    frame.meta.get(kEnergyElectronic) = work.meta.get(kEnergyElectronic);
    return loop_->result;
}

void UHF::ground_state_(cpu::Frame& frame, CCSD<UHF>& correlation)
{
    const ATV::detail::ScopeExit reset([&state = *loop_] {
        state.correlation = nullptr;
        state.positions_bohr.clear();
    });
    loop_->correlation = &correlation;
    calc_energy(frame);
}

ATV::electronic::EnergyResult UHF::calc_energy(cpu::Frame& frame)
{
    run_(frame, nullptr);
    return {energy(), converged(), iterations_};
}

ATV::electronic::EnergyResult UHF::calc_energy(const cpu::Frame& frame)
{
    cpu::Frame scratch(frame);
    return calc_energy(scratch);
}

void UHF::run_(cpu::Frame& frame, Populations* populations)
{
    energy_available_ = false;
    if (ATV::units::needs_conversion(frame, "electronic"))
    {
        ATV::units::evaluate_in(frame, "electronic", [&](cpu::Frame& native) { run_(native, populations); });
        return;
    }
    solve_(frame, nullptr, nullptr, populations);
}

void UHF::solve_(cpu::Frame& frame, MP2* mp2, const cpu::scf::SCFInitialGuess* guess, Populations* populations)
{
    energy_available_ = false;
    release_reference_();
    cache_host_types(frame);
    if constexpr (kPrecisionMode == PrecisionMode::Single)
    {
        // Single-mode classical coordinates have no correction column.
        // Pack the electronic geometry before that lossy upload.
        if (loop_->correlation || loop_->promotion != cpu::scf::MomStyle::Off)
        {
            auto& positions = loop_->positions_bohr;
            positions.resize(3 * frame.nlocal());
            // The integrals see the molecule whole; the Frame keeps its coordinates.
            cpu::Frame whole(frame);
            const cpu::internal::OpenPositions open(whole);
            auto x = whole.span(kAtom_x);
            auto y = whole.span(kAtom_y);
            auto z = whole.span(kAtom_z);
            for (size_t i = 0; i < frame.nlocal(); ++i)
            {
                positions[3 * i] = x[i] * units::kAngstromInBohr;
                positions[3 * i + 1] = y[i] * units::kAngstromInBohr;
                positions[3 * i + 2] = z[i] * units::kAngstromInBohr;
            }
        }
    }
    try
    {
        this->setup_pass(frame);
        if (mp2)
            this->backend_->context().exec.forces_requested = false;
        drive_loop_(this->backend_->context(), this->backend_->frame(), max_iter_, /*host_current=*/true, mp2, guess,
                    populations);
        if (loop_->correlation)
        {
            // CC retrieved its pinned scalar packet. No Frame columns or live
            // SCF scalars belong to the accepted result.
            this->backend_->destroy_components();
            this->backend_->shutdown();
            this->built_plugins_.clear();
            return;
        }
        const bool promoted = loop_->promotion != cpu::scf::MomStyle::Off;
        if (promoted || mp2 || populations)
        {
            release_engine_();
            this->teardown_pass(frame, false);
            if (promoted)
                frame.meta.get(kEnergy) = frame.meta.get(kEnergyElectronic) = energy_ha_ * units::kHartreeInEv;
        }
        else
        {
            // Standalone response borrows the converged orbitals and ERIs.
            // Defer backend shutdown until replacement or destruction.
            this->backend_->retrieve(frame, compute_force_);
            this->backend_->destroy_components();
            this->built_plugins_.clear();
        }
    }
    catch (...)
    {
        release_engine_();
        energy_available_ = false;
        // Failed device candidates must never overwrite the host Frame.
        // Preserve the original failure even if resource teardown also fails.
        if (this->backend_)
        {
            ATV::detail::cleanup("cuda::scf::UHF", [&] {
                this->backend_->sync();
                this->backend_->destroy_components();
            });
            ATV::detail::cleanup("cuda::scf::UHF", [&] { this->backend_->shutdown(); });
            this->backend_.reset();
            this->built_plugins_.clear();
        }
        throw;
    }
}

cpu::scf::GradientResult UHF::calc_forces(cpu::Frame& frame)
{
    const bool prev = compute_force_;
    compute_force_ = true;
    try
    {
        calc_energy(frame);
    }
    catch (...)
    {
        compute_force_ = prev;
        throw;
    }
    compute_force_ = prev;
    const int natm = frame.nlocal();
    xt::xtensor<double, 2> f = xt::zeros<double>(std::array<std::size_t, 2>{static_cast<std::size_t>(natm), 3});
    auto fx = frame.span(kAtom_fx);
    auto fy = frame.span(kAtom_fy);
    auto fz = frame.span(kAtom_fz);
    for (int A = 0; A < natm; ++A)
    {
        f(A, 0) = static_cast<double>(fx[A]);
        f(A, 1) = static_cast<double>(fy[A]);
        f(A, 2) = static_cast<double>(fz[A]);
    }
    const auto e_ev = static_cast<double>(frame.meta.get(kEnergy));
    return cpu::scf::GradientResult{std::move(f), e_ev};
}

} // namespace ATV::cuda::scf

#endif
