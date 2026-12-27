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
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cpu/scf/basis_data/accessors.h"
#include "atomiverse/cpu/scf/internal/basis_lookup.h"
#include "atomiverse/cpu/scf/scf_guess.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/scf/device_integrals.cuh"
#include "atomiverse/cuda/scf/internal/delta_scf.cuh"
#include "atomiverse/cuda/scf/internal/lowdin.cuh"
#include "atomiverse/cuda/scf/internal/mp2_device.cuh"
#include "atomiverse/cuda/scf/internal/nuclear_identity.cuh"
#include "atomiverse/cuda/scf/internal/uhf_scf_cycle.cuh"
#include "atomiverse/cuda/scf/mp2.cuh"

namespace ATV {
namespace cuda {
namespace scf {

namespace {

bool device_sp_sto3g_ok(cpu::scf::BasisSet basis, const int* h_Z, int natm) {
    if (basis != cpu::scf::BasisSet::STO3G || natm <= 0 || h_Z == nullptr)
        return false;
    int n_prim0 = -1;
    for (int i = 0; i < natm; ++i) {
        const int Z = h_Z[i];
        if (!cpu::scf::basis_data::is_sp_sto3g(Z))
            throw std::invalid_argument(
                "cuda::scf::UHF: no s/p STO-3G target for Z="
                + std::to_string(Z));
        const int np = cpu::scf::basis_data::sp_sto3g_n_prim(Z);
        if (n_prim0 < 0)
            n_prim0 = np;
        else if (np != n_prim0)
            return false;
    }
    return true;
}

std::unique_ptr<internal::UhfScfCycle>
make_device_solver(const int* h_Z, int natm, int n_alpha, int n_beta,
                   int charge, double tol, int max_iter, double level_shift) {
    int zsum = 0;
    for (int i = 0; i < natm; ++i)
        zsum += h_Z[i];
    const int n_elec = zsum - charge;
    if (n_alpha < 0 || n_beta < 0 || n_alpha + n_beta != n_elec) {
        throw std::invalid_argument(
            "cuda::scf::UHF: n_alpha + n_beta must equal sum(Z) - charge "
            "(n_alpha="
            + std::to_string(n_alpha) + ", n_beta=" + std::to_string(n_beta)
            + ", charge=" + std::to_string(charge)
            + ", sumZ=" + std::to_string(zsum)
            + ", n_electrons=" + std::to_string(n_elec) + ").");
    }

    int n_shells = 0;
    int n_ao = 0;
    int n_prim = -1;
    for (int a = 0; a < natm; ++a) {
        const auto& shells = cpu::scf::basis_data::sp_sto3g_shells(h_Z[a]);
        if (n_prim < 0)
            n_prim = cpu::scf::basis_data::sp_sto3g_n_prim(h_Z[a]);
        for (const auto& sh : shells) {
            ++n_shells;
            n_ao += cpu::scf::basis_data::n_cart_l(sh.l);
        }
    }
    std::vector<double> alpha_mol(static_cast<std::size_t>(n_shells)
                                  * static_cast<std::size_t>(n_prim));
    std::vector<double> coeff_mol(alpha_mol.size());
    std::vector<int> L_mol(static_cast<std::size_t>(n_shells));
    std::vector<int> atom_of(static_cast<std::size_t>(n_shells));
    int s = 0;
    for (int a = 0; a < natm; ++a) {
        const auto& shells =
            cpu::scf::internal::normalized_sto3g().at(h_Z[a]).shells;
        for (const auto& sh : shells) {
            L_mol[static_cast<std::size_t>(s)] = sh.l;
            atom_of[static_cast<std::size_t>(s)] = a;
            for (int p = 0; p < n_prim; ++p) {
                const std::size_t k = static_cast<std::size_t>(s * n_prim + p);
                alpha_mol[k] = sh.alpha[static_cast<std::size_t>(p)];
                coeff_mol[k] = sh.coeff[static_cast<std::size_t>(p)];
            }
            ++s;
        }
    }
    return std::make_unique<internal::UhfScfCycle>(
        n_shells, n_ao, n_prim, alpha_mol.data(), coeff_mol.data(),
        L_mol.data(), atom_of.data(), n_alpha, n_beta, tol, max_iter,
        level_shift, h_Z, natm);
}

__global__ void uhf_add_mat_kernel(prec_t* __restrict__ out,
                                   const prec_t* __restrict__ a,
                                   const prec_t* __restrict__ b, int nn) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < nn)
        out[i] = static_cast<prec_t>(static_cast<work_t>(a[i])
                                     + static_cast<work_t>(b[i]));
}

} // namespace

struct UhfEngineSlot {
    std::unique_ptr<internal::UhfScfCycle> cycle;
    cuda::Context* ctx = nullptr;
    cuda::Frame* frame = nullptr;
};

class UhfStage : public cuda::Component {
  public:
    using Step = void (internal::UhfScfCycle::*)(void*, cuda::Frame&, int);
    UhfStage(UhfEngineSlot* slot, ATV::scf::Phase phase, const char* stage_name,
             Step step)
        : slot_(slot), phase_(phase), name_(stage_name), step_(step) {}
    std::string name() const override { return name_; }
    void launch(const cuda::LaunchContext& ctx) override {
        if (!ctx.at(phase_) || !slot_ || !slot_->cycle)
            return;
        (slot_->cycle.get()->*step_)(ctx.runtime.stream, ctx.frame, ctx.step);
    }

  private:
    UhfEngineSlot* slot_ = nullptr;
    ATV::scf::Phase phase_ = ATV::scf::Phase::fock;
    const char* name_ = "";
    Step step_ = nullptr;
};

class UhfConverged : public cuda::Criterion {
  public:
    bool contributes_to_convergence() const override { return true; }
    internal::UhfAcceptance device_policy() const {
        return {contributes_to_convergence()};
    }
    explicit UhfConverged(UhfEngineSlot* slot) : slot_(slot) {}
    std::string name() const override { return "scf_converged"; }
    ATV::Verdict verdict(const cuda::LoopState&) override {
        if (!slot_ || !slot_->cycle)
            return ATV::Verdict::Continue;
        if (slot_->cycle->workspace().converged)
            return ATV::Verdict::Converged;
        return ATV::Verdict::Continue;
    }

  private:
    UhfEngineSlot* slot_ = nullptr;
};

struct UhfLoopState {
    UhfEngineSlot slot;
    CCSD<UHF>* correlation = nullptr;
    cpu::scf::MomStyle promotion = cpu::scf::MomStyle::Off;
    int from = 0, to = 0;
    cpu::scf::DeltaScfResult result;
    std::vector<double> positions_bohr;
    std::unique_ptr<cpu::scf::SlaterDeterminant> determinant;
    internal::NuclearIdentity identity;
    internal::EriPairOrder order;
    bool analyze = false;
    std::shared_ptr<const LowdinOutputs> populations;
    UhfStage fock;
    UhfStage mix;
    UhfStage diag;
    UhfStage density;
    UhfStage check;
    UhfLoopState()
        : fock(&slot, ATV::scf::Phase::fock, "scf_fock_stage",
               &internal::UhfScfCycle::step_fock),
          mix(&slot, ATV::scf::Phase::mix, "scf_mix_stage",
              &internal::UhfScfCycle::step_mix),
          diag(&slot, ATV::scf::Phase::diagonalize, "scf_diagonalize_stage",
               &internal::UhfScfCycle::step_diagonalize),
          density(&slot, ATV::scf::Phase::density, "scf_density_stage",
                  &internal::UhfScfCycle::step_density),
          check(&slot, ATV::scf::Phase::check, "scf_check_stage",
                &internal::UhfScfCycle::step_check) {}
};

UHF::UHF(cpu::scf::BasisSet basis_in, int n_alpha_in, int n_beta_in,
         int charge_in, double tol_in, int max_iter_in, double level_shift_in,
         bool compute_force_in)
    : basis(basis_in), n_alpha(n_alpha_in), n_beta(n_beta_in),
      charge(charge_in), tol(tol_in), max_iter(max_iter_in),
      level_shift(level_shift_in), compute_force(compute_force_in),
      loop_(std::make_unique<UhfLoopState>()) {
    wire_stages_();
}

UHF& UHF::with_lowdin(bool enabled) & {
    loop_->analyze = enabled;
    return *this;
}

std::shared_ptr<const LowdinOutputs> UHF::result_handle() const {
    if (!energy_available_ || !loop_->populations)
        throw std::logic_error(
            "lowdin: call with_lowdin() before standalone run");
    return loop_->populations;
}

UHF::~UHF() { release_engine_(); }

UHF::UHF(UHF&& other) noexcept
    : cuda::Driver<ATV::scf::Phase>(std::move(other)), basis(other.basis),
      n_alpha(other.n_alpha), n_beta(other.n_beta), charge(other.charge),
      tol(other.tol), conv_tol_grad(other.conv_tol_grad),
      max_iter(other.max_iter), level_shift(other.level_shift),
      compute_force(other.compute_force), loop_(std::move(other.loop_)),
      energy_ha_(other.energy_ha_), energy_available_(other.energy_available_),
      iterations_(other.iterations_),
      last_force_device_(other.last_force_device_),
      last_device_sp_(other.last_device_sp_),
      host_Z_(std::move(other.host_Z_)) {
    other.energy_ha_ = 0.0;
    other.energy_available_ = false;
    other.iterations_ = 0;
    other.compute_force = false;
    other.last_force_device_ = false;
    other.last_device_sp_ = false;
}

void UHF::wire_stages_() {
    this->on(ATV::scf::Phase::fock).add_ref(loop_->fock);
    this->on(ATV::scf::Phase::mix).add_ref(loop_->mix);
    this->on(ATV::scf::Phase::diagonalize).add_ref(loop_->diag);
    this->on(ATV::scf::Phase::density).add_ref(loop_->density);
    this->on(ATV::scf::Phase::check).add_ref(loop_->check);
    this->add_criterion(UhfConverged{&loop_->slot});
    this->build();
}

void UHF::cache_host_types(const cpu::Frame& frame) {
    const int n = static_cast<int>(frame.nlocal());
    host_Z_.resize(static_cast<std::size_t>(n > 0 ? n : 0));
    if (n <= 0)
        return;
    const auto type = frame.span(kAtom_atomic_number);
    for (int i = 0; i < n; ++i)
        host_Z_[static_cast<std::size_t>(i)] = type[i];
}

const internal::UhfScfCycle& UHF::reference_(void*& stream) const {
    if (!energy_available_ || !loop_ || !loop_->slot.cycle)
        throw std::runtime_error(
            "TDA<UHF>: converge UHF with run(frame) first");
    stream = loop_->slot.ctx->stream;
    return *loop_->slot.cycle;
}

double UHF::spin_square() const {
    if (!energy_available_ || !loop_ || !loop_->slot.cycle)
        throw std::logic_error(
            "CUDA UHF spin_square requires a successful standalone solve");
    return loop_->slot.cycle->spin_square(loop_->slot.ctx->stream);
}

void UHF::release_engine_() {
    if (!loop_ || !loop_->slot.cycle)
        return;
    cuda::Context* ctx = loop_->slot.ctx;
    cuda::Frame* frame = loop_->slot.frame;
    if (ctx && frame)
        loop_->slot.cycle->destroy(ctx->stream, *frame);
    loop_->slot.cycle.reset();
    loop_->slot.ctx = nullptr;
    loop_->slot.frame = nullptr;
}

void UHF::release_reference_() {
    if (loop_->slot.cycle) {
        release_engine_();
        this->backend_->shutdown();
    }
}

void UHF::shutdown() {
    this->require_mutable_();
    release_engine_();
    cuda::Driver<ATV::scf::Phase>::shutdown();
}

void UHF::assemble_(cuda::Context& ctx, cuda::Frame& frame, bool host_current) {
    const int natm = frame.n_atoms();
    if (natm <= 0) {
        throw std::invalid_argument(
            "cuda::scf::UHF: device frame has no atoms");
    }
    if (!frame.atoms.atomic_number)
        throw std::invalid_argument(
            std::string("cuda::scf::UHF: device frame has no "
                        "species column; ")
            + atom_field_how_to("atomic_number"));
    auto stream = static_cast<cudaStream_t>(ctx.stream);
    // Host entry points already inspected the exact incoming identity. Nested
    // entries compare on device and return only a boolean; coordinates can
    // change without repeatedly transferring the nuclear-charge array.
    const bool changed =
        host_current
        || !loop_->identity.matches(frame.atoms.atomic_number, natm, stream);
    if (changed) {
        if (!host_current) {
            host_Z_.resize(static_cast<std::size_t>(natm));
            ATV_CUDA_CHECK(cudaMemcpyAsync(
                host_Z_.data(), frame.atoms.atomic_number, natm * sizeof(int),
                cudaMemcpyDeviceToHost, stream));
            ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        loop_->identity.record(frame.atoms.atomic_number, natm, stream);
    }
    if (!device_sp_sto3g_ok(basis, host_Z_.data(), natm)) {
        throw std::invalid_argument(
            "cuda::scf::UHF: missing kernel launch_eri_sp (and "
            "launch_1e_integrals_sp) for this system. Device UHF covers "
            "STO-3G with l<=1 on every atom. Use cpu::scf::UHF.");
    }
    release_engine_();
    loop_->slot.ctx = &ctx;
    loop_->slot.frame = &frame;
    loop_->slot.cycle =
        make_device_solver(host_Z_.data(), natm, n_alpha, n_beta, charge, tol,
                           max_iter, level_shift);
    if (host_current)
        loop_->order.reserve(ctx.stream);
    loop_->slot.cycle->build(
        ctx.stream, frame, loop_->order,
        loop_->positions_bohr.empty() ? nullptr : loop_->positions_bohr.data());
}

void UHF::assemble_forces_(cuda::Context& ctx, cuda::Frame& frame) {
    const auto& ws = loop_->slot.cycle->workspace();
    const auto& beta = loop_->slot.cycle->beta();
    auto* stream = static_cast<cudaStream_t>(ctx.stream);
    const bool ready = ws.device_sp_shells && ws.n > 0 && ws.P && ws.C && ws.eig
                       && beta.P && beta.C && beta.eig && ws.d_shell_alpha
                       && ws.d_shell_atom && ws.d_shell_L && ws.d_ao_shell
                       && ws.d_ao_cart && ws.d_atom_pos && ws.d_W && ws.work
                       && beta.work && ws.d_gradient && frame.atoms.fx
                       && frame.atoms.fy && frame.atoms.fz;
    if (!ready) {
        throw std::runtime_error(
            "cuda::scf::UHF: missing kernel launch_uhf_forces_sp — the device "
            "s/p force workspace is incomplete (P/C/eig/shell maps).");
    }
    const int nn = ws.n * ws.n;
    // The check-stage residual scratch is no longer needed after convergence.
    // Reuse it for total density and beta energy-weighted density.
    prec_t* d_Ptot = ws.work;
    prec_t* d_Wb = beta.work;
    const int threads = 256;
    const int blocks = (nn + threads - 1) / threads;
    uhf_add_mat_kernel<<<blocks, threads, 0, stream>>>(d_Ptot, ws.P, beta.P,
                                                       nn);
    launch_build_W_uhf(ws.d_W, ws.C, ws.eig, ws.n, ws.n_occ, stream);
    launch_build_W_uhf(d_Wb, beta.C, beta.eig, ws.n, beta.n_occ, stream);
    uhf_add_mat_kernel<<<blocks, threads, 0, stream>>>(ws.d_W, ws.d_W, d_Wb,
                                                       nn);
    // The analytic gradient is assembled in FP64 and then published to the
    // Frame's fixed-point force columns (overwrite semantics).
    double* d_grad = ws.d_gradient;
    launch_uhf_forces_sp(d_grad, d_grad + ws.natm, d_grad + 2 * ws.natm, d_Ptot,
                         ws.d_W, ws.P, beta.P, ws.d_shell_alpha,
                         ws.d_shell_coeff, ws.d_shell_center, ws.d_shell_atom,
                         ws.d_shell_L, ws.d_ao_shell, ws.d_ao_cart, ws.d_atom_Z,
                         ws.d_atom_pos, ws.n, ws.n_prim, ws.natm, stream);
    cuda::store_forces(frame, d_grad, d_grad + ws.natm, d_grad + 2 * ws.natm,
                       ws.natm, stream);
    ATV_CUDA_CHECK(cudaGetLastError());
    last_force_device_ = true;
    (void)ctx;
}

void UHF::pull_energy_(cuda::Context& ctx, cuda::Frame& frame) {
    prec_t e_ev = 0;
    if (frame.scalars) {
        auto* stream = static_cast<cudaStream_t>(ctx.stream);
        ATV_CUDA_CHECK(cudaMemcpyAsync(&e_ev, &frame.scalars->energy,
                                       sizeof(prec_t), cudaMemcpyDeviceToHost,
                                       stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    energy_ha_ = static_cast<double>(e_ev) / units::kHartreeInEv;
}

void UHF::step_stages_(cuda::Context& ctx, cuda::Frame& frame, int step) {
    if (this->backend_ && &this->backend_->context() == &ctx
        && &this->backend_->frame() == &frame) {
        DispatchGuard guard{*this};
        this->backend_->execute_phases(
            this->plan(), step, 0, static_cast<int>(this->plan().slots.size()));
    } else {
        this->step_borrowed_(ctx, frame, step);
    }
}

int UHF::drive_loop_(cuda::Context& ctx, cuda::Frame& frame, int budget,
                     bool host_current, MP2* mp2,
                     const cpu::scf::SCFInitialGuess* guess,
                     Populations* populations) {
    struct Guard {
        UHF* self;
        cuda::Context& context;
        cuda::LoopServices parent_loop;
        bool complete = false;
        ~Guard() {
            context.loop = parent_loop;
            if (!complete || !self->energy_available_)
                self->release_engine_();
            if (!complete) {
                self->last_device_sp_ = false;
                self->last_force_device_ = false;
            }
        }
    } guard{this, ctx, ctx.loop};

    last_device_sp_ = false;
    last_force_device_ = false;
    energy_available_ = false;
    loop_->determinant.reset();
    this->status_.reset();
    const bool retrieve = this->backend_ && &this->backend_->context() == &ctx
                          && &this->backend_->frame() == &frame;
    loop_->populations.reset();
    if (loop_->analyze && (!retrieve || !frame.scalars))
        throw std::invalid_argument("lowdin: requires standalone HF retrieval");
    assemble_(ctx, frame, host_current);
    std::optional<internal::NpaDevice> npa;
    if (populations) {
        npa.emplace(internal::SolverContext{ctx.stream, frame, 0});
        npa->build(basis, host_Z_, loop_->slot.cycle->workspace().n);
    }
    const auto& ws = loop_->slot.cycle->workspace();
    const auto& beta = loop_->slot.cycle->beta();
    auto stream = static_cast<cudaStream_t>(ctx.stream);
    std::optional<internal::MP2Device> correlation;
    if (mp2)
        correlation.emplace().build(ws, mp2->frozen, mp2->os_scale,
                                    mp2->ss_scale, mp2->workspace_budget_bytes,
                                    frame, false, stream, &beta);
    internal::Lowdin analysis;
    if (loop_->analyze)
        analysis.build(stream, ws, &beta);
    loop_->slot.cycle->begin(ctx.stream);
    if (guess && (guess->has_alpha || guess->has_beta)) {
        const std::size_t n = ws.n;
        const std::array<std::size_t, 2> shape{n, n};
        if (!guess->has_alpha || !guess->has_beta
            || guess->P_alpha.shape() != shape
            || guess->P_beta.shape() != shape)
            throw std::invalid_argument("cuda::scf::MP2: provide both UHF "
                                        "densities with shape [n_AO,n_AO]");
        // AO densities are symmetric, so row and column major layouts coincide.
        ATV_CUDA_CHECK(cudaMemcpyAsync(ws.P, guess->P_alpha.data(),
                                       n * n * sizeof(double),
                                       cudaMemcpyHostToDevice, stream));
        ATV_CUDA_CHECK(cudaMemcpyAsync(beta.P, guess->P_beta.data(),
                                       n * n * sizeof(double),
                                       cudaMemcpyHostToDevice, stream));
    }
    ctx.loop.status = &this->status_;
    ctx.loop.metrics = &this->metrics_;
    this->status_.reset();
    this->metrics_ = ConvergenceMetrics{};

    const int cap = budget > 0 ? budget : max_iter;
    if (loop_->correlation || loop_->promotion != cpu::scf::MomStyle::Off) {
        auto& cycle = *loop_->slot.cycle;
        const auto& ws = cycle.workspace();
        if (!loop_->correlation && loop_->to >= ws.n)
            throw std::invalid_argument(
                "CUDA delta-SCF: virtual index outside basis");
        internal::DeltaScf delta(ws.n, n_alpha, n_beta, loop_->promotion,
                                 static_cast<cudaStream_t>(ctx.stream));
        cycle.delta = &delta;
        if (loop_->correlation) {
            loop_->correlation->solve(ctx, frame, ws, delta);
            cycle.delta = nullptr;
            this->status_.converged = energy_available_ = last_device_sp_ =
                guard.complete = true;
            return iterations_;
        }
        for (int i = 0; i < cap; ++i)
            step_stages_(ctx, frame, i);
        cycle.promote(ctx.stream, loop_->from, loop_->to);
        for (int i = 0; i < cap; ++i)
            step_stages_(ctx, frame, i);
        loop_->result = delta.retrieve(ws, loop_->determinant);
        cycle.delta = nullptr;
        energy_ha_ = loop_->result.e_excited;
        iterations_ = loop_->result.iterations;
        this->status_.converged = loop_->result.converged;
        energy_available_ = last_device_sp_ = guard.complete = true;
        return iterations_;
    }
    if (!std::isfinite(conv_tol_grad) || conv_tol_grad < 0)
        throw std::invalid_argument(
            "CUDA UHF requires finite nonnegative conv_tol_grad");
    auto* criterion = criteria_.size() == 1
                          ? dynamic_cast<UhfConverged*>(criteria_.front())
                          : nullptr;
    if (!criterion)
        throw std::invalid_argument(
            "CUDA UHF graph requires the built-in SCF criterion");
    const auto final = loop_->slot.cycle->replay(
        ctx.stream,
        [&](void* stream, int step) {
            struct RestoreStream {
                cuda::Context& ctx;
                void* saved;
                ~RestoreStream() { ctx.stream = saved; }
            } restore{ctx, ctx.stream};
            ctx.stream = stream;
            step_stages_(ctx, frame, step);
        },
        criterion->device_policy(), cap, conv_tol_grad);
    const int iters = final.count;
    iterations_ = iters;
    if (this->publish_verdict_(final.decision) == Verdict::Stop)
        throw std::runtime_error("CUDA UHF eigensolver failure, alpha="
                                 + std::to_string(final.info[0]) + "/"
                                 + std::to_string(final.info[1])
                                 + ", beta=" + std::to_string(final.info[2])
                                 + "/" + std::to_string(final.info[3]));
    if (!this->converged())
        throw std::runtime_error("cuda::scf::UHF: SCF did not converge within "
                                 + std::to_string(cap) + " iterations");
    if (!populations && compute_force && ctx.exec.forces_requested)
        assemble_forces_(ctx, frame);
    if (npa)
        npa->evaluate(loop_->slot.cycle->workspace(),
                      &loop_->slot.cycle->beta());
    if (retrieve && loop_->analyze)
        analysis.enqueue();
    if (mp2) {
        correlation->evaluate(ws, frame, stream);
        mp2->result_ = correlation->result(stream, energy_ha_);
    } else if (retrieve)
        pull_energy_(ctx, frame);
    if (retrieve && loop_->analyze)
        loop_->populations = analysis.result();
    if (npa)
        *populations = npa->result();

    energy_available_ = retrieve;
    last_device_sp_ = true;
    guard.complete = true;
    return iters;
}

void UHF::build_on(cuda::Context& ctx, cuda::Frame& frame) {
    release_reference_();
    this->build_borrowed_(ctx, frame);
    loop_->order.reserve(ctx.stream);
}

int UHF::run_nested_erased(cuda::Context& ctx, cuda::Frame& frame, int budget) {
    return drive_loop_(ctx, frame, budget);
}

void UHF::destroy_on(cuda::Context& ctx, cuda::Frame& frame) {
    release_engine_();
    this->destroy_borrowed_(ctx, frame);
}

const cpu::scf::SlaterDeterminant& UHF::determinant() const {
    if (!energy_available_ || !loop_->determinant)
        throw std::logic_error("CUDA UHF: no successful delta-SCF determinant");
    return *loop_->determinant;
}

cpu::scf::DeltaScfResult UHF::delta_scf(cpu::Frame& frame, int from, int to,
                                        cpu::scf::MomStyle style) {
    using cpu::scf::MomStyle;
    energy_available_ = last_device_sp_ = last_force_device_ = false;
    iterations_ = 0;
    this->status_.reset();
    loop_->determinant.reset();
    if ((style != MomStyle::IMOM && style != MomStyle::MOM) || from < 0
        || from >= n_alpha || to < n_alpha)
        throw std::invalid_argument("CUDA delta-SCF requires MOM or IMOM and "
                                    "an occupied to virtual alpha promotion");
    struct Reset {
        UhfLoopState& state;
        ~Reset() {
            state.promotion = MomStyle::Off;
            state.positions_bohr.clear();
        }
    } reset{*loop_};
    loop_->promotion = style;
    loop_->from = from;
    loop_->to = to;
    // Electronic evaluation publishes energies only. Device retrieval can
    // round coordinates and velocities to the classical storage precision.
    cpu::Frame work(frame);
    run(work);
    frame.meta.get(kEnergy) = work.meta.get(kEnergy);
    frame.meta.get(kEnergyElectronic) = work.meta.get(kEnergyElectronic);
    return loop_->result;
}

void UHF::ground_state_(cpu::Frame& frame, CCSD<UHF>& correlation) {
    struct Reset {
        UhfLoopState& state;
        ~Reset() {
            state.correlation = nullptr;
            state.positions_bohr.clear();
        }
    } reset{*loop_};
    loop_->correlation = &correlation;
    run(frame);
}

void UHF::run(cpu::Frame& frame) { run_(frame, nullptr); }
void UHF::run_(cpu::Frame& frame, Populations* populations) {
    energy_available_ = false;
    if (ATV::units::needs_conversion(frame, "electronic")) {
        ATV::units::evaluate_in(frame, "electronic", [&](cpu::Frame& native) {
            run_(native, populations);
        });
        return;
    }
    solve_(frame, nullptr, nullptr, populations);
}

void UHF::solve_(cpu::Frame& frame, MP2* mp2,
                 const cpu::scf::SCFInitialGuess* guess,
                 Populations* populations) {
    energy_available_ = false;
    release_reference_();
    cache_host_types(frame);
    if constexpr (kPrecisionMode == PrecisionMode::Single) {
        // Single-mode classical coordinates have no correction column.
        // Pack the electronic geometry before that lossy upload.
        if (loop_->correlation || loop_->promotion != cpu::scf::MomStyle::Off) {
            auto& positions = loop_->positions_bohr;
            positions.resize(3 * frame.nlocal());
            auto x = frame.span(kAtom_x), y = frame.span(kAtom_y),
                 z = frame.span(kAtom_z);
            for (size_t i = 0; i < frame.nlocal(); ++i) {
                positions[3 * i] = x[i] * units::kAngstromInBohr;
                positions[3 * i + 1] = y[i] * units::kAngstromInBohr;
                positions[3 * i + 2] = z[i] * units::kAngstromInBohr;
            }
        }
    }
    try {
        this->setup_pass(frame);
        if (mp2)
            this->backend_->context().exec.forces_requested = false;
        drive_loop_(this->backend_->context(), this->backend_->frame(),
                    max_iter, /*host_current=*/true, mp2, guess, populations);
        if (loop_->correlation) {
            // CC retrieved its pinned scalar packet. No Frame columns or live
            // SCF scalars belong to the accepted result.
            this->backend_->destroy_components();
            this->backend_->shutdown();
            this->built_plugins_.clear();
            return;
        }
        const bool promoted = loop_->promotion != cpu::scf::MomStyle::Off;
        if (promoted || mp2 || populations) {
            release_engine_();
            this->teardown_pass(frame, false);
            if (promoted)
                frame.meta.get(kEnergy) = frame.meta.get(kEnergyElectronic) =
                    energy_ha_ * units::kHartreeInEv;
        } else {
            // Standalone response borrows the converged orbitals and ERIs.
            // Defer backend shutdown until replacement or destruction.
            this->backend_->retrieve(frame, compute_force);
            this->backend_->destroy_components();
            this->built_plugins_.clear();
        }
    } catch (...) {
        release_engine_();
        energy_available_ = false;
        // Failed device candidates must never overwrite the host Frame.
        // Preserve the original failure even if resource teardown also fails.
        if (this->backend_) {
            try {
                this->backend_->sync();
                this->backend_->destroy_components();
            } catch (...) {
            }
            try {
                this->backend_->shutdown();
            } catch (...) {
            }
            this->backend_.reset();
            this->built_plugins_.clear();
        }
        throw;
    }
}

cpu::scf::GradientResult UHF::forces(cpu::Frame& frame) {
    const bool prev = compute_force;
    compute_force = true;
    try {
        run(frame);
    } catch (...) {
        compute_force = prev;
        throw;
    }
    compute_force = prev;
    const int natm = static_cast<int>(frame.nlocal());
    xt::xtensor<double, 2> f = xt::zeros<double>(
        std::array<std::size_t, 2>{static_cast<std::size_t>(natm), 3});
    auto fx = frame.span(kAtom_fx);
    auto fy = frame.span(kAtom_fy);
    auto fz = frame.span(kAtom_fz);
    for (int A = 0; A < natm; ++A) {
        f(A, 0) = static_cast<double>(fx[A]);
        f(A, 1) = static_cast<double>(fy[A]);
        f(A, 2) = static_cast<double>(fz[A]);
    }
    const double e_ev = static_cast<double>(frame.meta.get(kEnergy));
    return cpu::scf::GradientResult{std::move(f), e_ev};
}

} // namespace scf
} // namespace cuda
} // namespace ATV

#endif
