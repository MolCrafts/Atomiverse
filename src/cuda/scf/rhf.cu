#include "atomiverse/core/scf/rt_td.h"
#include "atomiverse/cpu/units/frame.h"
/// @file cuda/scf/rhf.cu
/// @brief cuda::scf::RHF — concrete restricted HF on the CUDA backend.
///
/// Uniform STO-3G uses the s/p kernels. Ragged shells use Hermite tiles
/// for energy and direct analytic gradients through g.

#ifdef ATV_HAS_HF

#include "atomiverse/cuda/scf/internal/hermite_integrals.cuh"
#include "atomiverse/cuda/scf/internal/npa_device.cuh"
#include "atomiverse/cuda/scf/internal/uhf_guess.cuh"
#include "atomiverse/cuda/scf/rhf.cuh"
#include "internal/esp_fit.cuh"

#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include <algorithm>
#include <array>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/rhf_reflection.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cpu/scf/basis_data/accessors.h"
#include "atomiverse/cpu/scf/dense_matrix.h"
#include "atomiverse/cpu/scf/grid.h"
#include "atomiverse/cpu/scf/internal/cartesian_shell_pack.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/scf_enums.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include "atomiverse/cpu/xc/xc_functional.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/scf/ccsd.cuh"
#include "atomiverse/cuda/scf/device_integrals.cuh"
#include "atomiverse/cuda/scf/internal/ip_adc.cuh"
#include "atomiverse/cuda/scf/internal/lowdin.cuh"
#include "atomiverse/cuda/scf/internal/multipoles.cuh"
#include "atomiverse/cuda/scf/internal/nuclear_identity.cuh"
#include "atomiverse/cuda/scf/internal/point_charges.cuh"
#include "atomiverse/cuda/scf/internal/polar_response.cuh"
#include "atomiverse/cuda/scf/internal/rhf_scf_cycle.cuh"
#include "atomiverse/cuda/scf/mp2.cuh"
#ifndef ATV_GPU_HIP
#include "atomiverse/cuda/scf/internal/fci_device.cuh"
#include "atomiverse/cuda/scf/selected_ci.cuh"
#endif

namespace ATV {
namespace cuda {
namespace scf {
namespace {

__global__ void project_reflections(int n, const prec_t* pos, const int* z,
                                    double* forces) {
    const int d = threadIdx.x;
    ATV::scf::internal::project_rhf_reflection(
        n, d, [=](int i) { return pos + 3 * i; }, [=](int i) { return z[i]; },
        [=](int i) -> double& { return forces[d * n + i]; });
}

/// @brief Closed-shell occupation, or throw. Shared by the STO-3G and l>1 paths.
int require_closed_shell_occ(const int* h_Z, int natm, int charge) {
    int n_electrons = -charge;
    for (int i = 0; i < natm; ++i)
        n_electrons += h_Z[i];
    if (n_electrons < 0 || n_electrons % 2 != 0) {
        throw std::invalid_argument(
            "cuda::scf::RHF: closed-shell CUDA path requires even non-negative "
            "electron count (n_electrons="
            + std::to_string(n_electrons) + ", charge=" + std::to_string(charge)
            + ")");
    }
    return n_electrons / 2;
}

/// @brief CUDA-only RHF: molecular s/p STO-3G → device 1e/ERI + SCF (Wave 4).
///
/// Builds a full-molecule shell list from `basis_data::sp_sto3g_shells(Z)`
/// per atom (mixed Z OK). n_AO = Σ n_cart(L) with s→1, p→3.
/// @param level_shift Virtual level shift λ [Hartree]; wired on device Fock.
std::unique_ptr<internal::RhfScfCycle>
make_device_sp_sto3g_solver(const int* h_Z, int natm, int charge, double tol,
                            int max_iter, double level_shift) {
    const int n_occ = require_closed_shell_occ(h_Z, natm, charge);

    // Count shells / AOs, then fill molecular SoA from the basis table.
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
        const auto& shells = cpu::scf::basis_data::sp_sto3g_shells(h_Z[a]);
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

    return std::make_unique<internal::RhfScfCycle>(
        n_shells, n_ao, n_prim, alpha_mol.data(), coeff_mol.data(),
        L_mol.data(), atom_of.data(), n_occ, tol, max_iter, level_shift);
}

/// @brief Cartesian l ≤ 4 (ragged n_prim) → device 1e + ERI. No host integrals.
std::unique_ptr<internal::RhfScfCycle>
make_device_lgt1_solver(cpu::scf::BasisSet basis, const int* h_Z, int natm,
                        int charge, double tol, int max_iter,
                        double level_shift) {
    const cpu::scf::internal::CartesianShellPack pack =
        cpu::scf::internal::pack_cartesian_shells(basis, h_Z, natm);
    const int n_occ = require_closed_shell_occ(h_Z, natm, charge);
    const bool sph = cpu::scf::angular_convention(basis)
                         == cpu::scf::basis_data::AngularConvention::Spherical
                     && pack.max_l >= 2;
    return std::make_unique<internal::RhfScfCycle>(
        pack.n_shells, pack.n_ao, pack.alpha.data(), pack.coeff.data(),
        static_cast<int>(pack.alpha.size()), pack.nprim.data(),
        pack.prim_off.data(), pack.L.data(), pack.atom_of.data(), n_occ, tol,
        max_iter, level_shift, sph);
}

} // namespace

struct EngineSlot {
    std::unique_ptr<internal::RhfScfCycle> cycle;
    cuda::Context* ctx = nullptr;
    cuda::Frame* frame = nullptr;
};

class RhfStage : public cuda::Component {
  public:
    using Step = void (internal::RhfScfCycle::*)(void*, cuda::Frame&, int);

    RhfStage(EngineSlot* slot, ATV::scf::Phase phase, const char* stage_name,
             Step step)
        : slot_(slot), phase_(phase), name_(stage_name), step_(step) {}

    std::string name() const override { return name_; }

    void launch(const cuda::LaunchContext& ctx) override {
        if (!ctx.at(phase_) || !slot_ || !slot_->cycle)
            return;
        (slot_->cycle.get()->*step_)(ctx.runtime.stream, ctx.frame, ctx.step);
    }

  private:
    EngineSlot* slot_ = nullptr;
    ATV::scf::Phase phase_ = ATV::scf::Phase::fock;
    const char* name_ = "";
    Step step_ = nullptr;
};

class RhfConverged : public cuda::Criterion {
  public:
    bool contributes_to_convergence() const override { return true; }
    explicit RhfConverged(EngineSlot* slot) : slot_(slot) {}
    std::string name() const override { return "scf_converged"; }
    ATV::Verdict verdict(const cuda::LoopState& state) override {
        if (!slot_ || !slot_->cycle)
            return ATV::Verdict::Continue;
        // PySCF kernel: stop when |ΔE| and the orbital gradient are inside
        // tolerance. This path judges the density residual the check stage
        // wrote (device flag or host `workspace.converged`).
        if (slot_->cycle->poll_converged(state.runtime.stream, state.iteration))
            return ATV::Verdict::Converged;
        return ATV::Verdict::Continue;
    }

  private:
    EngineSlot* slot_ = nullptr;
};

struct RhfLoopState {
    EngineSlot slot;
    std::optional<internal::PointCharges> embedding;
    SCFWorkspace reference;
    // The bare gradient belongs to exactly one detached vacuum reference.
    std::optional<cpu::scf::GradientResult> bare;
    std::vector<double> positions;
    ~RhfLoopState() {
        if (reference.C)
            internal::free_workspace_device(reference);
    }
    internal::NuclearIdentity identity;
    internal::EriPairOrder order;
    std::vector<double> positions_bohr;
    bool analyze = false;
#ifndef ATV_GPU_HIP
    bool publish_moments = false;
    std::optional<internal::Multipoles> moments;
#endif
    std::shared_ptr<const LowdinOutputs> populations;
    RhfStage fock;
    RhfStage mix;
    RhfStage diag;
    RhfStage density;
    RhfStage check;

    RhfLoopState()
        : fock(&slot, ATV::scf::Phase::fock, "scf_fock_stage",
               &internal::RhfScfCycle::step_fock),
          mix(&slot, ATV::scf::Phase::mix, "scf_mix_stage",
              &internal::RhfScfCycle::step_mix),
          diag(&slot, ATV::scf::Phase::diagonalize, "scf_diagonalize_stage",
               &internal::RhfScfCycle::step_diagonalize),
          density(&slot, ATV::scf::Phase::density, "scf_density_stage",
                  &internal::RhfScfCycle::step_density),
          check(&slot, ATV::scf::Phase::check, "scf_check_stage",
                &internal::RhfScfCycle::step_check) {}
};

RHF::RHF(cpu::scf::BasisSet basis_in, int charge_in, double tol_in,
         int max_iter_in, double level_shift_in, bool compute_force_in)
    : basis(basis_in), charge(charge_in), tol(tol_in), max_iter(max_iter_in),
      level_shift(level_shift_in), compute_force(compute_force_in),
      loop_(std::make_unique<RhfLoopState>()) {
    wire_stages_();
}

#ifndef ATV_GPU_HIP
void internal::Multipoles::publish(cpu::Frame& frame) const {
    const auto x = frame.span(kAtom_x), y = frame.span(kAtom_y),
               z = frame.span(kAtom_z);
    const auto species = frame.span(kAtom_atomic_number);
    auto mu = host + 3;
    auto quad = host + 6;
    ATV::scf::internal::project_rhf_moments(
        frame.nlocal(),
        [&](int i) { return std::array<double, 3>{x[i], y[i], z[i]}; },
        [&](int i) { return species[i]; }, mu, quad);
    const auto run = units::PhysicalUnits::from_style(
        units::frame_profile(frame), units::reduced_reference(frame));
    const auto native = units::PhysicalUnits::from_style("electronic");
    const double a = units::kBohrInAngstrom
                     * units::Conversion(native.length(), run.length()).scale();
    const double e = units::Conversion(native.charge(), run.charge()).scale();
    auto put = [&](auto key, auto values, const double* data, double scale) {
        for (double& v : values)
            v = *data++ * scale;
        if (frame.meta.contains(key.key))
            frame.meta.set(key, values);
        else
            frame.meta.insert(key, values);
    };
    put(kMultipoleOrigin, MetaF64x3{}, host, a);
    put(kDipole, MetaF64x3{}, mu, e * a);
    put(kQuadrupole, MetaF64x6{}, quad, e * a * a);
}

void internal::MultipoleObserver::bind_frame(cpu::Frame& frame) {
    if (!source_.point_charges.empty())
        throw std::invalid_argument("Multipoles require unembedded RHF");
    if (units::needs_conversion(frame, "electronic"))
        source_.cache_host_types(units::convert(frame, "electronic"));
    else
        source_.cache_host_types(frame);
    output_ = &frame;
}

void internal::MultipoleObserver::build(const BuildContext&) {
    source_.loop_->moments.emplace();
}

void internal::MultipoleObserver::launch(const LaunchContext& ctx) {
    auto& loop = *source_.loop_;
    loop.moments->enqueue(loop.slot.cycle->workspace(),
                          static_cast<cudaStream_t>(ctx.runtime.stream));
}

void internal::MultipoleObserver::on_retrieve(const BuildContext&) {
    source_.loop_->moments->publish(*output_);
}

void internal::MultipoleObserver::destroy(const DestroyContext&) {
    source_.loop_->moments.reset();
    output_ = nullptr;
}

RHF& RHF::with_multipoles(bool enabled) & {
    loop_->publish_moments = enabled;
    return *this;
}
#endif

RHF& RHF::with_lowdin(bool enabled) & {
    loop_->analyze = enabled;
    return *this;
}

std::shared_ptr<const LowdinOutputs> RHF::result_handle() const {
    if (!energy_available_ || !loop_->populations)
        throw std::logic_error(
            "lowdin: call with_lowdin() before standalone run");
    return loop_->populations;
}

RHF::~RHF() { release_engine_(); }

RHF::RHF(RHF&& other) noexcept
    : cuda::Driver<ATV::scf::Phase>(std::move(other)), basis(other.basis),
      charge(other.charge), tol(other.tol), max_iter(other.max_iter),
      level_shift(other.level_shift), compute_force(other.compute_force),
      point_charges(std::move(other.point_charges)),
      embed_self_energy(other.embed_self_energy), loop_(std::move(other.loop_)),
      energy_ha_(other.energy_ha_), energy_available_(other.energy_available_),
      iterations_(other.iterations_),
      last_force_device_(other.last_force_device_),
      last_device_sp_(other.last_device_sp_), host_Z_(std::move(other.host_Z_)),
      site_forces_(std::move(other.site_forces_)) {
    other.energy_ha_ = 0.0;
    other.energy_available_ = false;
    other.iterations_ = 0;
    other.compute_force = false;
    other.last_force_device_ = false;
    other.last_device_sp_ = false;
}

void RHF::wire_stages_() {
    static_assert(static_cast<int>(ATV::scf::Phase::fock) == 0);
    static_assert(static_cast<int>(ATV::scf::Phase::mix) == 1);
    static_assert(static_cast<int>(ATV::scf::Phase::diagonalize) == 2);
    static_assert(static_cast<int>(ATV::scf::Phase::density) == 3);
    static_assert(static_cast<int>(ATV::scf::Phase::check) == 4);

    this->on(ATV::scf::Phase::fock).add_ref(loop_->fock);
    this->on(ATV::scf::Phase::mix).add_ref(loop_->mix);
    this->on(ATV::scf::Phase::diagonalize).add_ref(loop_->diag);
    this->on(ATV::scf::Phase::density).add_ref(loop_->density);
    this->on(ATV::scf::Phase::check).add_ref(loop_->check);
    this->add_criterion(RhfConverged{&loop_->slot});
    this->build();
}

void RHF::cache_host_types(const cpu::Frame& frame) {
    const int n = static_cast<int>(frame.nlocal());
    if (n <= 0) {
        host_Z_.clear();
        return;
    }
    // Preserve electronic input before classical pos_t rounding. Mixed
    // reconstruction can also perturb nearly dependent DIIS histories.
    if constexpr (kPrecisionMode != PrecisionMode::Double) {
        auto& positions = loop_->positions_bohr;
        positions.resize(3 * frame.nlocal());
        const auto x = frame.span(kAtom_x), y = frame.span(kAtom_y),
                   z = frame.span(kAtom_z);
        for (std::size_t i = 0; i < frame.nlocal(); ++i) {
            positions[3 * i] = x[i] * units::kAngstromInBohr;
            positions[3 * i + 1] = y[i] * units::kAngstromInBohr;
            positions[3 * i + 2] = z[i] * units::kAngstromInBohr;
        }
    }
    host_Z_.resize(static_cast<std::size_t>(n));
    const auto type = frame.span(kAtom_atomic_number);
    for (int i = 0; i < n; ++i)
        host_Z_[static_cast<std::size_t>(i)] = type[i];
}

void RHF::release_engine_() {
    if (!loop_ || !loop_->slot.cycle)
        return;
    cuda::Context* ctx = loop_->slot.ctx;
    cuda::Frame* frame = loop_->slot.frame;
    if (ctx && frame)
        loop_->slot.cycle->destroy(ctx->stream, *frame);
    loop_->embedding.reset();
    loop_->slot.cycle.reset();
    loop_->slot.ctx = nullptr;
    loop_->slot.frame = nullptr;
}

void RHF::assemble_(cuda::Context& ctx, cuda::Frame& frame, bool host_current,
                    bool response_reference,
                    internal::PolarResponse* response) {
    const int natm = frame.n_atoms();
    if (natm <= 0) {
        throw std::invalid_argument(
            "cuda::scf::RHF: device frame has no atoms");
    }
    if (!frame.atoms.atomic_number)
        throw std::invalid_argument(
            std::string("cuda::scf::RHF: device frame has no "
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
    const int* h_Z = host_Z_.data();

    last_force_device_ = false;
    const cpu::scf::internal::CudaRhfRoute route =
        cpu::scf::internal::classify_cuda_rhf(basis, h_Z, natm);
    if (loop_->analyze
        && cpu::scf::angular_convention(basis)
               != cpu::scf::basis_data::AngularConvention::Cartesian)
        throw std::invalid_argument("lowdin: RHF requires a Cartesian basis");
    if (route.kind == cpu::scf::internal::CudaRhfRouteKind::MissingKernel) {
        throw std::invalid_argument(
            std::string("cuda::scf::RHF: missing kernel ")
            + route.missing_kernel
            + ". Use a basis with orbital angular momentum through g.");
    }

    release_engine_();
    loop_->slot.ctx = &ctx;
    loop_->slot.frame = &frame;
    if (route.kind == cpu::scf::internal::CudaRhfRouteKind::Sto3gSp) {
        loop_->slot.cycle = make_device_sp_sto3g_solver(h_Z, natm, charge, tol,
                                                        max_iter, level_shift);
    } else {
        loop_->slot.cycle = make_device_lgt1_solver(basis, h_Z, natm, charge,
                                                    tol, max_iter, level_shift);
    }
    if (host_current && basis == cpu::scf::BasisSet::STO3G)
        loop_->order.reserve(ctx.stream);
    loop_->slot.cycle->build(ctx.stream, frame, loop_->order,
                             host_current && !loop_->positions_bohr.empty()
                                 ? loop_->positions_bohr.data()
                                 : nullptr,
                             response_reference, response);
}

void RHF::assemble_forces_(cuda::Context& ctx, cuda::Frame& frame) {
    const auto& ws = loop_->slot.cycle->workspace();
    auto* stream = static_cast<cudaStream_t>(ctx.stream);
    const bool device_forces =
        (ws.device_sp_shells || ws.hermite) && ws.n > 0 && ws.P && ws.C
        && ws.eig && ws.d_shell_alpha && ws.d_shell_atom && ws.d_shell_L
        && ws.d_ao_shell && ws.d_ao_cart && ws.d_atom_pos && ws.d_W
        && ws.d_gradient && frame.atoms.fx && frame.atoms.fy && frame.atoms.fz;
    if (!device_forces) {
        throw std::runtime_error(
            "cuda::scf::RHF: compute_force is set but the device "
            "force workspace is incomplete (P/C/eig/shell maps).");
    }
    launch_build_W_rhf(ws.d_W, ws.C, ws.eig, ws.n, ws.n_occ, stream);
    // The analytic gradient is assembled in FP64 and then published to the
    // Frame's fixed-point force columns (overwrite semantics).
    double* d_grad = ws.d_gradient;
    if (ws.hermite)
        ws.hermite->forces(ws, stream);
    else
        launch_rhf_forces_sp(d_grad, d_grad + ws.natm, d_grad + 2 * ws.natm,
                             ws.P, ws.d_W, ws.d_shell_alpha, ws.d_shell_coeff,
                             ws.d_shell_center, ws.d_shell_atom, ws.d_shell_L,
                             ws.d_ao_shell, ws.d_ao_cart, ws.d_atom_Z,
                             ws.d_atom_pos, ws.n, ws.n_prim, ws.natm, stream);
    if (loop_->embedding)
        loop_->embedding->add_forces(ws, stream);
    else {
        project_reflections<<<1, 3, 0, stream>>>(ws.natm, ws.d_atom_pos,
                                                 ws.d_atom_Z, d_grad);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    cuda::store_forces(frame, d_grad, d_grad + ws.natm, d_grad + 2 * ws.natm,
                       ws.natm, stream);
    last_force_device_ = true;
}

void RHF::pull_energy_(cuda::Context& ctx, cuda::Frame& frame) {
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

void RHF::step_stages_(cuda::Context& ctx, cuda::Frame& frame, int step) {
    if (!this->backend_ || &this->backend_->context() != &ctx
        || &this->backend_->frame() != &frame) {
        this->step_borrowed_(ctx, frame, step);
        return;
    }
    struct Guard {
        bool& flag;
        explicit Guard(bool& f) : flag(f) { flag = true; }
        ~Guard() { flag = false; }
    } guard(this->launching_);
    this->backend_->execute_phases(this->plan(), step, 0,
                                   static_cast<int>(this->plan().slots.size()));
}

template <class Correlation>
int RHF::drive_loop_(cuda::Context& ctx, cuda::Frame& frame, int budget,
                     bool nuclear_forces, bool host_current,
                     Correlation* correlation, bool accumulate,
                     SelectedCI* selected, internal::IpRequest* ip,
                     internal::EspFit* esp, const AfterSCF& after,
                     internal::PolarResponse* response,
                     Populations* populations) {
    struct Guard {
        RHF* self;
        cuda::Context& context;
        cuda::LoopServices parent_loop;
        bool complete = false;
        bool retain_for_observer = false;
        ~Guard() {
            context.loop = parent_loop;
            if (!complete || !retain_for_observer)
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
    this->status_.reset();
    const bool retrieve = this->backend_ && &this->backend_->context() == &ctx
                          && &this->backend_->frame() == &frame;
    loop_->bare.reset();
    loop_->populations.reset();
    site_forces_.clear();
    const bool post_hf = correlation || selected || ip;
    if (loop_->analyze && (!retrieve || post_hf || !frame.scalars))
        throw std::invalid_argument("lowdin: requires standalone HF retrieval");
    if (!point_charges.empty() && (!host_current || post_hf))
        throw std::invalid_argument(
            "Point charges require standalone CUDA RHF");
    if (loop_->reference.C)
        internal::free_workspace_device(loop_->reference);
    if (response
        && (post_hf || after || esp || nuclear_forces || loop_->analyze
            || !point_charges.empty()))
        throw std::invalid_argument(
            "Polarizability requires standalone unembedded RHF");
    assemble_(ctx, frame, host_current, static_cast<bool>(after), response);
    if (!point_charges.empty()) {
        const auto& ws = loop_->slot.cycle->workspace();
        if (!ws.device_sp_shells)
            throw std::invalid_argument(
                "Point charges require CUDA STO-3G s/p shells");
        loop_->embedding.emplace().prepare(ws, point_charges, embed_self_energy,
                                           ctx.stream);
    }
    const bool device = loop_->slot.cycle->device_integrals();
    // Correlation scratch is sized and allocated during setup, before the
    // first HF iteration. The live device orbitals/integrals never leave this
    // execution owner before the post-HF operation consumes them.
    if (correlation)
        correlation->prepare_device_(loop_->slot.cycle->workspace(), ctx, frame,
                                     accumulate);
    std::optional<internal::NpaDevice> npa;
    if (populations) {
        npa.emplace(internal::SolverContext{ctx.stream, frame, 0});
        npa->build(basis, host_Z_, loop_->slot.cycle->workspace().n);
    }
    if (esp)
        esp->prepare(static_cast<cudaStream_t>(ctx.stream),
                     &loop_->slot.cycle->workspace());
#ifndef ATV_GPU_HIP
    // Evaluate finalizes after the nested solve. Its observer borrows the
    // density until destroy_on releases the cycle at the end of this pass.
    guard.retain_for_observer = !retrieve && loop_->moments.has_value();
    if (loop_->moments)
        loop_->moments->prepare(loop_->slot.cycle->workspace(),
                                static_cast<cudaStream_t>(ctx.stream));
#endif
    internal::Lowdin analysis;
    if (loop_->analyze)
        analysis.build(static_cast<cudaStream_t>(ctx.stream),
                       loop_->slot.cycle->workspace(), nullptr);
    std::optional<internal::IpAdcDevice> adc;
    if (ip)
        adc.emplace(loop_->slot.cycle->workspace(), *ip,
                    internal::SolverContext{ctx.stream, frame, 0});
    // The through-g benchmark bounds the full commutator, whereas
    // begin() takes the occupied-virtual orbital gradient norm.
    const bool through_g = basis == cpu::scf::BasisSet::Def2TZVPPD
                           || basis == cpu::scf::BasisSet::Def2TZVPPDCartesian;
    const double gradient_limit =
        after               ? ATV::scf::internal::RTImpulse::gradient_limit
        : through_g         ? 1e-11 / std::sqrt(2.)
        : (esp || response) ? 1e-11
                            : (npa ? 1e-8 : 0.);
    loop_->slot.cycle->begin(ctx.stream, gradient_limit);

    // The device MINAO overlap projector supports the uniform s/p route.
    // Seed the total density before the first Fock build, after begin clears P.
    const auto& ws = loop_->slot.cycle->workspace();
    if (npa && ws.device_sp_shells) {
        internal::UhfMinaoGuess guess(host_Z_.data(), ws.natm);
        const auto stream = static_cast<cudaStream_t>(ctx.stream);
        guess.build(ws, stream);
        guess.seed(ws, nullptr, stream);
    }

    ctx.loop.status = &this->status_;
    ctx.loop.metrics = &this->metrics_;
    this->status_.reset();
    this->metrics_ = ConvergenceMetrics{};

    const int cap = budget > 0 ? budget : max_iter;
    int iters = 0;
    for (int i = 0; i < cap; ++i) {
        this->mutable_outer_status().reset();
        step_stages_(ctx, frame, i);
        ++iters;
        if (this->poll_criteria_(i, frame, ctx) != ATV::Verdict::Continue)
            break;
    }
    loop_->slot.cycle->finish(ctx.stream);
    if (!this->converged())
        throw std::runtime_error(
            "cuda::scf::RHF: SCF did not converge within the iteration budget");
    if (adc)
        adc->evaluate(loop_->slot.cycle->workspace());
    if (nuclear_forces)
        assemble_forces_(ctx, frame);
    if (npa)
        npa->evaluate(loop_->slot.cycle->workspace(), nullptr);
#ifndef ATV_GPU_HIP
    if (selected)
        selected->solve_(loop_->slot.cycle->workspace(),
                         static_cast<cudaStream_t>(ctx.stream));
#endif
    if (correlation) {
        correlation->evaluate_device_(loop_->slot.cycle->workspace(), ctx,
                                      frame, retrieve);
        if (retrieve)
            energy_ha_ = correlation->retrieve_result_(ctx);
#ifndef ATV_GPU_HIP
    } else if (response) {
        energy_ha_ = response->retrieve(loop_->slot.cycle->workspace(), frame,
                                        static_cast<cudaStream_t>(ctx.stream));
#endif
    } else if (esp) {
        energy_ha_ =
            esp->solve(&loop_->slot.cycle->workspace(), &frame.scalars->energy);
    } else if (retrieve) {
#ifndef ATV_GPU_HIP
        if (loop_->moments)
            loop_->moments->enqueue(ws, static_cast<cudaStream_t>(ctx.stream));
#endif
        if (loop_->analyze)
            analysis.enqueue();
        if (nuclear_forces && loop_->embedding)
            loop_->embedding->retrieve(site_forces_, ctx.stream);
        if (after)
            after(loop_->slot.cycle->workspace());
        pull_energy_(ctx, frame);

        if (loop_->analyze)
            loop_->populations = analysis.result();
#ifndef ATV_GPU_HIP
        if (!post_hf)
            loop_->slot.cycle->detach_reference(loop_->reference);
#endif
    }
    if (npa)
        *populations = npa->result();
    this->iterations_ = iters;
    energy_available_ = retrieve;
    last_device_sp_ = device;
    guard.complete = true;
    return iters;
}

const SCFWorkspace& RHF::reference_() const {
    if (!energy_available_ || !loop_ || !loop_->reference.C)
        throw std::runtime_error(
            "CUDA response requires a converged standalone RHF run");
    return loop_->reference;
}

template int RHF::drive_loop_<MP2>(cuda::Context&, cuda::Frame&, int, bool,
                                   bool, MP2*, bool, SelectedCI*,
                                   internal::IpRequest*, internal::EspFit*,
                                   const AfterSCF&, internal::PolarResponse*,
                                   RHF::Populations*);
#ifndef ATV_GPU_HIP
template int RHF::drive_loop_<CCSD<RHF>>(cuda::Context&, cuda::Frame&, int,
                                         bool, bool, CCSD<RHF>*, bool,
                                         SelectedCI*, internal::IpRequest*,
                                         internal::EspFit*, const AfterSCF&,
                                         internal::PolarResponse*,
                                         RHF::Populations*);
template int RHF::drive_loop_<internal::FCIDevice>(
    cuda::Context&, cuda::Frame&, int, bool, bool, internal::FCIDevice*, bool,
    SelectedCI*, internal::IpRequest*, internal::EspFit*, const AfterSCF&,
    internal::PolarResponse*, RHF::Populations*);
#endif

void RHF::build_on(cuda::Context& ctx, cuda::Frame& frame) {
    this->build_borrowed_(ctx, frame);
    if (basis == cpu::scf::BasisSet::STO3G)
        loop_->order.reserve(ctx.stream);
}

int RHF::run_nested_erased(cuda::Context& ctx, cuda::Frame& frame, int budget) {
    bool host_current = false;
#ifndef ATV_GPU_HIP
    host_current = loop_->moments.has_value();
#endif
    return drive_loop_(ctx, frame, budget,
                       compute_force && ctx.exec.forces_requested,
                       host_current);
}

void RHF::release_backend_() {
    if (!this->backend_)
        return;
    std::exception_ptr failure;
    try {
        if (this->backend_->context().stream)
            this->backend_->sync();
        this->backend_->destroy_components();
    } catch (...) {
        failure = std::current_exception();
    }
    try {
        this->backend_->shutdown();
    } catch (...) {
        if (!failure)
            failure = std::current_exception();
    }
    this->backend_.reset();
    this->built_plugins_.clear();
    if (failure)
        std::rethrow_exception(failure);
}

void RHF::destroy_on(cuda::Context& ctx, cuda::Frame& frame) {
    release_engine_();
    this->destroy_borrowed_(ctx, frame);
}

#ifndef ATV_GPU_HIP
xt::xtensor<double, 2> RHF::polarizability(cpu::Frame& frame) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](cpu::Frame& native) {
            return polarizability(native);
        });
    energy_available_ = false;
    cache_host_types(frame);
    internal::PolarResponse response;
    // Keep the electronic geometry in FP64 even with single-mode Frame storage.
    response.positions_bohr.resize(3 * frame.nlocal());
    double total = 0;
    for (int z : host_Z_)
        total += z;
    int axis = 0;
    for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
        // Center before evaluating integrals. Subtracting origin * S from
        // large first moments afterwards loses small transition dipoles.
        const auto column = frame.span(key);
        double origin = 0;
        for (std::size_t i = 0; i < frame.nlocal(); ++i)
            origin += host_Z_[i] * column[i];
        origin /= total;
        for (std::size_t i = 0; i < frame.nlocal(); ++i)
            response.positions_bohr[3 * i + axis] =
                (column[i] - origin) * units::kAngstromInBohr;
        ++axis;
    }
    xt::xtensor<double, 2> result = xt::empty<double>({3, 3});
    try {
        setup_pass(frame);
        auto& ctx = backend_->context();
        ctx.exec.forces_requested = false;
        ctx.exec.stress_requested = false;
        drive_loop_<MP2>(ctx, backend_->frame(), max_iter, false, true, nullptr,
                         false, nullptr, nullptr, nullptr, {}, &response);
        std::copy_n(response.tensor(), 9, result.data());
        // The validated packet already contains the energy. Retrieving the
        // classical Frame would round the caller's coordinates in single mode.
        release_backend_();
        frame.meta.get(kEnergy) = frame.meta.get(kEnergyElectronic) =
            energy_ha_ * units::kHartreeInEv;
    } catch (...) {
        energy_available_ = false;
        try {
            release_backend_();
        } catch (...) {
        }
        throw;
    }
    return result;
}
#endif

void RHF::run(cpu::Frame& frame) { run_(frame, {}); }
void RHF::run_(cpu::Frame& frame, const AfterSCF& after,
               Populations* populations) {
    energy_available_ = false;
    if (ATV::units::needs_conversion(frame, "electronic")) {
        ATV::units::evaluate_in(frame, "electronic", [&](cpu::Frame& native) {
            run_(native, after, populations);
        });
        return;
    }
#ifndef ATV_GPU_HIP
    struct ClearMoments {
        RhfLoopState& state;
        ~ClearMoments() { state.moments.reset(); }
    } clear{*loop_};
    if (loop_->publish_moments && !after && !populations) {
        if (!point_charges.empty())
            throw std::invalid_argument("Multipoles require unembedded RHF");
        loop_->moments.emplace();
    }
#endif
    cache_host_types(frame);
    try {
        this->setup_pass(frame);
        drive_loop_<MP2>(this->backend_->context(), this->backend_->frame(),
                         max_iter, compute_force && !populations,
                         /*host_current=*/true, nullptr, false, nullptr,
                         nullptr, nullptr, after, nullptr, populations);
        this->teardown_pass(frame, !populations && compute_force);
#ifndef ATV_GPU_HIP
        if (loop_->moments)
            loop_->moments->publish(frame);
#endif
    } catch (...) {
        energy_available_ = false;
        try {
            release_backend_();
        } catch (...) {
        }
        throw;
    }
}

void RHF::run(const cpu::Frame& frame) { run_readonly_(frame, nullptr); }

void RHF::run_readonly_(const cpu::Frame& frame, internal::IpRequest* ip,
                        internal::EspFit* esp) {
    energy_available_ = false;
    if (ATV::units::needs_conversion(frame, "electronic")) {
        auto native = ATV::units::convert(frame, "electronic");
        run_readonly_(native, ip, esp);
        return;
    }
    // Scratch so setup cannot touch the caller's columns. No retrieve:
    // to_cpu would overwrite positions, forces, and kEnergy.
    cpu::Frame scratch(frame);
    cache_host_types(scratch);
    try {
        this->setup_pass(scratch);
        drive_loop_<MP2>(this->backend_->context(), this->backend_->frame(),
                         max_iter, /*nuclear_forces=*/false,
                         /*host_current=*/true, nullptr, false, nullptr, ip,
                         esp);
        release_backend_();
    } catch (...) {
        energy_available_ = false;
        try {
            release_backend_();
        } catch (...) {
        }
        throw;
    }
}

cpu::scf::GradientResult RHF::ts_reference_(cpu::Frame& frame) {
    // Recomputing the large bare gradient introduces independent atomic
    // reduction error into the small total-minus-bare dispersion force.
    if (energy_available_ && loop_->bare
        && loop_->analyze == bool(loop_->populations)
        && frame.nlocal() == host_Z_.size()
        && std::equal(host_Z_.begin(), host_Z_.end(),
                      frame.span(kAtom_atomic_number).data())) {
        auto pos = loop_->positions.begin();
        bool same = true;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
            auto column = frame.span(key);
            same &=
                std::equal(column.data(), column.data() + frame.nlocal(), pos);
            pos += frame.nlocal();
        }
        if (same)
            return *loop_->bare;
    }
    return forces(frame);
}

cpu::scf::GradientResult RHF::forces(cpu::Frame& frame) {
    if (ATV::units::needs_conversion(frame, "electronic"))
        return ATV::units::evaluate_in(
            frame, "electronic",
            [&](cpu::Frame& native) { return forces(native); });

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
    cpu::scf::GradientResult result{std::move(f), e_ev};
    result.embedding_forces.resize({site_forces_.size(), std::size_t{3}});
    for (std::size_t i = 0; i < site_forces_.size(); ++i) {
        const auto& site = site_forces_[i];
        result.embedding_forces(i, 0) = site.fx;
        result.embedding_forces(i, 1) = site.fy;
        result.embedding_forces(i, 2) = site.fz;
    }
    if (point_charges.empty() && basis == cpu::scf::BasisSet::STO3G
        && loop_->reference.device_sp_shells) {
        loop_->positions.clear();
        for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
            auto column = frame.span(key);
            loop_->positions.insert(loop_->positions.end(), column.data(),
                                    column.data() + natm);
        }
        loop_->bare = result;
    }
    return result;
}

} // namespace scf
} // namespace cuda
} // namespace ATV

#endif // ATV_HAS_HF
