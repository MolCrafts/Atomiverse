#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/planewave/internal/ts_dispersion.cuh"
/// @file cuda/planewave/pw.cu
/// @brief cuda::pw::PW — GPU plane-wave SCF method object.
///
/// Mirrors the CPU SCF loop in src/cpu/planewave/pw.cpp stage for
/// stage. Problem assembly (`setup_pw_problem`) and the per-k table binding
/// stay on the host — they are geometry work, not per-iteration work. Both
/// halves of the iteration are device-resident:
///
///   * band side — `internal::DeviceBandSolver` (cuFFT + cuBLAS Davidson),
///   * density side — `internal::DeviceDensity` (ρ(G) → V_H → V_xc (LSDA or
///     PBE GGA) → V_eff(r) → Pulay mixing → energy/residual reductions).
///
/// The band side is geometry-hoisted too: `build_kpoints` uploads every per-k
/// table (G→FFT map, T(G), q = k+G, KB descriptors, initial Davidson subspace)
/// once per run, so `bind_kpoint` allocates nothing, copies nothing across
/// PCIe and synchronizes nothing.
///
/// The Davidson subspace eigenproblem runs on device too (Jacobi sweeps).
/// Fixed and Fermi-Dirac runs capture the whole loop in one conditional graph
/// (`DeviceBandSolver::enqueue_scf`); the header lists what the host steps.

#include "atomiverse/cuda/planewave/pw.cuh"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/internal/convergence.h"
#include "atomiverse/cpu/planewave/internal/dispersion_term.h"
#include "atomiverse/cpu/planewave/internal/mp1_fill.h"
#include "atomiverse/cpu/planewave/internal/nc_potential.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cpu/planewave/internal/pw_workspace.h"
#include "atomiverse/cpu/planewave/internal/restricted_bands.h"
#include "atomiverse/cpu/planewave/rounded_units.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/planewave/internal/device_density.cuh"
#include "atomiverse/cuda/planewave/internal/device_solver.cuh"
#include "atomiverse/cuda/planewave/internal/frozen_functional_virial.cuh"
#include "atomiverse/cuda/planewave/internal/periodic_dispersion.cuh"
#include "atomiverse/cuda/planewave/internal/pw_forces.cuh"
#include "atomiverse/cuda/planewave/internal/pw_stress.cuh"
#include "atomiverse/electronic/smearing.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <exception>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV::cuda::pw
{

namespace
{
bool frozen_functional_admitted(bool spin, electronic::Smearing filling, cpu::xc::XCType type,
                                const cpu::pw::internal::PWSetup& p) noexcept
{
    const bool fermi_dirac = filling == electronic::Smearing::fermi_dirac;
    // Restricted fixed/FD and collinear FD share one chemical potential;
    // fixed filling permits an empty minority channel. Collinear spin
    // is admitted at Gamma only; restricted FD also on general meshes.
    return (filling == electronic::Smearing::none || fermi_dirac) &&
           (cpu::xc::internal::is_slater_lsda(type) || cpu::xc::has_pbe_correlation(type)) &&
           p.mesh.kg.kpoints.size() == p.mesh.gv_k.size() &&
           ((p.mesh.gv_k.size() == 1 && p.mesh.gv_k[0].kvec.norm_squared() == 0) ||
            (!spin && fermi_dirac && p.mesh.gv_k.size() > 1));
}
using Step = std::function<void(int)>;
class PwStage final : public cuda::Component
{
    Step* step_;
    ATV::pw::Phase phase_;
    const char* name_;

  public:
    PwStage(Step& step, ATV::pw::Phase phase, const char* name) : step_(&step), phase_(phase), name_(name) {}
    [[nodiscard]] std::string name() const override { return name_; }
    void launch(const cuda::LaunchContext& ctx) override
    {
        if (ctx.at(phase_) && *step_)
            (*step_)(static_cast<int>(ctx.step));
    }
};
class PwConverged final : public cuda::Criterion
{
    const bool* gate_;

  public:
    explicit PwConverged(const bool& gate) : gate_(&gate) {}
    [[nodiscard]] bool contributes_to_convergence() const override { return true; }
    [[nodiscard]] std::string name() const override { return "pw_converged"; }
    ATV::Verdict verdict(const cuda::LoopState& /*state*/) override
    {
        return *gate_ ? ATV::Verdict::Converged : ATV::Verdict::Continue;
    }
};

// Download only the real system geometry at a nested execution boundary.
// The PW basis setup is host-side; density/orbitals stay in their device state.
cpu::Frame host_geometry(const cuda::Frame& device, cudaStream_t stream)
{
    const int n = device.n_atoms();
    if (n > 0 && !device.atoms.atomic_number)
    {
        throw std::invalid_argument(std::string("cuda::pw::PW: parent frame has no species column; ") +
                                    atom_field_how_to("atomic_number"));
    }
    if (n <= 0 || !device.atoms.x || !device.atoms.y || !device.atoms.z || !device.box)
        throw std::invalid_argument("cuda::pw::PW: incomplete parent geometry");
    cpu::Frame host(n);
    const pos_t* primary[3] = {device.atoms.x, device.atoms.y, device.atoms.z};
    [[maybe_unused]] const pos_t* correction[3] = {device.atoms.x_corr, device.atoms.y_corr, device.atoms.z_corr};
    if constexpr (kPositionCorrection)
    {
        for (const auto* column : correction)
        {
            if (!column)
                throw std::invalid_argument("cuda::pw::PW: missing position correction");
        }
    }
    std::array<std::vector<pos_t>, 3> hi;
    std::array<std::vector<pos_t>, 3> lo;
    for (int d = 0; d < 3; ++d)
    {
        hi[d].resize(n);
        lo[d].assign(n, static_cast<pos_t>(0));
    }
    std::vector<int> types(n);
    geom_t cell[9];
    // Host destinations must outlive queued D2H work, including a later
    // transfer failure. Construct this guard after every destination buffer.
    bool pending = true;
    const ATV::detail::ScopeExit transfers([&pending, stream] {
        if (pending)
            cudaStreamSynchronize(stream);
    });
    for (int d = 0; d < 3; ++d)
    {
        ATV_CUDA_CHECK(cudaMemcpyAsync(hi[d].data(), primary[d], n * sizeof(pos_t), cudaMemcpyDeviceToHost, stream));
        if constexpr (kPositionCorrection)
        {
            ATV_CUDA_CHECK(
                cudaMemcpyAsync(lo[d].data(), correction[d], n * sizeof(pos_t), cudaMemcpyDeviceToHost, stream));
        }
    }
    ATV_CUDA_CHECK(
        cudaMemcpyAsync(types.data(), device.atoms.atomic_number, n * sizeof(int), cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(cell, device.box, sizeof(cell), cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    pending = false;
    auto x = host.span(kAtom_x);
    auto y = host.span(kAtom_y);
    auto z = host.span(kAtom_z);
    auto type = host.span(kAtom_atomic_number);
    for (int i = 0; i < n; ++i)
    {
        x[i] = load_position(hi[0].data(), lo[0].data(), i);
        y[i] = load_position(hi[1].data(), lo[1].data(), i);
        z[i] = load_position(hi[2].data(), lo[2].data(), i);
        type[i] = types[i];
    }
    Mat3 matrix;
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
            matrix(i, j) = cell[3 * i + j];
    }
    host.box.set_cell(matrix);
    return host;
}

struct ScalarPublication
{
    double energy;
    double virial[6];
};
__global__ void accumulate_scalars(SystemScalars* scalars, ScalarPublication value, bool stress)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
    {
        scalars->energy += value.energy;
        if (stress)
        {
            for (int k = 0; k < 6; ++k)
                scalars->stress[k] += value.virial[k];
        }
    }
}
} // namespace

struct PwLoopState
{
    Step veff, diagonalize, density, mix;
    bool gate = false;
    PwStage veff_stage{veff, ATV::pw::Phase::veff, "pw_veff_stage"};
    PwStage diag_stage{diagonalize, ATV::pw::Phase::diagonalize, "pw_diagonalize_stage"};
    PwStage density_stage{density, ATV::pw::Phase::density, "pw_density_stage"};
    PwStage mix_stage{mix, ATV::pw::Phase::mix, "pw_mix_stage"};
    PwConverged criterion{gate};
    void clear()
    {
        veff = {};
        diagonalize = {};
        density = {};
        mix = {};
    }
};

// Members borrow from the ones above them and are destroyed first.
struct PW::DeviceState
{
    std::unique_ptr<internal::DeviceDensity> density;
    std::unique_ptr<internal::DeviceBandSolver> bands;
    std::unique_ptr<internal::FrozenFunctionalWorkspace> frozen;
};

PW::PW(std::vector<std::shared_ptr<const ::ATV::electronic::NormConservingPotential>> potentials, double ecut_ry,
       int k_mesh, cpu::xc::XCType xc, ATV::pw::Dispersion dispersion)
    : cpu::pw::PWParameters("cuda::pw::PW", std::move(potentials), ecut_ry, k_mesh, xc, std::move(dispersion)),
      loop_(std::make_unique<PwLoopState>())
{
    // One admission rule for restricted and collinear paths; each PBE-family
    // functional selects the shared physical parameters used by its kernel.
    if (!cpu::xc::internal::is_slater_lsda(xc) && !cpu::xc::has_pbe_correlation(xc))
    {
        throw std::invalid_argument("cuda::pw::PW: device XC supports LSDA, PZ81, PBE, PBEsol, revPBE, RPBE and "
                                    "PW86PBE");
    }
    const auto& term = this->dispersion();
    if (!std::holds_alternative<std::monostate>(term) && !std::holds_alternative<ATV::pw::TS>(term))
        dispersion_device_ = std::make_unique<internal::PeriodicDispersion>();
    this->on(ATV::pw::Phase::veff).add_ref(loop_->veff_stage);
    this->on(ATV::pw::Phase::diagonalize).add_ref(loop_->diag_stage);
    this->on(ATV::pw::Phase::density).add_ref(loop_->density_stage);
    this->on(ATV::pw::Phase::mix).add_ref(loop_->mix_stage);
    this->add_criterion_ref(loop_->criterion);
    cuda::Driver<ATV::pw::Phase>::build();
}
PW::~PW()
{
    try
    {
        release_backend_();
    }
    catch (...) // NOLINT(bugprone-empty-catch): release_backend_ frees everything before it throws
    {
    }
}
// NOLINTNEXTLINE(bugprone-exception-escape): moving a method while its loop dispatches has to end the program
PW::PW(PW&& other) noexcept
    : cuda::Driver<ATV::pw::Phase>(static_cast<cuda::Driver<ATV::pw::Phase>&&>(other)),
      cpu::pw::PWParameters(static_cast<cpu::pw::PWParameters&&>(other)), built_(other.built_),
      result_(std::move(other.result_)), loop_(std::move(other.loop_)), cached_stress_(std::move(other.cached_stress_)),
      dispersion_device_(std::move(other.dispersion_device_)), device_(std::move(other.device_))
{
    other.built_ = false;
    other.result_ = PWResult{};
    other.cached_stress_.reset();
}

void PW::require_loop_() const
{
    if (!loop_)
        throw std::logic_error("cuda::pw::PW: moved-from method has no loop");
}

void PW::build(const cpu::Frame& reference)
{
    if (units::needs_conversion(reference, "electronic"))
    {
        auto native = units::convert(reference, "electronic");
        build(native);
        return;
    }
    cpu::pw::internal::assign_nc_species(reference, potentials());
    built_ = true;
}

void PW::release_backend_()
{
    if (!this->backend_)
        return;
    std::exception_ptr failure;
    try
    {
        this->backend_->sync();
        this->backend_->destroy_components();
    }
    catch (...)
    {
        failure = std::current_exception();
    }
    device_.reset(); // before its stream
    try
    {
        this->backend_->shutdown();
    }
    catch (...)
    {
        if (!failure)
            failure = std::current_exception();
    }
    this->backend_.reset();
    this->built_plugins_.clear();
    if (failure)
        std::rethrow_exception(failure);
}

void PW::drive_stages_(cuda::Context& ctx, cuda::Frame& frame, int budget)
{
    const ATV::detail::ScopeExit restore([&ctx, saved = ctx.loop, loop = loop_.get()] {
        ctx.loop = saved;
        loop->clear();
    });
    loop_->gate = false;
    this->status_.reset();
    this->metrics_ = ConvergenceMetrics{};
    ctx.loop.status = &this->status_;
    ctx.loop.metrics = &this->metrics_;
    const int cap = budget < 0 ? max_iter() : budget;
    double previous_energy = 0;
    for (int iter = 0; iter < cap; ++iter)
    {
        this->mutable_outer_status().reset();
        if (this->backend_ && &this->backend_->context() == &ctx && &this->backend_->frame() == &frame)
        {
            this->step_once(iter);
        }
        else
        {
            this->step_borrowed_(ctx, frame, iter);
        }
        this->metrics_.energy = result_.energy_ha * units::kHartreeInEv;
        this->metrics_.energy_change =
            iter == 0 ? std::numeric_limits<double>::infinity() : std::abs(this->metrics_.energy - previous_energy);
        previous_energy = this->metrics_.energy;
        if (this->poll_criteria_(iter, frame, ctx) != ATV::Verdict::Continue)
            break;
    }
    result_.converged = this->converged();
}

std::array<int, 2> PW::prepare_(const cpu::Frame& frame, cpu::pw::internal::PWSetup& prob,
                                cpu::pw::internal::PWWorkspace& ws) const
{
    // ── Shared problem assembly (identical to the CPU backend) ──
    cpu::pw::internal::setup_pw_problem(frame, potentials(), ecut_ry(), k_mesh(), prob, ws,
                                        fft_grid().value_or(std::array<int, 3>{}));

    const int n_elec = prob.ions.n_elec;
    if (spin_polarized())
        return cpu::pw::internal::collinear_occupations(n_elec, multiplicity(), "cuda::pw::PW::calc_energy");
    // Fixed closed-shell occupations require even n_elec. Metallic smear
    // fills fractional occupations and accepts odd valence counts (Al).
    if (smearing() == ATV::electronic::Smearing::none)
        cpu::pw::internal::require_closed_shell(n_elec, "cuda::pw::PW::calc_energy");
    return {n_elec / 2, n_elec - n_elec / 2};
}

PW::DerivativePublication PW::evaluate_(const cpu::Frame& frame, const cpu::pw::internal::PWSetup& prob,
                                        cpu::pw::internal::PWWorkspace& ws, const std::array<int, 2>& spin_occupations,
                                        cuda::Context& ctx, cuda::Frame& device, int budget,
                                        std::vector<std::array<double, 3>>* forces_out,
                                        std::array<double, 6>* stress_out, cuda::Frame* force_target, bool* stress_kept)
{
    auto* term_device = dispersion_device_.get();
    // Geometry only: enqueued ahead of the SCF on the same stream, with its
    // result staged into pinned memory before the first SCF kernel.
    if (term_device)
        term_device->enqueue(frame, dispersion(), static_cast<cudaStream_t>(ctx.stream));
    const auto publication = evaluate_electronic_(frame, prob, ws, spin_occupations, ctx, device, budget, forces_out,
                                                  stress_out, force_target, stress_kept);
    if (!term_device)
        return publication;
    // A committed publication already put the electronic energy, virial and
    // forces on the device frame: the term joins them there. An ordinary
    // nested publication put only forces on the device; energy and virial
    // reach it through the host result below.
    if (publication == DerivativePublication::device_committed)
    {
        term_device->publish(device, force_target != nullptr, stress_out != nullptr, true);
    }
    else if (force_target)
    {
        term_device->publish(*force_target, true, false, false);
    }
    // The host result needs the energy. The SCF's own host reads on this
    // stream already passed the staged copy, so this wait does not stall.
    const auto term = term_device->wait();
    cpu::pw::internal::add_dispersion_energy(term[0], result_);
    cpu::pw::internal::add_dispersion_derivatives(frame.box.volume(), term.data() + 7, term.data() + 1, forces_out,
                                                  stress_out);
    return publication;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): one variant of the loop per occupation scheme; they share the state above them
PW::DerivativePublication PW::evaluate_electronic_(const cpu::Frame& frame, const cpu::pw::internal::PWSetup& prob,
                                                   cpu::pw::internal::PWWorkspace& ws,
                                                   const std::array<int, 2>& spin_occupations, cuda::Context& ctx,
                                                   cuda::Frame& device, int budget,
                                                   std::vector<std::array<double, 3>>* forces_out,
                                                   std::array<double, 6>* stress_out, cuda::Frame* force_target,
                                                   bool* stress_kept)
{
    const ATV::detail::ScopeExit clear_callbacks([loop = loop_.get()] { loop->clear(); });
    const bool frozen_slice = frozen_functional_admitted(spin_polarized(), smearing(), xc(), prob);
    // The legacy device force path has no core-charge term; NLCC forces come
    // only from the closed-form slice. Strain-FD stress is energy based and
    // carries the core through every strained setup.
    if (!prob.ions.core.empty() && !frozen_slice && (forces_out || force_target))
    {
        throw std::invalid_argument("cuda::pw::PW: NLCC forces need Gamma RKS fixed/FD, collinear "
                                    "Gamma fixed or FD, or restricted FD on a "
                                    "k mesh");
    }

    const bool use_smear = smearing() != ATV::electronic::Smearing::none;
    const int n_kpts = static_cast<int>(prob.mesh.kg.kpoints.size());
    // Fixed and Fermi-Dirac occupations on the plain PW plan run as one
    // resident device graph: Davidson, filling, density, mixing and the
    // convergence test all stay on the stream; the host reads one FermiState at
    // the end. Gaussian and Methfessel-Paxton filling, added components or
    // criteria and a runtime without conditional graphs are host-stepped below.
    const int limit = budget < 0 ? max_iter() : budget;
    // A parent step and a derivative both need the self-consistent state: the
    // energy of an unfinished SCF is not variational and its forces are wrong
    // at first order. A standalone energy reports `converged` instead.
    const auto require_converged = [&] {
        if (result_.converged || !(this->borrowed_backend_ || forces_out || stress_out || force_target))
            return;
        char state[96];
        std::snprintf(state, sizeof state, "%d iterations (density residual %.2e, tol %.2e)", result_.iterations,
                      this->metrics_.residual, tol());
        throw std::runtime_error(std::string("cuda::pw::PW: SCF did not converge in ") + state +
                                 (this->borrowed_backend_ ? ". A nested evaluation" : ". A derivative") +
                                 " requires a converged SCF: raise max_iter, lower mix_beta, "
                                 "increase pulay_depth or use smearing for a metal.");
    };
#if defined(ATV_GPU_HIP) || CUDART_VERSION < 12040
    constexpr bool resident = false;
#else
    const bool resident = (smearing() == electronic::Smearing::fermi_dirac || !use_smear) && limit > 0 &&
                          this->criteria_.size() == 1 && this->criteria_[0] == &loop_->criterion &&
                          this->plan_.components().size() == 5;
#endif
    const bool gamma = n_kpts == 1 && prob.mesh.gv_k[0].kvec.norm_squared() == 0;
    if (xc() == cpu::xc::XCType::PZ81 && !(resident && gamma && (use_smear || spin_polarized())))
    {
        throw std::invalid_argument("cuda::pw::PW: PZ81 requires the resident "
                                    "Gamma FD or fixed spin SCF plan");
    }

    // Keep the accepted result and its stress through input validation.
    cached_stress_.reset();
    result_ = PWResult{};
    const int n_elec = prob.ions.n_elec;
    const int n_alpha = spin_occupations[0];
    const int n_beta = spin_occupations[1];
    result_.magnetization = spin_polarized() ? n_alpha - n_beta : 0;

    // Mixing members are the method's, not the workspace defaults. The device
    // mixer reads them through DeviceDensity's constructor; the workspace
    // fields are kept in sync so the host `ws` never lies about the run.
    ws.mix_beta = static_cast<AccReal>(mix_beta());
    ws.pulay_depth = pulay_depth();

    // Band count: fixed occ uses n_elec/2 (or max spin channel); smear uses
    // ceil(n_e/2) + extra_bands so empty states sit near E_F for the μ search.
    int n_bands = spin_polarized() ? std::max({n_alpha, n_beta, 1}) : prob.n_bands;
    if (use_smear)
    {
        const int n_occ_ceil = std::max((n_elec + 1) / 2, 1);
        n_bands = std::max({n_bands, n_occ_ceil + extra_bands(), 1});
    }
    const AccReal vol_bohr = prob.ions.vol_bohr;
    // The prepared cell volume is
    // stable for the whole run; the k-loop no longer touches ws at all.
    const AccReal omega_bohr = ws.omega;

    const auto smear_kind = smearing();
    const AccReal degauss_ha =
        static_cast<AccReal>(degauss()) * static_cast<AccReal>(cpu::pw::rounded_units::rydberg_to_hartree);

    // No MPI k-point distribution on this backend: every rank owns every k.
    result_.n_kpts = n_kpts;
    result_.n_kpts_local = n_kpts;

    // Device state: one upload of the G-sphere tables and the atomic ρ(G)
    // seed, then nothing scientific leaves the GPU. Density and bands run on
    // the execution owner's stream, so all SCF stages and the final
    // publication stay ordered. A mounted method keeps the state and reloads
    // it here when the shape is unchanged.
    if (!device_)
        device_ = std::make_unique<DeviceState>();
    auto* const stream = static_cast<cudaStream_t>(ctx.stream);
    const auto grid = prob.grid();
    if (device_->density && device_->density->fits(grid, pulay_depth(), xc(), spin_polarized(), stream))
    {
        device_->density->reset(grid, ws.density().total, mix_beta(), n_alpha, n_beta, n_elec);
    }
    else
    {
        device_->density.reset(); // its memory first
        device_->density =
            std::make_unique<internal::DeviceDensity>(grid, ws.density().total, mix_beta(), pulay_depth(), xc(),
                                                      spin_polarized(), n_alpha, n_beta, n_elec, stream);
    }
    auto& den = *device_->density;
    // The constructor threshold is the shared CPU/CUDA band residual target.
    // The restricted loops, resident or host-stepped, approach it with
    // BandTolerance; the spin-polarized ones solve every sweep to it.
    const double band_target = cpu::pw::internal::band_residual_target(tol());
    if (!device_->bands || !device_->bands->fits(ws.fft_nx, ws.fft_ny, ws.fft_nz, n_bands, stream, band_target))
    {
        device_->bands.reset();
        device_->bands =
            std::make_unique<internal::DeviceBandSolver>(ws.fft_nx, ws.fft_ny, ws.fft_nz, n_bands, stream, band_target);
    }
    auto& solver = *device_->bands;
    solver.bind_grids(den.density_accumulator(), den.effective_potential());
    // Every per-k table (G→FFT map, T(G), q = k+G, KB descriptors, initial
    // Davidson subspace) is geometry — built and uploaded once, here.
    solver.build_kpoints(prob.mesh, prob.ions.positions, prob.ions.vol_bohr, ws.wfc);
    internal::FrozenFunctionalWorkspace* frozen = nullptr;
    if (frozen_slice && (forces_out || stress_out || force_target))
    {
        device_->frozen = std::make_unique<internal::FrozenFunctionalWorkspace>(
            frame, prob.ions, prob.gv0, prob.mesh, n_bands, xc(), smearing(), degauss_ha,
            spin_polarized()
                ? std::optional<internal::CollinearSpin>{internal::CollinearSpin{
                      use_smear ? std::nullopt : std::optional<internal::FixedSpinOccupations>{{n_alpha, n_beta}}}}
                : std::nullopt,
            stream, (forces_out != nullptr) || (force_target != nullptr), stress_out != nullptr, band_target,
            std::move(device_->frozen));
        frozen = device_->frozen.get();
    }
    solver.ensure_ritz_cache(spin_polarized() ? 2 : 1);

    // Same convergence policy object the CPU backend uses (warmup = 2); the
    // device reduces ‖ρ − ρ_old‖₂ itself, so feed the norm overload.
    const auto density_target = !use_smear && !spin_polarized() && fft_grid()
                                    ? cpu::pw::internal::fixed_grid_density_target(tol())
                                    : static_cast<AccReal>(tol());
    cpu::pw::internal::ConvergenceCheck conv{density_target, 2};

    // Cross-phase scalars retain the original association and spin bookkeeping.
    AccReal e_band = 0;
    cpu::pw::internal::RestrictedBands bands(use_smear && !spin_polarized() ? n_kpts : 0);
    std::unique_ptr<internal::TsDispersion> ts;
    if (const auto* model = std::get_if<ATV::pw::TS>(&dispersion()))
    {
        if (!resident || !gamma || !use_smear || spin_polarized() || !frozen_slice)
            throw std::invalid_argument("CUDA PW TS requires resident restricted Gamma Fermi-Dirac");
        ts = std::make_unique<internal::TsDispersion>(frame, prob, model->shell_tolerance_ha, den.stream());
        den.set_dispersion(ts.get());
    }
    auto publish_scf = [&](const internal::FermiState& final) {
        constexpr double ry = cpu::pw::rounded_units::rydberg_to_hartree;
        if (ts)
            ts->publish(result_);
        result_.iterations = final.iterations;
        result_.energy_ha = final.energy;
        result_.energy = final.energy / ry;
        result_.n_elec_occ = final.charge;
        result_.magnetization = final.magnetization;
        result_.n_dn = spin_polarized() ? final.beta : final.charge / 2;
        const auto occupations = solver.spin_occupations();
        result_.scf_occupations.assign(occupations.begin(), occupations.end());
        result_.e_fermi = final.mu / ry;
        result_.e_entropy = final.entropy_energy / ry;
        this->metrics_.residual = final.residual;
        this->metrics_.energy = final.energy * units::kHartreeInEv;
        this->metrics_.energy_change = final.iterations == 1
                                           ? std::numeric_limits<double>::infinity()
                                           : std::abs(final.energy - final.previous) * units::kHartreeInEv;
        loop_->gate = final.converged;
        this->poll_criteria_(final.iterations - 1, device, ctx);
        result_.converged = this->converged();
    };
    if (resident)
    {
        this->status_.reset();
        this->metrics_ = ConvergenceMetrics{};
        solver.enqueue_scf(den, spin_polarized() ? 2 : 1, n_elec, degauss_ha, vol_bohr, prob.ions.ew_total,
                           density_target, limit, prob.mesh.kg.weights, frozen ? frozen->scf_destination() : nullptr,
                           use_smear ? -1 : n_alpha);
        if (ts)
            ts->stage();
        if (!frozen)
            publish_scf(solver.retrieve_fermi());
    }
    else if (spin_polarized() && use_smear)
    {
        AccReal mu_ha = 0;
        AccReal entropy_sum = 0;
        AccReal n_up = 0;
        AccReal n_dn = 0;
        const int n_bs = n_bands;
        std::vector<std::vector<AccReal>> evals_sk(2 * n_kpts);
        loop_->veff = [&](int /*iter*/) {
            den.sync_total_rho();
            den.hartree();
            den.exchange_correlation_spin();
        };
        loop_->diagonalize = [&](int iter) {
            for (int s = 0; s < 2; ++s)
            {
                den.assemble_veff_spin(s);
                for (int ik = 0; ik < n_kpts; ++ik)
                {
                    // Each channel's previous Ritz vectors enrich its seeds;
                    // the stash also feeds the density rebuild below.
                    solver.bind_kpoint(ik);
                    solver.solve(ws.eigenvalues, 40, band_target, iter > 0, s);
                    solver.stash_ritz(s);
                    auto& ev = evals_sk[s * n_kpts + ik];
                    ev.assign(ws.eigenvalues.begin(), ws.eigenvalues.end());
                    if (static_cast<int>(ev.size()) > n_bs)
                        ev.resize(static_cast<std::size_t>(n_bs));
                }
            }

            std::vector<AccReal> all_evals;
            std::vector<AccReal> all_weights;
            all_evals.reserve(static_cast<std::size_t>(2) * n_kpts * n_bs);
            all_weights.reserve(static_cast<std::size_t>(2) * n_kpts * n_bs);
            for (int s = 0; s < 2; ++s)
            {
                for (int ik = 0; ik < n_kpts; ++ik)
                {
                    const AccReal w = prob.mesh.kg.weights[static_cast<std::size_t>(ik)];
                    const auto& ev = evals_sk[s * n_kpts + ik];
                    for (int b = 0; b < n_bs && b < static_cast<int>(ev.size()); ++b)
                    {
                        all_evals.push_back(ev[static_cast<std::size_t>(b)]);
                        all_weights.push_back(w);
                    }
                }
            }
            mu_ha = ATV::electronic::find_fermi_level(all_evals, all_weights, static_cast<AccReal>(n_elec), degauss_ha,
                                                      smear_kind, mp_order(), static_cast<AccReal>(1));

            e_band = 0;
            auto fill = cpu::pw::internal::fill_pw_spectrum(all_evals, all_weights, mu_ha, degauss_ha, smear_kind,
                                                            mp_order(), static_cast<AccReal>(1), n_elec);
            entropy_sum = fill.entropy;
            std::size_t offset = 0;
            n_up = 0;
            n_dn = 0;
            for (int s = 0; s < 2; ++s)
            {
                den.zero_accumulator();
                for (int ik = 0; ik < n_kpts; ++ik)
                {
                    // The stashed orbitals are this sweep's solution: no
                    // second Davidson solve at the same potential.
                    solver.load_ritz(ik, s);
                    const AccReal w = prob.mesh.kg.weights[static_cast<std::size_t>(ik)];
                    const auto& ev = evals_sk[s * n_kpts + ik];
                    const auto* occ = fill.occ.data() + offset;
                    AccReal n_s = 0;
                    for (std::size_t b = 0; b < ev.size(); ++b)
                    {
                        e_band += w * ev[b] * occ[b];
                        n_s += w * occ[b];
                    }
                    if (s == 0)
                    {
                        n_up += n_s;
                    }
                    else
                    {
                        n_dn += n_s;
                    }
                    solver.accumulate_density(w, omega_bohr, occ, static_cast<int>(ev.size()));
                    offset += ev.size();
                }
                den.collect_spin_out(s);
            }
            result_.scf_occupations = std::move(fill.occ);
        };
        // Spin outputs are collected inside each spin's shared accumulator
        // lane above; no separate extraction is needed at this phase.
        loop_->density = {};
        loop_->mix = [&](int iter) {
            den.mix_spin(iter);
            const auto s = den.reduce_spin(static_cast<double>(vol_bohr));
            ws.E_xc = static_cast<AccReal>(s.e_xc);
            auto terms = cpu::pw::internal::combine_energy_terms(
                e_band, static_cast<AccReal>(s.e_h), static_cast<AccReal>(s.e_xc_int), static_cast<AccReal>(s.e_loc),
                ws.E_xc, prob.ions.ew_total);
            terms.e_one =
                e_band - static_cast<AccReal>(2.0) * static_cast<AccReal>(s.e_h) - static_cast<AccReal>(s.e_xc_int);
            const AccReal e_ent_ha = -degauss_ha * entropy_sum;
            terms.total = terms.e_one + static_cast<AccReal>(s.e_h) + ws.E_xc + prob.ions.ew_total + e_ent_ha;
            cpu::pw::internal::log_iteration_energy(terms, ws, prob.ions.ew_total, iter);
            result_.iterations = iter + 1;
            result_.energy_ha = static_cast<double>(terms.total);
            result_.energy = result_.energy_ha / cpu::pw::rounded_units::rydberg_to_hartree;
            result_.magnetization = static_cast<double>(n_up - n_dn);
            result_.n_elec_occ = static_cast<double>(n_up + n_dn);
            result_.n_dn = n_dn;
            result_.e_fermi = static_cast<double>(mu_ha) / cpu::pw::rounded_units::rydberg_to_hartree;
            result_.e_entropy = static_cast<double>(e_ent_ha) / cpu::pw::rounded_units::rydberg_to_hartree;
            this->metrics_.residual = s.resid;
            loop_->gate = conv.step(static_cast<AccReal>(s.resid));
        };
        drive_stages_(ctx, device, budget);
    }
    else if (spin_polarized())
    {
        const int n_occ[2] = {n_alpha, n_beta};
        loop_->veff = [&](int /*iter*/) {
            den.sync_total_rho();
            den.hartree();
            den.exchange_correlation_spin();
        };
        loop_->diagonalize = [&](int /*iter*/) {
            e_band = 0;
            for (int s = 0; s < 2; ++s)
            {
                den.assemble_veff_spin(s);
                den.zero_accumulator();
                for (int ik = 0; ik < n_kpts; ++ik)
                {
                    solver.bind_kpoint(ik);
                    solver.solve(ws.eigenvalues, 40, band_target, false, 0);
                    const AccReal weight = prob.mesh.kg.weights[ik];
                    for (int b = 0; b < n_occ[s]; ++b)
                        e_band += weight * ws.eigenvalues[b]; // spin-orbital
                    // f = 1 per occupied spin-orbital (CPU accumulate_kpoint).
                    solver.accumulate_density(weight, omega_bohr, n_occ[s], 1.0);
                }
                den.collect_spin_out(s);
            }
        };
        // Spin outputs are collected inside each spin's shared accumulator
        // lane above; no separate extraction is needed at this phase.
        loop_->density = {};
        loop_->mix = [&](int iter) {
            den.mix_spin(iter);
            const auto s = den.reduce_spin(static_cast<double>(vol_bohr));
            ws.E_xc = static_cast<AccReal>(s.e_xc);

            // Spin energy: e_one = e_band − 2 e_h − ∫(ρ↑V↑+ρ↓V↓).
            auto terms = cpu::pw::internal::combine_energy_terms(
                e_band, static_cast<AccReal>(s.e_h), static_cast<AccReal>(s.e_xc_int), static_cast<AccReal>(s.e_loc),
                ws.E_xc, prob.ions.ew_total);
            terms.e_one =
                e_band - static_cast<AccReal>(2.0) * static_cast<AccReal>(s.e_h) - static_cast<AccReal>(s.e_xc_int);
            terms.total = terms.e_one + static_cast<AccReal>(s.e_h) + ws.E_xc + prob.ions.ew_total;

            cpu::pw::internal::log_iteration_energy(terms, ws, prob.ions.ew_total, iter);

            result_.iterations = iter + 1;
            result_.energy_ha = static_cast<double>(terms.total);
            result_.energy = result_.energy_ha / cpu::pw::rounded_units::rydberg_to_hartree;

            this->metrics_.residual = s.resid;
            loop_->gate = conv.step(static_cast<AccReal>(s.resid));
        };
        drive_stages_(ctx, device, budget);
    }
    else if (use_smear)
    {
        cpu::pw::internal::BandTolerance band_tol{tol()};
        loop_->veff = [&](int) {
            den.hartree();
            den.exchange_correlation();
            den.assemble_veff();
        };
        // Shared CPU/CUDA band-residual schedule (convergence.h); only a sweep
        // at the final target may satisfy the unmixed density test. Ritz
        // vectors of the previous sweep seed every sweep after the first.
        loop_->diagonalize = [&](int iter) {
            for (int ik = 0; ik < n_kpts; ++ik)
            {
                solver.bind_kpoint(ik);
                solver.solve(ws.eigenvalues, 40, band_tol.current(), iter > 0, 0);
                bands.store(ik, {ws.eigenvalues.data(), ws.eigenvalues.size()}, n_bands);
                solver.stash_ritz(0);
            }

            bands.fill(prob.mesh.kg.weights, n_elec, degauss_ha, smear_kind, mp_order());
            den.zero_accumulator();
            for (int ik = 0; ik < n_kpts; ++ik)
            {
                solver.load_ritz(ik, 0);
                const AccReal weight = prob.mesh.kg.weights[static_cast<std::size_t>(ik)];
                const auto occ = bands.occupation_row(ik);
                const int nb = static_cast<int>(occ.size());
                solver.accumulate_density(weight, omega_bohr, occ.data(), nb);
            }
        };
        loop_->density = [&](int) { den.collect(); };
        loop_->mix = [&](int iter) {
            den.mix(iter);
            const auto s = den.reduce(static_cast<double>(vol_bohr));
            ws.E_xc = static_cast<AccReal>(s.e_xc);

            const auto terms = cpu::pw::internal::combine_energy_terms(
                bands.band_energy_ha(), static_cast<AccReal>(s.e_h), static_cast<AccReal>(s.e_xc_int),
                static_cast<AccReal>(s.e_loc), ws.E_xc, prob.ions.ew_total);
            cpu::pw::internal::log_iteration_energy(terms, ws, prob.ions.ew_total, iter);

            result_.iterations = iter + 1;
            bands.publish(result_, terms.total);

            this->metrics_.residual = s.resid;
            loop_->gate = conv.step(static_cast<AccReal>(s.resid)) && band_tol.at_target();
            band_tol.tighten(static_cast<AccReal>(s.resid));
        };
        drive_stages_(ctx, device, budget);
    }
    else
    {
        cpu::pw::internal::BandTolerance band_tol{tol()};
        loop_->veff = [&](int /*iter*/) {
            den.hartree();              // PoissonSolver::step
            den.exchange_correlation(); // XCBuilder::step(ws, xc)
            den.assemble_veff();        // VeffBuilder::step
        };
        // The schedule of the resident graph (begin_sweep): only a sweep at the
        // final target may satisfy the density test, and the orbitals of the
        // previous sweep seed every sweep after the first.
        loop_->diagonalize = [&](int iter) {
            den.zero_accumulator(); // DensityBuilder::begin

            e_band = 0;
            for (int ik = 0; ik < n_kpts; ++ik)
            {
                // The per-k workspace rebinding that used to live here — G-sphere,
                // KB/atomic-wfc table copies, the T(G) refill — was rebuilding
                // geometry that cannot change inside the SCF. It now happens once
                // in build_kpoints(); binding is a pointer swap.
                solver.bind_kpoint(ik);
                solver.solve(ws.eigenvalues, 40, cpu::pw::internal::fixed_band_solve_target(band_tol.current()),
                             iter > 0, 0);
                solver.stash_ritz(0);

                const AccReal weight = prob.mesh.kg.weights[ik];
                // Eigenvalues are the only band-side quantity the host needs;
                // they are already in ws (the Davidson subspace solve is a host
                // step). No wavefunction or density array is read back.
                for (int b = 0; b < n_bands; ++b)
                    e_band += weight * ws.eigenvalues[b] * static_cast<AccReal>(2);

                solver.accumulate_density(weight, omega_bohr);
            }
        };
        loop_->density = [&](int /*iter*/) { den.collect(); };
        loop_->mix = [&](int iter) {
            // Match iteration_energy and DensityBuilder::finish. Pulay can
            // make the update small even when the SCF residual is large.
            const auto s = den.reduce(static_cast<double>(vol_bohr), true);
            den.mix(iter);

            // The shared logger reads ws.E_xc; every other host density-side
            // array is stale after W2 and is deliberately never read again.
            ws.E_xc = static_cast<AccReal>(s.e_xc);

            // The SHARED decomposition. `iteration_energy` itself cannot be
            // called: its Parseval G-loop reads ws.rho_G / ws.V_*_G, which after
            // W2 live only on the device. Its combiner half can, and does — one
            // definition of e_one / total for both backends, so the
            // catastrophic-cancellation term order cannot drift apart.
            const auto terms = cpu::pw::internal::combine_energy_terms(
                e_band, static_cast<AccReal>(s.e_h), static_cast<AccReal>(s.e_xc_int), static_cast<AccReal>(s.e_loc),
                ws.E_xc, prob.ions.ew_total);

            cpu::pw::internal::log_iteration_energy(terms, ws, prob.ions.ew_total, iter);

            result_.iterations = iter + 1;
            result_.energy_ha = static_cast<double>(terms.total);
            result_.energy = result_.energy_ha / cpu::pw::rounded_units::rydberg_to_hartree;

            this->metrics_.residual = s.resid;
            loop_->gate = conv.step(static_cast<AccReal>(s.resid)) && band_tol.at_target();
            band_tol.tighten(static_cast<AccReal>(s.resid));
        };
        drive_stages_(ctx, device, budget);
    }

    if (!use_smear && result_.iterations > 0)
        result_.n_elec_occ = n_elec;
    if (!resident && result_.iterations > 0 && (!spin_polarized() || !use_smear))
        result_.n_dn = spin_polarized() ? n_beta : result_.n_elec_occ / 2;

    // The convergence of a resident SCF with derivatives is known only after
    // the single readback in finish(); the device gates publication on it.
    if (!(resident && frozen))
        require_converged();
    if (frozen)
    {
        const auto status = frozen->finish(den, solver, result_, forces_out, stress_out,
                                           this->borrowed_backend_ ? &device : nullptr, bands.occupations());
        if (resident)
            publish_scf(frozen->scf_result());
        require_converged();
        if (status == internal::FrozenFinishResult::complete)
        {
            if (stress_kept)
                *stress_kept = true;
            return this->borrowed_backend_ ? DerivativePublication::device_committed : DerivativePublication::ordinary;
        }
        if (ts)
            throw std::runtime_error("CUDA PW TS requires certified derivatives");
        // A stress only kept for a later stress() call is not worth the
        // fallback's strain solves; that later call computes it on demand.
        if (stress_kept != nullptr)
            stress_out = nullptr;
        if (!prob.ions.core.empty() && (forces_out || force_target))
        {
            throw std::runtime_error("cuda::pw::PW: NLCC forces outside the closed-form spin XC "
                                     "domain are not implemented");
        }
        std::array<double, 6> legacy_sigma{};
        std::vector<std::array<double, 3>> legacy_force;
        // Unsupported finite XC domain only: retain the old same-accepted-state
        // stress then force ordering, and stage both candidates before commit.
        if (stress_out)
            legacy_sigma = internal::pw_stress_from_state(frame, *this, prob.strain_reference(), den, n_alpha, n_beta);
        if (forces_out || force_target)
        {
            legacy_force = internal::pw_forces_analytic_impl(
                frame, den, solver, prob.ions, prob.gv0, prob.mesh.kg.weights, ws.eigenvalues, band_target, n_alpha,
                n_beta, use_smear, n_elec, smear_kind, static_cast<double>(degauss_ha), mp_order(), nullptr);
        }
        frozen->commit_fallback(den, result_, legacy_force, legacy_sigma, this->borrowed_backend_ ? &device : nullptr);
        if (forces_out)
            *forces_out = std::move(legacy_force);
        if (stress_out)
            *stress_out = legacy_sigma;
        return this->borrowed_backend_ ? DerivativePublication::device_committed : DerivativePublication::ordinary;
    }
    // Both derivatives consume this same solve, before its device state is freed.
    // The stress capture must precede the force epilogue's refreshed potentials.
    if (stress_out)
    {
        *stress_out = internal::pw_stress_from_state(frame, *this, prob.strain_reference(), den,
                                                     spin_polarized() ? n_alpha : -1, spin_polarized() ? n_beta : -1);
    }
    if (forces_out || force_target)
    {
        auto force = internal::pw_forces_analytic_impl(frame, den, solver, prob.ions, prob.gv0, prob.mesh.kg.weights,
                                                       ws.eigenvalues, band_target, spin_polarized() ? n_alpha : -1,
                                                       spin_polarized() ? n_beta : -1, use_smear, n_elec, smear_kind,
                                                       static_cast<double>(degauss_ha), mp_order(), force_target);
        if (forces_out)
            *forces_out = std::move(force);
    }
    return DerivativePublication::ordinary;
}

PWResult& PW::evaluate_(const cpu::Frame& geometry, std::vector<std::array<double, 3>>* forces_out,
                        std::array<double, 6>* stress_out)
{
    if (units::needs_conversion(geometry, "electronic"))
    {
        auto native = units::convert(geometry, "electronic");
        return evaluate_(native, forces_out, stress_out);
    }
    // A forces solve on the closed-form slice kept σ for this geometry and
    // settings: a following stress-only request reuses it and the result.
    if (stress_out && !forces_out && cached_stress_ &&
        cached_stress_->key == cpu::pw::internal::solve_key(geometry, *this))
    {
        *stress_out = cached_stress_->sigma;
        return result_;
    }
    require_loop_();
    if (stress_out && !(geometry.box.volume() > 0))
        throw std::invalid_argument("cuda::pw::PW::calc_stress: non-positive cell volume");
    if (this->borrowed_backend_)
        throw std::logic_error("cuda::pw::PW: standalone entry while mounted on a parent");
    // Incorporate bindings/criteria added after construction or a prior solve.
    // In particular, verdict-only criteria need their lifecycle-only entries.
    cuda::Driver<ATV::pw::Phase>::build();
    cpu::pw::internal::PWSetup problem;
    cpu::pw::internal::PWWorkspace ws;
    const auto occupations = prepare_(geometry, problem, ws);
    built_ = true;
    // On the closed-form slice the virial costs one more assembly over the
    // same certified final bands, so a forces-only request also keeps σ for
    // a following stress() at the same geometry and settings.
    std::array<double, 6> speculative{};
    bool stress_kept = false;
    const bool keep_stress = (forces_out != nullptr) && (stress_out == nullptr) && geometry.box.volume() > 0 &&
                             frozen_functional_admitted(spin_polarized(), smearing(), xc(), problem);
    if (keep_stress)
        stress_out = &speculative;
    // Materialize the actual input system, never an empty scheduling Frame.
    // The caller's arrays and metadata are published only by its chosen entry.
    cpu::Frame scratch(geometry);
    try
    {
        this->setup_pass(scratch);
        evaluate_(geometry, problem, ws, occupations, this->backend_->context(), this->backend_->frame(), max_iter(),
                  forces_out, stress_out, nullptr, keep_stress ? &stress_kept : nullptr);
        release_backend_();
        if (stress_kept)
            cached_stress_ = CachedStress{cpu::pw::internal::solve_key(geometry, *this), speculative};
    }
    catch (...)
    {
        if (loop_)
            loop_->clear();
        try
        {
            release_backend_();
        }
        catch (...) // NOLINT(bugprone-empty-catch): the first failure is the one to report
        {
        }
        throw;
    }
    return result_;
}
PWResult& PW::calc_energy(const cpu::Frame& frame) { return evaluate_(frame, nullptr, nullptr); }
PWResult& PW::calc_energy(cpu::Frame& frame)
{
    if (units::needs_conversion(frame, "electronic"))
    {
        return units::evaluate_in(frame, "electronic",
                                  [&](cpu::Frame& native) -> PWResult& { return calc_energy(native); });
    }
    PWResult& res = evaluate_(frame, nullptr, nullptr);
    frame.meta.get(kEnergy) = res.energy * cpu::pw::rounded_units::rydberg_to_ev;
    return res;
}
PWResult& PW::calc_forces(cpu::Frame& frame)
{
    using cpu::pw::internal::Derivatives;
    Derivatives::evaluate(*this, frame, Derivatives::Request::forces);
    return result_;
}

std::array<double, 6> PW::calc_stress(cpu::Frame& frame)
{
    using cpu::pw::internal::Derivatives;
    return Derivatives::evaluate(*this, frame, Derivatives::Request::stress);
}

void PW::build_on(cuda::Context& ctx, cuda::Frame& frame)
{
    require_loop_();
    if (std::holds_alternative<ATV::pw::TS>(dispersion()))
    {
        throw std::invalid_argument("CUDA PW TS requires standalone execution. Nested evaluations "
                                    "cannot rebuild the TS grid during a parent step.");
    }
    this->build_borrowed_(ctx, frame);
}
void PW::destroy_on(cuda::Context& ctx, cuda::Frame& frame)
{
    if (loop_)
        loop_->clear();
    if (device_ && ctx.exec.backend == this->borrowed_backend_)
    {
        ATV_CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
        device_.reset();
    }
    this->destroy_borrowed_(ctx, frame);
}
int PW::run_nested_erased(cuda::Context& ctx, cuda::Frame& device, int budget)
{
    require_loop_();
    if (!this->borrowed_backend_ || ctx.exec.backend != this->borrowed_backend_ || this->borrowed_frame_ != &device)
        throw std::logic_error("cuda::pw::PW: nested entry requires a matching parent");
    if (!device.scalars || (ctx.exec.forces_requested && (!device.atoms.fx || !device.atoms.fy || !device.atoms.fz)))
        throw std::invalid_argument("cuda::pw::PW: parent Frame has incomplete output columns");
    auto* const stream = static_cast<cudaStream_t>(ctx.stream);
    cpu::Frame geometry = host_geometry(device, stream);
    cpu::pw::internal::PWSetup problem;
    cpu::pw::internal::PWWorkspace ws;
    const auto occupations = prepare_(geometry, problem, ws);
    std::array<double, 6> sigma{};
    const auto publication =
        evaluate_(geometry, problem, ws, occupations, ctx, device, budget, nullptr,
                  ctx.exec.stress_requested ? &sigma : nullptr, ctx.exec.forces_requested ? &device : nullptr);
    if (!device.scalars)
        throw std::invalid_argument("cuda::pw::PW: parent Frame has no scalars");
    if (publication != DerivativePublication::device_committed)
    {
        ScalarPublication value{};
        value.energy = result_.energy * cpu::pw::rounded_units::rydberg_to_ev;
        for (int k = 0; k < 6; ++k)
            value.virial[k] = sigma[k] * geometry.box.volume();
        accumulate_scalars<<<1, 1, 0, stream>>>(device.scalars, value, ctx.exec.stress_requested);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    return result_.iterations;
}

} // namespace ATV::cuda::pw
