/// @file cpu/planewave/pw_solver.cpp
/// @brief PW implementation — orchestrates the internal step helpers
///        through the plane-wave SCF self-consistency cycle.
///
/// Low-level callers construct `PW` explicitly and execute its
/// build/run lifecycle; workflow callers mount `PW` on the parent Driver.
///
/// Problem assembly (Ewald, G-vectors, FFT grids, V_loc, per-k KB
/// projectors / atomic wavefunctions on q = k+G, initial density) is the
/// shared `internal::setup_pw_problem()` — the same routine the CUDA
/// backend uses, so the two backends stay numerically aligned. This file
/// owns only the CPU SCF loop.
///
/// MPI: when built with `ATV_HAS_MPI` and MPI is initialized, k-points
/// are distributed round-robin across `MPI_COMM_WORLD`; the band-energy
/// scalar and the real-space density accumulation are Allreduced each
/// SCF iteration, so all ranks hold the identical mixed density and
/// take identical convergence decisions.

#include "atomiverse/cpu/planewave/pw_solver.h"
#include "atomiverse/cpu/units/frame.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/internal/convergence.h"
#include "atomiverse/cpu/planewave/internal/davidson.h"
#include "atomiverse/cpu/planewave/internal/density_builder.h"
#include "atomiverse/cpu/planewave/internal/dispersion_term.h"
#include "atomiverse/cpu/planewave/internal/ewald.h"
#include "atomiverse/cpu/planewave/internal/frozen_functional_virial.h"
#include "atomiverse/cpu/planewave/internal/g_vector.h"
#include "atomiverse/cpu/planewave/internal/mp1_fill.h"
#include "atomiverse/cpu/planewave/internal/nc_potential.h"
#include "atomiverse/cpu/planewave/internal/periodic_d2.h"
#include "atomiverse/cpu/planewave/internal/periodic_d3.h"
#include "atomiverse/cpu/planewave/internal/poisson.h"
#include "atomiverse/cpu/planewave/internal/pw_final_state.h"
#include "atomiverse/cpu/planewave/internal/pw_forces.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cpu/planewave/internal/pw_stress.h"
#include "atomiverse/cpu/planewave/internal/pw_workspace.h"
#include "atomiverse/cpu/planewave/internal/restricted_bands.h"
#include "atomiverse/cpu/planewave/internal/scf_loop.h"
#include "atomiverse/cpu/planewave/internal/solve_key.h"
#include "atomiverse/cpu/planewave/internal/ts_dispersion.h"
#include "atomiverse/cpu/planewave/internal/veff_builder.h"
#include "atomiverse/cpu/planewave/internal/xc_builder.h"
#include "atomiverse/cpu/planewave/rounded_units.h"
#include "atomiverse/electronic/smearing.h"

#ifdef ATV_HAS_MPI
#include <mpi.h>
#endif

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ATV {
namespace cpu {
namespace pw {

namespace {

/// @brief MPI layout for the k-point round-robin distribution.
struct MpiLayout {
    int rank = 0;
    int nprocs = 1;
    bool active = false; ///< true only when MPI is built AND initialized.
};

MpiLayout mpi_layout() {
    MpiLayout layout;
#ifdef ATV_HAS_MPI
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (initialized) {
        MPI_Comm_rank(MPI_COMM_WORLD, &layout.rank);
        MPI_Comm_size(MPI_COMM_WORLD, &layout.nprocs);
        layout.active = (layout.nprocs > 1);
    }
#endif
    return layout;
}

#ifdef ATV_HAS_MPI
MPI_Datatype mpi_real_type() {
    return sizeof(AccReal) == sizeof(double) ? MPI_DOUBLE : MPI_FLOAT;
}
#endif

} // namespace

// ── PW ────────────────────────────────────────────────────────────

// Out-of-line where internal::* are complete types (required for the
// unique_ptr members over forward-declared helpers).
PW::PW(std::vector<
           std::shared_ptr<const ::ATV::electronic::NormConservingPotential>>
           pp,
       double ecut, int k, cpu::xc::XCType xc_in,
       ATV::pw::Dispersion dispersion_in, bool rounded_pw92_in,
       std::optional<double> rho)
    : potentials(std::move(pp)), ecut_ry(ecut),
      ecutrho_ry(internal::resolve_ecutrho_ry(ecut, rho)), k_mesh(k), xc(xc_in),
      dispersion(dispersion_in), rounded_pw92(rounded_pw92_in) {
    if (rounded_pw92 && !cpu::xc::has_pbe_correlation(xc))
        throw std::invalid_argument(
            "PW: rounded_pw92 requires PBE-family correlation");
    internal::validate_dispersion(dispersion, xc);
    internal::validate_nc_providers(potentials, "PW");
}

namespace internal {
/// Final bands of one SCF, extracted on the first derivative that needs them.
struct FinalStateCache {
    SolveKey key;
    std::optional<FinalBandState> bands;
};
} // namespace internal

PW::~PW() = default;
PW::PW(PW&&) = default;

// ── PW Driver node: multi-path stage skeleton ────────────────────────
//
// All product SCF paths (restricted / collinear × fixed-occ / metallic
// smear) wire path-local StepFns onto the same pw::Phase stages and share
// drive_stage_loop_. No free residual `for (iter) { … break; }` on product.

void PW::reset_built_driver_() {
    // Only the method's path-local callbacks are replaced. User stages and
    // criteria must survive a new geometry, solver path or standalone call.
    const auto internal_stage = [&](const cpu::Component* component) {
        return component == veff_stage_.get() || component == diag_stage_.get()
               || component == density_stage_.get()
               || component == mix_stage_.get()
               || component == converged_stage_.get();
    };
    // Finish any old execution before releasing the stages its Plan borrows.
    this->backend_.reset();
    this->mutation_lock_ = nullptr;
    this->built_plugins_.clear();
    std::erase_if(this->pending_, [&](const auto& binding) {
        return internal_stage(binding.component);
    });
    std::erase_if(this->criteria_, internal_stage);
    this->plan_ = {};
    veff_stage_.reset();
    diag_stage_.reset();
    density_stage_.reset();
    mix_stage_.reset();
    converged_stage_.reset();
    driver_built_ = false;
    wired_self_ = nullptr;
}

void PW::ensure_driver_built_(VeffStage::StepFn veff,
                              DiagonalizeStage::StepFn diag,
                              DensityStage::StepFn dens, MixStage::StepFn mix) {
    if (driver_built_) {
        if (wired_self_ == this)
            return;
        reset_built_driver_();
    }

    veff_stage_ = std::make_unique<VeffStage>(std::move(veff));
    diag_stage_ = std::make_unique<DiagonalizeStage>(std::move(diag));
    density_stage_ = std::make_unique<DensityStage>(std::move(dens));
    mix_stage_ = std::make_unique<MixStage>(std::move(mix));
    converged_stage_ = std::make_unique<PwConverged>(loop_converged_);

    this->on(ATV::pw::Phase::veff).add_ref(*veff_stage_);
    this->on(ATV::pw::Phase::diagonalize).add_ref(*diag_stage_);
    this->on(ATV::pw::Phase::density).add_ref(*density_stage_);
    this->on(ATV::pw::Phase::mix).add_ref(*mix_stage_);
    this->add_criterion_ref(*converged_stage_);

    this->set_serial_on_replica();
    cpu::Driver<ATV::pw::Phase>::build();
    driver_built_ = true;
    wired_self_ = this;
}

bool PW::drive_stage_loop_(int max_iter_in, PWResult& res,
                           const cpu::Frame& reference) {
    // Stages are wired from this run's prologue. Standalone stages receive an
    // owned geometry snapshot; nested stages use the parent's actual Frame.
    loop_converged_ = false;
    if (converged_stage_)
        converged_stage_->reset();
    // Include user bindings and criterion lifecycle entries added since the
    // previous solve before either standalone setup or parent-plan admission.
    cpu::Driver<ATV::pw::Phase>::build();

    // Nested: the stage plan runs on the parent Runtime for this solve.
    // Standalone: this method is the root loop and owns its backend.
    cpu::Runtime* const host = nested_active_ ? host_runtime_ : nullptr;
    struct HostGuard {
        PW& self;
        cpu::Runtime* host = nullptr;
        cpu::Context* ctx = nullptr;
        LoopServices saved{};
        ~HostGuard() {
            if (ctx)
                ctx->loop = saved;
            if (host)
                host->destroy_plan(self.plan());
        }
    } host_guard{*this};
    cpu::Frame loop_frame;
    if (!host)
        loop_frame = reference;
    if (host) {
        host->build_plan(this->plan());
        host_guard.host = host;
        host_guard.ctx = &host->context();
        host_guard.saved = host_guard.ctx->loop;
        host_guard.ctx->loop.status = &this->mutable_outer_status();
        host_guard.ctx->loop.metrics = &this->metrics_;
        this->metrics_ = ConvergenceMetrics{};
    } else {
        setup_pass(loop_frame);
    }

    int executed = 0;
    for (int iter = 0; iter < max_iter_in; ++iter) {
        mutable_outer_status().reset();
        ++executed;
        res.iterations = executed;
        if (host) {
            host->step_plan(this->plan(), iter);
            if (this->poll_criteria_(iter, host->frame(), *host_guard.ctx)
                != ATV::Verdict::Continue)
                break;
        } else {
            step_once(iter);
            if (poll_criteria_(iter) != ATV::Verdict::Continue)
                break;
        }
    }
    if (!host)
        teardown_pass();

    const bool conv = this->converged() || loop_converged_;
    res.converged = conv;
    return conv;
}

void PW::build(const cpu::Frame& reference) {
    if (units::needs_conversion(reference, "electronic")) {
        const auto native = units::convert(reference, "electronic");
        build(native);
        return;
    }

    internal::assign_nc_species(reference, potentials);
    if (!poisson_) {
        poisson_ = std::make_unique<internal::PoissonSolver>();
        xc_ = std::make_unique<internal::XCBuilder>(rounded_pw92);
        veff_ = std::make_unique<internal::VeffBuilder>();
        density_ = std::make_unique<internal::DensityBuilder>();
    }
    built_ = true;
}

PWResult& PW::run(const cpu::Frame& frame) {
    if (units::needs_conversion(frame, "electronic")) {
        const auto native = units::convert(frame, "electronic");
        return run(native);
    }

    return run_native_(frame, nullptr);
}

PWResult& PW::run_native_(const Frame& frame, const PW* spin_reference) {
    // Any SCF replaces the state a cached derivative final state belongs to.
    final_state_.reset();
    dispersion_term_.reset();
    // Lazy build — convenience for callers that skip explicit build().
    if (!built_)
        build(frame);

    if (spin_polarized) {
        if (multiplicity < 1)
            throw std::invalid_argument(
                "PW::run: multiplicity must be >= 1 when spin_polarized");
    }

    const auto layout = mpi_layout();
    const bool log_rank0 = (layout.rank == 0);

    // ── Shared problem assembly (identical to the CUDA backend) ──
    // Admission may call third-party radial physics. Preserve the accepted
    // problem/result until the complete candidate has been assembled.
    auto candidate = std::make_unique<internal::PWSetup>();
    auto scratch = std::make_unique<internal::PWWorkspace>();
    internal::setup_pw_problem(frame, potentials, ecut_ry, k_mesh, *candidate,
                               *scratch, fft_grid, ecutrho_ry);
    workspace_ = std::move(scratch);
    setup_ = std::move(candidate);
    result_ = PWResult{};
    const auto& prob = *setup_;
    auto& ws = *workspace_;
    const int n_kpts = static_cast<int>(prob.mesh.kg.kpoints.size());
    // Round-robin distribution observables (the scaling gate reads these):
    // rank r owns k-points {r, r+nprocs, ...} — the exact count of every
    // `for (ik = rank; ik < n_kpts; ik += nprocs)` loop below. Serial /
    // MPI-uninitialized layouts are rank 0 of 1, so all k are local.
    result_.n_kpts = n_kpts;
    result_.n_kpts_local =
        n_kpts / layout.nprocs + (layout.rank < n_kpts % layout.nprocs ? 1 : 0);
    const int n_elec = prob.ions.n_elec;
    const AccReal vol_bohr = prob.ions.vol_bohr;
    ws.mix_beta = AccReal(mix_beta);
    ws.pulay_depth = pulay_depth;

    // Declared here rather than beside the band count below because the
    // occupation split needs it: metallic smearing is what makes an odd
    // valence-electron count legal on the restricted path.
    const bool use_smear = (smearing != ATV::electronic::Smearing::none);

    std::unique_ptr<internal::TsDispersion> ts;
    if (const auto* model = std::get_if<ATV::pw::TS>(&dispersion)) {
        if (spin_polarized || k_mesh != 1
            || smearing != electronic::Smearing::fermi_dirac)
            throw std::invalid_argument(
                "PW TS requires restricted Gamma Fermi-Dirac occupations");
        ws.ts_local_G.resize(prob.V_loc_G.size());
        result_.ts_volumes.reserve(frame.nlocal());
        result_.ts_ratios.reserve(frame.nlocal());
        ts = std::make_unique<internal::TsDispersion>(
            frame, prob, model->shell_tolerance_ha);
    }
    double ts_correction = 0;

    // Collinear occupation split: N↑ − N↓ = multiplicity − 1, N↑ + N↓ = n_elec.
    int n_alpha = n_elec / 2;
    int n_beta = n_elec - n_alpha;
    if (spin_polarized) {
        const int mag = multiplicity - 1; // 2S
        if ((n_elec + mag) % 2 != 0 || mag > n_elec)
            throw std::invalid_argument(
                "PW::run: n_elec and multiplicity have incompatible parity "
                "(need N↑,N↓ non-negative integers)");
        n_alpha = (n_elec + mag) / 2;
        n_beta = (n_elec - mag) / 2;
        ws.nspin = 2;
        result_.magnetization = static_cast<double>(mag);
        const std::size_t ng = static_cast<std::size_t>(ws.n_g);
        ws.rho_spin_G.resize(2);
        ws.rho_spin_G_old.resize(2);
        ws.V_xc_spin_G.resize(2);
        for (int s = 0; s < 2; ++s) {
            ws.rho_spin_G[s].resize({ng});
            ws.rho_spin_G_old[s].resize({ng});
            ws.V_xc_spin_G[s].resize({ng});
        }
        if (spin_reference) {
            internal::seed_strained_spin_density(
                *spin_reference->setup_, spin_reference->workspace_->density(),
                prob, ws);
        } else {
            // A uniform empty-spin guess can converge to a different magnetic
            // state across infinitesimal strains. Use the GTH atomic seed.
            if (n_beta == 0 && cpu::xc::is_pbe_family(xc)
                && smearing == electronic::Smearing::methfessel_paxton
                && mp_order == 1)
                internal::seed_gth_spin_density(prob, potentials, ws);
            // Seed spin densities by splitting the atomic total density.
            const AccReal fa = (n_elec > 0) ? AccReal(n_alpha) / AccReal(n_elec)
                                            : AccReal(0.5);
            const AccReal fb =
                (n_elec > 0) ? AccReal(n_beta) / AccReal(n_elec) : AccReal(0.5);
            for (int ig = 0; ig < ws.n_g; ++ig) {
                ws.rho_spin_G[0][ig] = fa * ws.rho_G[ig];
                ws.rho_spin_G[1][ig] = fb * ws.rho_G[ig];
            }
        }
        for (int ig = 0; ig < ws.n_g; ++ig) {
            ws.rho_spin_G_old[0][ig] = ws.rho_spin_G[0][ig];
            ws.rho_spin_G_old[1][ig] = ws.rho_spin_G[1][ig];
        }
    } else {
        // Same gate the force and stress paths apply, for the same reason:
        // without smearing the restricted path derives its band count as
        // n_elec / 2, so an odd count would drop an electron and converge on
        // a different system than the one asked for. Refusing an energy the
        // gradient paths already refuse is what keeps the three in step.
        if (!use_smear)
            internal::require_closed_shell(n_elec, "PW::run");
        ws.nspin = 1;
        result_.magnetization = 0;
    }

    const int n_bands_a = std::max(n_alpha, 1);
    const int n_bands_b = std::max(n_beta, 1);
    const int n_bands =
        spin_polarized ? std::max(n_bands_a, n_bands_b) : prob.n_bands;
    // Restricted band count stays n_elec/2 from setup.
    const int n_bands_r = spin_polarized ? n_bands : prob.n_bands;
    if (use_smear && (!std::isfinite(degauss) || !(degauss > 0.0)))
        throw std::invalid_argument(
            "PW::run: degauss must be > 0 [Ry] when smearing is enabled");
    int n_bands_eff = n_bands_r;
    if (use_smear) {
        // Empty states near E_F: ceil(N_e/2) + extra_bands (per spin channel
        // when collinear; closed-shell band when restricted).
        const int n_occ_ceil = std::max((prob.ions.n_elec + 1) / 2, 1);
        n_bands_eff = n_occ_ceil + std::max(extra_bands, 0);
        if (spin_polarized)
            n_bands_eff = std::max(n_bands_eff, n_bands_r);
    }
    const AccReal degauss_ha =
        AccReal(degauss) * AccReal(rounded_units::rydberg_to_hartree);
    ATV::electronic::Smearing smear_kind =
        ATV::electronic::Smearing::fermi_dirac;
    if (smearing == ATV::electronic::Smearing::fermi_dirac)
        smear_kind = ATV::electronic::Smearing::fermi_dirac;
    else if (smearing == ATV::electronic::Smearing::methfessel_paxton)
        smear_kind = ATV::electronic::Smearing::methfessel_paxton;
    else if (smearing == ATV::electronic::Smearing::gaussian)
        smear_kind = ATV::electronic::Smearing::gaussian;

    if (log_rank0)
        ATV_INFO("[pw] start atoms={} elec={} bands={} ecut_ry={} {} "
                 "k_mesh={} ranks={} spin={} mult={} Na={} Nb={} smear={}",
                 frame.nlocal(), n_elec, n_bands_eff, ecut_ry, "NC provider",
                 k_mesh, layout.nprocs, spin_polarized ? 2 : 1, multiplicity,
                 n_alpha, n_beta, use_smear ? 1 : 0);

    // ── Step-helper preparation (grid-sized scratch) ──
    xc_->configure_spin(*this);
    xc_->prepare(ws);
    veff_->prepare(ws);
    density_->reset(ws);
    // Davidson subspace: collinear smear uses n_bands_eff states per spin;
    // fixed-occ collinear uses max(N↑,N↓); restricted uses n_bands_eff.
    const int n_dav =
        spin_polarized ? (use_smear ? n_bands_eff : n_bands_r) : n_bands_eff;
    if (!davidson_ || davidson_bands_ != n_dav) {
        davidson_ = std::make_unique<internal::DavidsonSolver>(
            n_dav, internal::band_residual_target(tol), 40);
        davidson_bands_ = n_dav;
    }
    const auto band_target = internal::band_residual_target(tol);
    davidson_->set_tolerance(
        use_smear || spin_polarized
            ? band_target
            : internal::fixed_band_solve_target(band_target));
    // V(G-G') needs only the actual Fourier support, whereas nonlinear
    // XC quadrature retains the padded setup grid. Use a smaller smooth
    // even length only if both V and every k-sphere difference fit strictly
    // below Nyquist. Transform the new potential once per SCF sweep.
    internal::PWWorkspace compact;
    auto& band_ws =
        internal::prepare_band_workspace(ws, compact, prob.mesh.gv_k);
    density_->prepare(use_smear && !spin_polarized ? band_ws : ws);
    internal::DensityBuilder compact_density;
    const bool compact_spin = spin_polarized && compact.fft;
    if (compact_spin)
        compact_density.prepare(compact);
    auto& spin_density = compact_spin ? compact_density : *density_;

    const auto update_spin_potential = [&]() {
        for (int ig = 0; ig < ws.n_g; ++ig)
            ws.rho_G[ig] = ws.rho_spin_G[0][ig] + ws.rho_spin_G[1][ig];
        poisson_->step(ws);
        xc_->step_spin(ws, xc);
    };
    const auto transform_spin_potential = [&](int s) {
        for (int ig = 0; ig < ws.n_g; ++ig)
            ws.V_xc_G[ig] = ws.V_xc_spin_G[s][ig];
        veff_->step(ws, &band_ws);
    };
    const auto extract_spin_density =
        [&](xt::xarray<std::complex<AccReal>>& rho) {
#ifdef ATV_HAS_MPI
            if (layout.active) {
                MPI_Allreduce(MPI_IN_PLACE, spin_density.accumulation(),
                              band_ws.nr, mpi_real_type(), MPI_SUM,
                              MPI_COMM_WORLD);
            }
#endif
            spin_density.extract(band_ws, rho);
        };
    davidson_->prepare(band_ws, &prob.mesh);
    std::vector<internal::ProjectorPanel> panels(n_kpts);
    for (int ik = layout.rank; ik < n_kpts; ik += layout.nprocs)
        panels[ik].prepare(prob.mesh.point(ik), n_dav);
    const auto density_target = !use_smear && !spin_polarized && fft_grid[0]
                                    ? internal::fixed_grid_density_target(tol)
                                    : AccReal(tol);
    internal::ConvergenceCheck convergence{density_target, 2};
    // Publish the actual accepted-iteration energy and mixing residual before
    // user mix stages/criteria run, with the same eV metric convention as CUDA.
    const auto publish_metrics = [&](AccReal energy_ha, AccReal residual,
                                     int iteration) {
        const double previous = metrics_.energy;
        metrics_.energy = static_cast<double>(energy_ha) * units::kHartreeInEv;
        metrics_.residual = static_cast<double>(residual);
        metrics_.energy_change = iteration == 0
                                     ? std::numeric_limits<double>::infinity()
                                     : std::abs(metrics_.energy - previous);
    };

    // ── SCF loop (all product paths → Driver stages) ──
    // Path-local StepFns capture prologue state; drive_stage_loop_ owns
    // iteration + PwConverged. Residual free `for (iter) { break; }` is gone.
    // Share independent Davidson seeds across smeared spins at each
    // k point, with fresh pools for each geometry. Ritz vectors stay separate.
    std::vector<std::vector<std::complex<AccReal>>> seeds(n_kpts);
    const auto initial_point = band_ws.point();
    for (int ik = layout.rank; ik < n_kpts; ik += layout.nprocs) {
        band_ws.bind(prob.mesh.point(ik));
        davidson_->prepare_seeds(band_ws, seeds[ik]);
    }
    band_ws.bind(initial_point);
    if (use_smear || !spin_polarized)
        reset_built_driver_();
    // After removing internal stages, any remaining user stage or criterion
    // can observe or accept an iterate, so it needs the full solve.
    const bool can_predict = criteria_.empty() && pending_.empty();
    if (use_smear && spin_polarized) {
        // Collinear UKS + metallic smearing: shared μ over spin-orbitals,
        // signed MP weights per (spin,k,band); M = N↑−N↓ is self-consistent.
        const int n_bs = n_bands_eff;
        auto& wfc_sk = ws.wfc_k;
        wfc_sk.resize(static_cast<std::size_t>(2 * n_kpts));
        std::vector<std::vector<AccReal>> evals_sk(
            static_cast<std::size_t>(2 * n_kpts));
        xt::xarray<std::complex<AccReal>> rho_out[2];
        AccReal e_band = 0;
        AccReal mu_ha = AccReal(0);
        AccReal n_occ = AccReal(0);
        AccReal n_up = AccReal(0);
        AccReal n_dn = AccReal(0);
        AccReal entropy_sum = AccReal(0);
        int iter_log = 0;

        internal::BandTolerance band_tol{tol};
        bool trial_only = false;
        ensure_driver_built_(
            /*veff=*/
            update_spin_potential,
            /*diag=*/
            [&]() {
                if (can_predict && iter_log + 1 < max_iter)
                    davidson_->set_tolerance(band_tol.current());
                else
                    davidson_->set_tolerance(
                        internal::band_residual_target(tol));
                const auto saved_point = band_ws.point();
                for (int s = 0; s < 2; ++s) {
                    // V_xc_σ / V_eff_σ live on the density G-sphere.
                    band_ws.bind(saved_point);
                    transform_spin_potential(s);

                    for (int ik = layout.rank; ik < n_kpts;
                         ik += layout.nprocs) {
                        band_ws.bind(prob.mesh.point(ik));

                        const std::size_t sk =
                            static_cast<std::size_t>(s * n_kpts + ik);
                        std::swap(band_ws.wfc, wfc_sk[sk]);
                        davidson_->step(band_ws, &seeds[ik], trial_only,
                                        &panels[ik]);
                        evals_sk[sk].assign(band_ws.eigenvalues.begin(),
                                            band_ws.eigenvalues.end());
                        if (static_cast<int>(evals_sk[sk].size()) > n_bs)
                            evals_sk[sk].resize(static_cast<std::size_t>(n_bs));
                        std::swap(band_ws.wfc, wfc_sk[sk]);
                    }
                }
                band_ws.bind(saved_point);

#ifdef ATV_HAS_MPI
                if (layout.active) {
                    std::vector<AccReal> pack(
                        static_cast<std::size_t>(2 * n_kpts * n_bs),
                        AccReal(0));
                    for (int s = 0; s < 2; ++s) {
                        for (int ik = layout.rank; ik < n_kpts;
                             ik += layout.nprocs) {
                            const auto& ev = evals_sk[static_cast<std::size_t>(
                                s * n_kpts + ik)];
                            for (int b = 0;
                                 b < n_bs && b < static_cast<int>(ev.size());
                                 ++b)
                                pack[static_cast<std::size_t>(
                                    (s * n_kpts + ik) * n_bs + b)] = ev[b];
                        }
                    }
                    MPI_Allreduce(MPI_IN_PLACE, pack.data(), 2 * n_kpts * n_bs,
                                  mpi_real_type(), MPI_SUM, MPI_COMM_WORLD);
                    for (int s = 0; s < 2; ++s) {
                        for (int ik = 0; ik < n_kpts; ++ik) {
                            auto& ev = evals_sk[static_cast<std::size_t>(
                                s * n_kpts + ik)];
                            ev.resize(static_cast<std::size_t>(n_bs));
                            for (int b = 0; b < n_bs; ++b)
                                ev[static_cast<std::size_t>(b)] =
                                    pack[static_cast<std::size_t>(
                                        (s * n_kpts + ik) * n_bs + b)];
                        }
                    }
                }
#endif
            },
            /*density=*/
            [&]() {
                const auto saved_point = band_ws.point();
                std::vector<AccReal> all_evals;
                std::vector<AccReal> all_weights;
                all_evals.reserve(static_cast<std::size_t>(2 * n_kpts * n_bs));
                all_weights.reserve(
                    static_cast<std::size_t>(2 * n_kpts * n_bs));
                for (int s = 0; s < 2; ++s) {
                    for (int ik = 0; ik < n_kpts; ++ik) {
                        const AccReal w =
                            prob.mesh.kg.weights[static_cast<std::size_t>(ik)];
                        const auto& ev =
                            evals_sk[static_cast<std::size_t>(s * n_kpts + ik)];
                        for (int b = 0;
                             b < n_bs && b < static_cast<int>(ev.size()); ++b) {
                            all_evals.push_back(
                                ev[static_cast<std::size_t>(b)]);
                            all_weights.push_back(w);
                        }
                    }
                }

                mu_ha = ATV::electronic::find_fermi_level(
                    all_evals, all_weights, AccReal(prob.ions.n_elec),
                    degauss_ha, smear_kind, mp_order, AccReal(1));

                if (all_evals.size()
                    != static_cast<std::size_t>(2 * n_kpts * n_bs))
                    throw std::runtime_error(
                        "PW spin filling: incomplete spectrum");
                auto fill = internal::fill_pw_spectrum(
                    all_evals, all_weights, mu_ha, degauss_ha, smear_kind,
                    mp_order, AccReal(1), n_elec);
                n_occ = fill.n_occ;
                entropy_sum = fill.entropy;
                n_up = n_dn = 0;
                const auto split = fill.occ.size() / 2;
                for (std::size_t i = 0; i < split; ++i) {
                    n_up += all_weights[i] * fill.occ[i];
                    n_dn += all_weights[i + split] * fill.occ[i + split];
                }

                e_band = 0;
                for (int s = 0; s < 2; ++s) {
                    spin_density.begin(band_ws);
                    for (int ik = layout.rank; ik < n_kpts;
                         ik += layout.nprocs) {
                        band_ws.bind(prob.mesh.point(ik));
                        const std::size_t sk =
                            static_cast<std::size_t>(s * n_kpts + ik);
                        std::swap(band_ws.wfc, wfc_sk[sk]);
                        band_ws.eigenvalues.resize({evals_sk[sk].size()});
                        for (std::size_t b = 0; b < evals_sk[sk].size(); ++b)
                            band_ws.eigenvalues[b] = evals_sk[sk][b];

                        const AccReal weight =
                            prob.mesh.kg.weights[static_cast<std::size_t>(ik)];
                        const auto* occ = fill.occ.data() + sk * n_bs;
                        const int nb = n_bs;
                        for (int b = 0; b < nb; ++b)
                            e_band += weight * band_ws.eigenvalues[b]
                                      * occ[static_cast<std::size_t>(b)];

                        spin_density.accumulate_kpoint(band_ws, weight, nb,
                                                       occ);
                        std::swap(band_ws.wfc, wfc_sk[sk]);
                    }
                    band_ws.bind(saved_point);

                    extract_spin_density(rho_out[s]);
                }
                result_.scf_occupations = std::move(fill.occ);

#ifdef ATV_HAS_MPI
                if (layout.active) {
                    MPI_Allreduce(MPI_IN_PLACE, &e_band, 1, mpi_real_type(),
                                  MPI_SUM, MPI_COMM_WORLD);
                }
#endif
            },
            /*mix=*/
            [&]() {
                auto terms = internal::iteration_energy(
                    ws, e_band, prob.ions.ew_total, vol_bohr);
                const AccReal e_ent_ha = -degauss_ha * entropy_sum;
                terms.total += e_ent_ha;
                const auto residual =
                    density_->mix_spin(ws, rho_out[0], rho_out[1]);
                // A warm subspace can miss a band crossing even at zero
                // residual. Confirm convergence with independent seeds and
                // always include them on the last allowed sweep.
                const bool converged = convergence.step(residual);
                loop_converged_ = converged && !trial_only
                                  && (!can_predict || band_tol.at_target()
                                      || iter_log + 1 == max_iter);
                band_tol.tighten(residual);
                trial_only =
                    can_predict && !converged && iter_log + 2 < max_iter;
                publish_metrics(terms.total, residual, iter_log);
                result_.n_dn = n_dn;
                result_.magnetization = static_cast<double>(n_up - n_dn);
                result_.n_elec_occ = static_cast<double>(n_occ);
                result_.e_fermi = static_cast<double>(mu_ha)
                                  / rounded_units::rydberg_to_hartree;

                result_.energy_ha = static_cast<double>(terms.total);
                result_.energy =
                    result_.energy_ha / rounded_units::rydberg_to_hartree;
                result_.e_entropy = static_cast<double>(e_ent_ha)
                                    / rounded_units::rydberg_to_hartree;
                internal::log_iteration_energy(terms, ws, prob.ions.ew_total,
                                               iter_log);
                ++iter_log;
            });

        const bool conv = drive_stage_loop_(max_iter, result_, frame);
        if (conv) {
            if (log_rank0)
                ATV_INFO("[pw] converged iter={} energy_ry={:.8f} "
                         "e_fermi_ry={:.6f} n_occ={:.6f} mag={:.4f}",
                         result_.iterations, result_.energy, result_.e_fermi,
                         result_.n_elec_occ, result_.magnetization);
        } else if (log_rank0) {
            ATV_WARN("[pw] not converged after {} iters energy_ry={:.8f}",
                     max_iter, result_.energy);
        }

    } else if (use_smear) {
        // Restricted metallic-smearing SCF via Driver stages.
        // Shared CPU/CUDA band-residual schedule (convergence.h): only a
        // sweep at the final residual target may satisfy the SCF test.
        internal::BandTolerance band_tol{tol};
        // Products of orbitals contain only differences of wave vectors.
        // The compact grid already resolves these for the local operator.
        band_ws.mix_beta = ws.mix_beta;
        band_ws.pulay_depth = ws.pulay_depth;
        auto& wfc_k = ws.wfc_k;
        wfc_k.resize(static_cast<std::size_t>(n_kpts));
        internal::RestrictedBands bands(n_kpts);
        int iter_log = 0;

        internal::XcPredictor predictor(
            xc == cpu::xc::XCType::PBE && !band_tol.at_target() && can_predict,
            max_iter);
        ensure_driver_built_(
            /*veff=*/
            [&]() {
                poisson_->step(ws);
                predictor.step(*xc_, ws, xc);
                if (ts)
                    ts_correction = ts->step(prob, ws, result_);
                veff_->step(ws, &band_ws);
            },
            /*diag=*/
            [&]() {
                davidson_->set_tolerance(band_tol.current());
                const auto saved_point = band_ws.point();
                for (int ik = layout.rank; ik < n_kpts; ik += layout.nprocs) {
                    band_ws.bind(prob.mesh.point(ik));
                    // Swap the stored orbitals in and out instead of copying.
                    auto& orbitals = wfc_k[static_cast<std::size_t>(ik)];
                    std::swap(band_ws.wfc, orbitals);
                    // Even a zero residual can hide a crossing. Restore the
                    // independent pool before any potentially accepted step.
                    const bool trial_only = can_predict && !band_tol.at_target()
                                            && iter_log + 1 < max_iter;
                    davidson_->step(band_ws, &seeds[ik], trial_only,
                                    &panels[ik]);
                    std::swap(band_ws.wfc, orbitals);

                    bands.store(ik,
                                {band_ws.eigenvalues.data(),
                                 band_ws.eigenvalues.size()},
                                n_bands_eff);
                }
                band_ws.bind(saved_point);

#ifdef ATV_HAS_MPI
                if (layout.active) {
                    std::vector<AccReal> pack(
                        static_cast<std::size_t>(n_kpts * n_bands_eff),
                        AccReal(0));
                    for (int ik = layout.rank; ik < n_kpts;
                         ik += layout.nprocs) {
                        const auto ev = bands.energies(ik);
                        for (int b = 0;
                             b < n_bands_eff && b < static_cast<int>(ev.size());
                             ++b)
                            pack[static_cast<std::size_t>(ik * n_bands_eff
                                                          + b)] = ev[b];
                    }
                    MPI_Allreduce(MPI_IN_PLACE, pack.data(),
                                  n_kpts * n_bands_eff, mpi_real_type(),
                                  MPI_SUM, MPI_COMM_WORLD);
                    for (int ik = 0; ik < n_kpts; ++ik)
                        bands.store(
                            ik,
                            std::span<const AccReal>(pack).subspan(
                                static_cast<std::size_t>(ik) * n_bands_eff,
                                n_bands_eff),
                            n_bands_eff);
                }
#endif
            },
            /*density=*/
            [&]() {
                const auto saved_point = band_ws.point();
                bands.fill(prob.mesh.kg.weights, prob.ions.n_elec, degauss_ha,
                           smear_kind, mp_order);

                density_->begin(band_ws);
                for (int ik = layout.rank; ik < n_kpts; ik += layout.nprocs) {
                    band_ws.bind(prob.mesh.point(ik));
                    band_ws.wfc = wfc_k[static_cast<std::size_t>(ik)];
                    const auto row = bands.energies(ik);
                    band_ws.eigenvalues.resize({row.size()});
                    std::copy(row.begin(), row.end(),
                              band_ws.eigenvalues.begin());

                    const AccReal weight =
                        prob.mesh.kg.weights[static_cast<std::size_t>(ik)];
                    const auto occ = bands.occupation_row(ik);
                    const int nb = static_cast<int>(occ.size());
                    density_->accumulate_kpoint(band_ws, weight, nb,
                                                occ.data());
                }
                band_ws.bind(saved_point);

#ifdef ATV_HAS_MPI
                if (layout.active) {
                    MPI_Allreduce(MPI_IN_PLACE, density_->accumulation(),
                                  band_ws.nr, mpi_real_type(), MPI_SUM,
                                  MPI_COMM_WORLD);
                }
#endif
            },
            /*mix=*/
            [&]() {
                // Band energies and potentials were formed at the input
                // density; finish() replaces rho_G with the mixed update.
                auto terms = internal::iteration_energy(
                    ws, bands.band_energy_ha(), prob.ions.ew_total, vol_bohr);
                terms.total += ts_correction;
                if (compact.fft)
                    compact.rho_G = std::move(ws.rho_G);
                const auto residual = density_->finish(band_ws);
                if (compact.fft)
                    ws.rho_G = std::move(compact.rho_G);
                loop_converged_ = convergence.step(residual)
                                  && band_tol.at_target()
                                  && !predictor.active();
                band_tol.tighten(residual);
                predictor.advance(iter_log, residual, band_tol.at_target());
                bands.publish(result_, terms.total);
                publish_metrics(result_.energy_ha, residual, iter_log);

                internal::log_iteration_energy(terms, ws, prob.ions.ew_total,
                                               iter_log);
                ++iter_log;
            });

        const bool conv = drive_stage_loop_(max_iter, result_, frame);
        if (conv) {
            if (log_rank0)
                ATV_INFO("[pw] converged iter={} energy_ry={:.8f} "
                         "e_fermi_ry={:.6f} n_occ={:.6f}",
                         result_.iterations, result_.energy, result_.e_fermi,
                         result_.n_elec_occ);
        } else if (log_rank0) {
            ATV_WARN("[pw] not converged after {} iters energy_ry={:.8f}",
                     max_iter, result_.energy);
        }

    } else if (spin_polarized) {
        // Collinear fixed-occupation SCF via Driver stages.
        AccReal e_band = 0;
        xt::xarray<std::complex<AccReal>> rho_out[2];
        int iter_log = 0;
        const int n_occ[2] = {n_alpha, n_beta};

        reset_built_driver_();
        ensure_driver_built_(
            /*veff=*/
            update_spin_potential,
            /*diag=*/
            [&]() {
                const auto saved_point = band_ws.point();
                e_band = 0;
                for (int s = 0; s < 2; ++s) {
                    // A zero-occupation channel contributes no band energy
                    // or density. Its unconstrained virtual solve must not
                    // replace the occupied channel's next orbital guess.
                    if (n_occ[s] == 0) {
                        rho_out[s].resize(ws.rho_G.shape());
                        std::fill(rho_out[s].begin(), rho_out[s].end(),
                                  std::complex<AccReal>(0, 0));
                        continue;
                    }
                    transform_spin_potential(s);

                    spin_density.begin(band_ws);
                    for (int ik = layout.rank; ik < n_kpts;
                         ik += layout.nprocs) {
                        band_ws.bind(prob.mesh.point(ik));

                        davidson_->step(band_ws, &seeds[ik], false,
                                        &panels[ik]);

                        const AccReal weight = prob.mesh.kg.weights[ik];
                        for (int b = 0; b < n_occ[s]; ++b)
                            e_band += weight * band_ws.eigenvalues[b];

                        spin_density.accumulate_kpoint(band_ws, weight,
                                                       n_occ[s], AccReal(1));

                        band_ws.bind(saved_point);
                    }

                    extract_spin_density(rho_out[s]);
                }

#ifdef ATV_HAS_MPI
                if (layout.active) {
                    MPI_Allreduce(MPI_IN_PLACE, &e_band, 1, mpi_real_type(),
                                  MPI_SUM, MPI_COMM_WORLD);
                }
#endif
            },
            /*density=*/
            [&]() {
                // Pre-mix bookkeeping hook (spin extract already done).
            },
            /*mix=*/
            [&]() {
                // Eigenvalues, Hartree and XC belong to the same input
                // density. Form their energy before updating that density.
                auto terms = internal::iteration_energy(
                    ws, e_band, prob.ions.ew_total, vol_bohr);
                const auto residual =
                    density_->mix_spin(ws, rho_out[0], rho_out[1]);
                loop_converged_ = convergence.step(residual);
                publish_metrics(terms.total, residual, iter_log);

                result_.energy_ha = static_cast<double>(terms.total);
                result_.energy =
                    result_.energy_ha / rounded_units::rydberg_to_hartree;
                internal::log_iteration_energy(terms, ws, prob.ions.ew_total,
                                               iter_log);
                ++iter_log;
            });

        const bool conv = drive_stage_loop_(max_iter, result_, frame);
        if (compact.fft)
            ws.wfc = std::move(compact.wfc);
        if (conv) {
            if (log_rank0)
                ATV_INFO("[pw] converged iter={} energy_ry={:.8f} mag={}",
                         result_.iterations, result_.energy,
                         result_.magnetization);
        } else if (log_rank0) {
            ATV_WARN("[pw] not converged after {} iters energy_ry={:.8f}",
                     max_iter, result_.energy);
        }

    } else {
        // ── Restricted fixed-occupation path — Driver stages ──
        AccReal e_band = 0;
        int iter_log = 0;

        ws.wfc_k.resize(n_kpts);
        internal::BandTolerance band_tol{tol};
        bool trial_only = can_predict && !band_tol.at_target() && max_iter > 1;
        ensure_driver_built_(
            /*veff=*/
            [&]() {
                poisson_->step(ws);
                xc_->step(ws, xc);
                veff_->step(ws, &band_ws);
            },
            /*diag=*/
            [&]() {
                // Only unaccepted sweeps may use the residual schedule.
                davidson_->set_tolerance(internal::fixed_band_solve_target(
                    trial_only ? band_tol.current() : band_target));
                const auto saved_point = ws.point();
                const auto band_point = band_ws.point();
                density_->begin(ws);
                e_band = 0;
                for (int ik = layout.rank; ik < n_kpts; ik += layout.nprocs) {
                    ws.bind(prob.mesh.point(ik));

                    if (compact.fft)
                        compact.bind(prob.mesh.point(ik));
                    auto& orbitals = ws.wfc_k[ik];
                    std::swap(band_ws.wfc, orbitals);
                    // Bound corrections on improving warm predictors. Once
                    // the band schedule reaches its target, fully converge
                    // even trial bands before feeding them to Pulay.
                    davidson_->step(band_ws, &seeds[ik], trial_only,
                                    &panels[ik],
                                    /*converge_trial=*/band_tol.at_target());
                    // Accumulate density on the requested grid.
                    if (compact.fft) {
                        std::swap(compact.wfc, ws.wfc);
                        std::swap(compact.eigenvalues, ws.eigenvalues);
                        compact.bind(band_point);
                    }

                    const AccReal weight = prob.mesh.kg.weights[ik];
                    for (int b = 0; b < n_bands_r; ++b)
                        e_band += weight * ws.eigenvalues[b] * AccReal(2);

                    density_->accumulate_kpoint(ws, weight, n_bands_r);
                    std::swap(ws.wfc, orbitals);

                    ws.bind(saved_point);
                }

#ifdef ATV_HAS_MPI
                if (layout.active) {
                    MPI_Allreduce(MPI_IN_PLACE, density_->accumulation(), ws.nr,
                                  mpi_real_type(), MPI_SUM, MPI_COMM_WORLD);
                    MPI_Allreduce(MPI_IN_PLACE, &e_band, 1, mpi_real_type(),
                                  MPI_SUM, MPI_COMM_WORLD);
                }
#endif
            },
            /*density=*/
            [&]() {
                // Pre-mix bookkeeping hook (accumulation already done).
            },
            /*mix=*/
            [&]() {
                // Evaluate at the density that generated this Hamiltonian,
                // before finish() saves it and applies the Pulay update.
                const auto terms = internal::iteration_energy(
                    ws, e_band, prob.ions.ew_total, vol_bohr);
                const auto residual = density_->finish(ws);
                // As for smeared spins, a crossing calls for an independent
                // seed pool before accepting a sweep. Restore it within one
                // decade of convergence and on the last allowed iteration.
                loop_converged_ = convergence.step(residual) && !trial_only;
                band_tol.tighten(residual);
                trial_only = can_predict && residual > 10 * density_target
                             && iter_log + 2 < max_iter;
                publish_metrics(terms.total, residual, iter_log);
                result_.energy_ha = static_cast<double>(terms.total);
                result_.energy =
                    result_.energy_ha / rounded_units::rydberg_to_hartree;
                internal::log_iteration_energy(terms, ws, prob.ions.ew_total,
                                               iter_log);
                ++iter_log;
            });

        const bool conv = drive_stage_loop_(max_iter, result_, frame);
        if (conv) {
            if (log_rank0)
                ATV_INFO("[pw] converged iter={} energy_ry={:.8f} mag={}",
                         result_.iterations, result_.energy,
                         result_.magnetization);
        } else if (log_rank0) {
            ATV_WARN("[pw] not converged after {} iters energy_ry={:.8f}",
                     max_iter, result_.energy);
        }
    }

    if (!use_smear && result_.iterations > 0)
        result_.n_elec_occ = n_elec;
    if (!spin_polarized)
        result_.n_dn = result_.n_elec_occ / 2;
    else if (!use_smear)
        result_.n_dn = n_beta;
    // Geometry-only: the dispersion term joins the converged SCF energy; its
    // forces and virial are added by every derivative of this solve.
    if (const auto* d3 = std::get_if<ATV::pw::D3>(&dispersion))
        dispersion_term_ = std::make_unique<internal::DispersionTerm>(
            internal::periodic_d3(frame, *d3));
    else if (const auto* d2 = std::get_if<ATV::pw::D2>(&dispersion))
        dispersion_term_ = std::make_unique<internal::DispersionTerm>(
            internal::periodic_d2(frame, *d2));
    if (dispersion_term_)
        internal::add_dispersion_energy(dispersion_term_->energy_ha, result_);
    if (ts)
        dispersion_term_ =
            std::make_unique<internal::DispersionTerm>(std::move(ts->term));
    // Keep only the identity here. The first derivative request extracts
    // bands lazily from this solve, including after an energy-only run.
    final_state_ =
        std::make_unique<internal::FinalStateCache>(internal::FinalStateCache{
            internal::solve_key(frame, *this), std::nullopt});
    return result_;
}

PWResult& PW::run(Frame& frame) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(
            frame, "electronic",
            [&](Frame& native) -> PWResult& { return run(native); });

    PWResult& res = run(std::as_const(frame));
    frame.meta.get(kEnergy) = res.energy * rounded_units::rydberg_to_ev;
    return res;
}

void PW::build_on(cpu::Runtime& rt) {
    this->adopt_parent_units_(rt.context().exec.inherited_units
                                  ? *rt.context().exec.inherited_units
                                  : rt.context().units);
    if (host_runtime_ && host_runtime_ != &rt)
        throw std::logic_error("PW: already nested on another Runtime");
    host_runtime_ = &rt;
}

void PW::destroy_on(cpu::Runtime& rt) {
    if (host_runtime_ == &rt)
        host_runtime_ = nullptr;
}

int PW::run_nested_erased(cpu::Context& ctx, cpu::Frame& frame, int budget) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            Runtime::ScopedFrame binding(*ctx.exec.runtime, native);
            return run_nested_erased(ctx, native, budget);
        });
    const bool want_forces = ctx.exec.forces_requested;
    // The plane-wave virial costs a second assembly and is unsupported for
    // some occupations, so it is computed only when the hosting plan reads it.
    const bool want_stress = ctx.exec.stress_requested && ctx.exec.runtime
                             && ctx.exec.runtime->stress_consumed();
    std::vector<std::array<double, 3>> forces;
    std::array<double, 6> stress{};
    {
        struct Nested {
            bool& flag;
            ~Nested() { flag = false; }
        } nested{nested_active_};
        nested_active_ = true;
        evaluate_(frame, want_forces ? &forces : nullptr,
                  want_stress ? &stress : nullptr);
    }
    if (want_forces
        && forces.size() != static_cast<std::size_t>(frame.nlocal()))
        throw std::runtime_error("PW: force count mismatch");
    // The hosting phase owns zeroing, so every write is `+=`.
    const double energy = result_.energy * rounded_units::rydberg_to_ev;
    frame.meta.get(kEnergy) += energy;
    frame.meta.get(kEnergyElectronic) += energy;
    if (want_forces) {
        const int n = frame.nlocal();
        AccReal* __restrict fx = frame.span(kAtom_fx);
        AccReal* __restrict fy = frame.span(kAtom_fy);
        AccReal* __restrict fz = frame.span(kAtom_fz);
        for (int i = 0; i < n; ++i) {
            const auto& f = forces[static_cast<std::size_t>(i)];
            fx[i] += static_cast<AccReal>(f[0]);
            fy[i] += static_cast<AccReal>(f[1]);
            fz[i] += static_cast<AccReal>(f[2]);
        }
    }
    if (want_stress) {
        // kStress is the extensive virial W = σΩ [eV].
        const double vol = frame.box.volume();
        auto& st = frame.meta.get(kStress);
        for (int k = 0; k < 6; ++k)
            st[static_cast<std::size_t>(k)] +=
                stress[static_cast<std::size_t>(k)] * vol;
    }
    return result_.iterations;
}

void PW::evaluate_(const Frame& frame,
                   std::vector<std::array<double, 3>>* forces_out,
                   std::array<double, 6>* stress_out,
                   internal::FinalBandState* analytic_state) {
    if (frame.nlocal() == 0 && (forces_out || stress_out))
        throw std::invalid_argument("PW derivatives require a nonempty frame");
    // Nested requests always execute the parent stages.
    if (nested_active_ || !final_state_
        || !(final_state_->key == internal::solve_key(frame, *this)))
        run(frame);
    if (stress_out && !result_.converged)
        throw std::runtime_error("PW stress: unconverged reference SCF");
    electronic_derivatives_(frame, forces_out, stress_out, analytic_state);
    if (dispersion_term_ && (forces_out || stress_out))
        internal::add_dispersion_derivatives(
            frame.box.volume(), dispersion_term_->forces_ha_bohr.front().data(),
            dispersion_term_->virial_ha.data(), forces_out, stress_out);
    if (forces_out && std::holds_alternative<ATV::pw::TS>(dispersion)) {
        // Remove the drift from the combined force.
        for (int axis = 0; axis < 3; ++axis) {
            double sum = 0;
            for (const auto& f : *forces_out)
                sum += f[axis];
            for (auto& f : *forces_out)
                f[axis] -= sum / forces_out->size();
        }
    }
}

void PW::electronic_derivatives_(const Frame& frame,
                                 std::vector<std::array<double, 3>>* forces_out,
                                 std::array<double, 6>* stress_out,
                                 internal::FinalBandState* analytic_state) {
    // Qualified semilocal ensembles share all-k tensor assembly, for
    // populated and empty spin channels alike: an exactly empty channel has
    // zero orbital density and a constant zero-density XC tangent.
    // MP1 keeps its signed occupations; qualifies_mp_tensor names the qualified
    // functionals. Multiplicity seeds the common-mu solve and cannot predict
    // whether all minority weights vanish. Independent external evidence covers
    // Gamma and full2x2x2 meshes.
    const bool qualified_model =
        xc == cpu::xc::XCType::LSDA || cpu::xc::has_pbe_correlation(xc)
        || (xc == cpu::xc::XCType::BLYP
            && smearing == electronic::Smearing::fermi_dirac)
        || (xc == cpu::xc::XCType::PZ81
            && (smearing == electronic::Smearing::none
                || smearing == electronic::Smearing::fermi_dirac));
    const bool empty_seed =
        spin_polarized && setup_ && setup_->ions.n_elec <= multiplicity - 1;
    const bool qualified_filling =
        smearing == electronic::Smearing::none
        || smearing == electronic::Smearing::fermi_dirac
        || smearing == electronic::Smearing::gaussian
        || (smearing == electronic::Smearing::methfessel_paxton
            && internal::qualifies_mp_tensor(xc, mp_order, empty_seed));
    const bool closed_form =
        stress_out && qualified_model && qualified_filling && setup_;
    const auto& setup = *setup_;
    const auto& ws = *workspace_;
    if (!closed_form && stress_out)
        *stress_out = internal::pw_stress_from_density(
            frame, *this, setup.strain_reference(), ws.density(), result_);
    if (!closed_form && !forces_out)
        return;
    if (forces_out && !result_.converged)
        ATV_WARN(
            "[pw] force Hamiltonian uses the last density after {} iterations",
            result_.iterations);
    if (!final_state_->bands) {
        auto grid = setup.grid();
        grid.local_potential = ws.V_loc_G;
        final_state_->bands = internal::extract_final_bands(
            grid, setup.ions, setup.mesh, ws.density(), ws.wfc, *this, result_,
            0, ws.wfc_k);
        auto& extracted = *final_state_->bands;
        result_.final_eigenvalues_ha = std::move(extracted.eigenvalues_ha);
        result_.final_occupations = std::move(extracted.occupations);
    }
    const auto& bands = *final_state_->bands;
    if (closed_form) {
        std::vector<Vec3> positions(static_cast<std::size_t>(frame.nlocal()));
        for (int i = 0; i < frame.nlocal(); ++i)
            positions[i] = {frame.span(kAtom_x)[i], frame.span(kAtom_y)[i],
                            frame.span(kAtom_z)[i]};
        const internal::EwaldSummation ionic(
            positions, setup_->ions.ionic_charges, frame.box);
        internal::XCBuilder xc_scratch(rounded_pw92);
        xc_scratch.configure_spin(*this);
        std::vector<Vec3> local_kb(forces_out ? positions.size() : 0);
        const auto tensor = internal::assemble_frozen_functional_virial(
            setup.ions, setup.gv0, setup.mesh.gv_k, setup.mesh.kg.weights,
            ws.density(), bands, xc, ionic, xc_scratch, local_kb);
        if (!std::isfinite(tensor.max_antisymmetric_ha)
            || tensor.max_antisymmetric_ha > AccReal(1e-9))
            throw std::runtime_error(
                "PW closed-form stress: nonsymmetric virial");
        constexpr int a[6] = {0, 1, 2, 0, 0, 1}, b[6] = {0, 1, 2, 1, 2, 2};
        std::array<double, 6> stress;
        const double conversion = units::kHartreeInEv / frame.box.volume();
        for (int k = 0; k < 6; ++k) {
            const auto w = (tensor.total.virial_ha[3 * a[k] + b[k]]
                            + tensor.total.virial_ha[3 * b[k] + a[k]])
                           / 2;
            if (!std::isfinite(w))
                throw std::runtime_error(
                    "PW closed-form stress: nonfinite virial");
            stress[k] = static_cast<double>(w) * conversion;
        }
        std::vector<std::array<double, 3>> forces;
        if (forces_out)
            forces = internal::pw_forces_from_bands(
                frame, setup.ions, setup.gv0, setup.mesh.gv_k, {}, bands,
                &ionic, std::move(local_kb));
        *stress_out = stress;
        if (analytic_state)
            *analytic_state = bands;
        if (forces_out)
            *forces_out = std::move(forces);
        return;
    }
    *forces_out = internal::pw_forces_from_bands(frame, setup.ions, setup.gv0,
                                                 setup.mesh.gv_k,
                                                 setup.mesh.kb_proj_k, bands);
    if (!stress_out && analytic_state)
        *analytic_state = bands;
}

PWResult& PW::forces(Frame& frame) {
    using internal::Derivatives;
    Derivatives::evaluate(*this, frame, Derivatives::forces);
    return result_;
}

std::array<double, 6> PW::stress(Frame& frame) {
    using internal::Derivatives;
    return Derivatives::evaluate(*this, frame, Derivatives::stress);
}

std::array<double, 6> pw_stress_fd(const cpu::Frame& frame, const PW& method,
                                   double h) {
    if (units::has_frame_units(frame)) {
        auto native = units::convert(frame, "electronic");
        auto result = internal::pw_stress_fd_impl(native, method, h);
        const auto source = units::PhysicalUnits::from_style(
            units::frame_profile(frame), units::reduced_reference(frame));
        const auto e = units::PhysicalUnits::from_style("electronic");
        const units::Conversion pressure(e.pressure(), source.pressure());
        for (auto& value : result)
            value = pressure(value);
        return result;
    }
    return internal::pw_stress_fd_impl(frame, method, h);
}

std::vector<std::array<double, 3>>
pw_forces_fd(const cpu::Frame& frame, const PW& method, double h_ang) {
    if (units::needs_conversion(frame, "electronic")) {
        auto native = units::convert(frame, "electronic");
        auto result = pw_forces_fd(native, method, h_ang);
        const auto source = units::PhysicalUnits::from_style(
            units::frame_profile(frame), units::reduced_reference(frame));
        const auto e = units::PhysicalUnits::from_style("electronic");
        const units::Conversion force(e.force(), source.force());
        for (auto& row : result)
            for (auto& value : row)
                value = force(value);
        return result;
    }
    if (h_ang <= 0.0)
        throw std::invalid_argument("pw_forces_fd: h_ang must be > 0");
    const int n = frame.nlocal();
    if (n <= 0)
        throw std::invalid_argument("pw_forces_fd: frame has no atoms");

    // Working copy: only positions are perturbed; type/mass/box stay fixed.
    cpu::Frame work = frame;

    auto x = work.span(kAtom_x);
    auto y = work.span(kAtom_y);
    auto z = work.span(kAtom_z);
    StorageReal* axes[3] = {x.data(), y.data(), z.data()};

    std::vector<std::array<double, 3>> forces(static_cast<std::size_t>(n),
                                              {0.0, 0.0, 0.0});
    // Energy is in Ry; convert dE/dR to eV/Å for the Frame force convention.
    const double ry_to_ev = rounded_units::rydberg_to_ev;

    for (int a = 0; a < n; ++a) {
        for (int k = 0; k < 3; ++k) {
            const StorageReal r0 = axes[k][a];

            axes[k][a] = r0 + static_cast<StorageReal>(h_ang);
            PW plus = internal::copy_pw_params(method);
            plus.build(work);
            const double e_plus = plus.run(work).energy; // Ry

            axes[k][a] = r0 - static_cast<StorageReal>(h_ang);
            PW minus = internal::copy_pw_params(method);
            minus.build(work);
            const double e_minus = minus.run(work).energy;

            axes[k][a] = r0;
            // F = -dE/dR with E in eV, R in Å
            forces[static_cast<std::size_t>(a)][static_cast<std::size_t>(k)] =
                -(e_plus - e_minus) * ry_to_ev / (2.0 * h_ang);
        }
    }
    return forces;
}

} // namespace pw
} // namespace cpu
} // namespace ATV
