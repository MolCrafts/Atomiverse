/// @file cpu/planewave/pw.cpp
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

#include "atomiverse/cpu/planewave/pw.h"
#include "atomiverse/cpu/units/frame.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/core/pw_species.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/internal/convergence.h"
#include "atomiverse/cpu/planewave/internal/davidson.h"
#include "atomiverse/cpu/planewave/internal/density_builder.h"
#include "atomiverse/cpu/planewave/internal/dispersion_term.h"
#include "atomiverse/cpu/planewave/internal/ewald.h"
#include "atomiverse/cpu/planewave/internal/frozen_functional_virial.h"
#include "atomiverse/cpu/planewave/internal/g_vector.h"
#include "atomiverse/cpu/planewave/internal/ground_state.h"
#include "atomiverse/cpu/planewave/internal/mp1_fill.h"
#include "atomiverse/cpu/planewave/internal/nc_potential.h"
#include "atomiverse/cpu/planewave/internal/paw_augmentation.h"
#include "atomiverse/cpu/planewave/internal/periodic_d2.h"
#include "atomiverse/cpu/planewave/internal/periodic_d3.h"
#include "atomiverse/cpu/planewave/internal/poisson.h"
#include "atomiverse/cpu/planewave/internal/pw_final_state.h"
#include "atomiverse/cpu/planewave/internal/pw_forces.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cpu/planewave/internal/pw_stress.h"
#include "atomiverse/cpu/planewave/internal/pw_workspace.h"
#include "atomiverse/cpu/planewave/internal/restricted_bands.h"
#include "atomiverse/cpu/planewave/internal/solve_key.h"
#include "atomiverse/cpu/planewave/internal/translation_predictor.h"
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
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ATV::cpu::pw
{

namespace
{

/// @brief MPI layout for the k-point round-robin distribution.
struct MpiLayout
{
    int rank = 0;
    int nprocs = 1;
    bool active = false; ///< true only when MPI is built AND initialized.
};

MpiLayout mpi_layout()
{
    MpiLayout layout;
#ifdef ATV_HAS_MPI
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (initialized)
    {
        MPI_Comm_rank(MPI_COMM_WORLD, &layout.rank);
        MPI_Comm_size(MPI_COMM_WORLD, &layout.nprocs);
        layout.active = (layout.nprocs > 1);
    }
#endif
    return layout;
}

#ifdef ATV_HAS_MPI
MPI_Datatype mpi_real_type() { return sizeof(AccReal) == sizeof(double) ? MPI_DOUBLE : MPI_FLOAT; }
#endif

} // namespace

// ── PW ────────────────────────────────────────────────────────────

// Out-of-line where internal::* are complete types (required for the
// unique_ptr members over forward-declared helpers).
PW::PW(std::vector<std::shared_ptr<const ::ATV::electronic::NormConservingPotential>> potentials, double ecut_ry,
       cpu::xc::XCType xc, ATV::pw::Dispersion dispersion, bool rounded_pw92, std::optional<double> ecutrho_ry)
    : PWParameters("PW", std::move(potentials), ecut_ry, xc, std::move(dispersion)),
      ecutrho_ry_(internal::resolve_ecutrho_ry(ecut_ry, ecutrho_ry)), rounded_pw92_(rounded_pw92)
{
    if (rounded_pw92 && !cpu::xc::has_pbe_correlation(xc))
        throw std::invalid_argument("PW: rounded_pw92 requires PBE-family correlation");
}

PW::PW(std::vector<std::shared_ptr<const PawPseudopotential>> potentials, double ecut_ry, bool rounded_pw92,
       std::optional<double> ecutrho_ry)
    : PWParameters("PW", ecut_ry, cpu::xc::XCType::PBE, {}), paw_(std::move(potentials)),
      ecutrho_ry_(internal::resolve_ecutrho_ry(ecut_ry, ecutrho_ry)), rounded_pw92_(rounded_pw92)
{
    if (paw_.empty() || std::ranges::find(paw_, nullptr) != paw_.end())
        throw std::invalid_argument("PW requires non-null PAW datasets");
    for (const auto& provider : paw_)
        radial_.push_back(provider->data_);
}
PW::PW(const PWParameters& parameters, double ecutrho_ry, bool rounded_pw92)
    : PWParameters(parameters), ecutrho_ry_(ecutrho_ry), rounded_pw92_(rounded_pw92)
{
}

namespace internal
{
/// Final bands of one SCF, extracted on the first derivative that needs them.
struct FinalStateCache
{
    SolveKey key;
    std::optional<FinalBandState> bands;
};
} // namespace internal

PW::~PW() = default;
// NOLINTNEXTLINE(bugprone-exception-escape): a move allocates only the lifetime flag of the new node
PW::PW(PW&&) noexcept = default;

// ── PW Driver node: multi-path stage skeleton ────────────────────────
//
// All product SCF paths (restricted / collinear × fixed-occ / metallic
// smear) wire path-local StepFns onto the same pw::Phase stages and share
// drive_stage_loop_. No free residual `for (iter) { … break; }` on product.

void PW::reset_built_driver_()
{
    // Only the method's path-local callbacks are replaced. User stages and
    // criteria must survive a new geometry, solver path or standalone call.
    const auto internal_stage = [&](const cpu::Component* component) {
        return component == veff_stage_.get() || component == diag_stage_.get() || component == density_stage_.get() ||
               component == mix_stage_.get() || component == converged_stage_.get();
    };
    // Finish any old execution before releasing the stages its Plan borrows.
    this->backend_.reset();
    this->mutation_lock_ = nullptr;
    this->built_plugins_.clear();
    std::erase_if(this->pending_, [&](const auto& binding) { return internal_stage(binding.component); });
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

void PW::ensure_driver_built_(VeffStage::StepFn veff, DiagonalizeStage::StepFn diag, DensityStage::StepFn dens,
                              MixStage::StepFn mix, AccReal density_tolerance, AccReal band_tolerance)
{
    if (driver_built_)
    {
        if (wired_self_ == this)
            return;
        reset_built_driver_();
    }

    veff_stage_ = std::make_unique<VeffStage>(std::move(veff));
    diag_stage_ = std::make_unique<DiagonalizeStage>(std::move(diag));
    density_stage_ = std::make_unique<DensityStage>(std::move(dens));
    mix_stage_ = std::make_unique<MixStage>(std::move(mix));
    converged_stage_ = std::make_unique<PwConverged>(sweep_, density_tolerance, band_tolerance);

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

void PW::drive_stage_loop_(int max_iter_in, PWResult& res, const cpu::Frame& reference)
{
    // Stages are wired from this run's prologue. Standalone stages receive an
    // owned geometry snapshot; nested stages use the parent's actual Frame.
    sweep_ = PwSweep{};
    // Include user bindings and criterion lifecycle entries added since the
    // previous solve before either standalone setup or parent-plan admission.
    cpu::Driver<ATV::pw::Phase>::build();

    // Nested: the stage plan runs on the parent Runtime for this solve.
    // Standalone: this method is the root loop and owns its backend.
    cpu::Runtime* const host = nested_active_ ? host_runtime_ : nullptr;
    struct HostGuard
    {
        PW& self;
        cpu::Runtime* host = nullptr;
        cpu::Context* ctx = nullptr;
        LoopServices saved{};
        explicit HostGuard(PW& method) : self(method) {}
        HostGuard(const HostGuard&) = delete;
        HostGuard& operator=(const HostGuard&) = delete;
        ~HostGuard()
        {
            if (ctx)
                ctx->loop = saved;
            if (host)
                host->destroy_plan(self.plan());
        }
    } host_guard{*this};
    cpu::Frame loop_frame;
    if (!host)
        loop_frame = reference;
    if (host)
    {
        host->build_plan(this->plan());
        host_guard.host = host;
        host_guard.ctx = &host->context();
        host_guard.saved = host_guard.ctx->loop;
        host_guard.ctx->loop.status = &this->mutable_outer_status();
        host_guard.ctx->loop.metrics = &this->metrics_;
        this->metrics_ = ConvergenceMetrics{};
    }
    else
    {
        setup_pass(loop_frame);
    }

    mutable_outer_status().reset();
    int executed = 0;
    for (int iter = 0; iter < max_iter_in; ++iter)
    {
        mutable_outer_status().reset();
        ++executed;
        res.iterations = executed;
        if (host)
        {
            host->step_plan(this->plan(), iter);
            if (this->poll_criteria_(iter, host->frame(), *host_guard.ctx) != ATV::Verdict::Continue)
                break;
        }
        else
        {
            step_once(iter);
            if (poll_criteria_(iter) != ATV::Verdict::Continue)
                break;
        }
    }
    if (!host)
        teardown_pass();

    res.converged = this->converged();
}

void PW::build(const cpu::Frame& reference)
{
    if (units::needs_conversion(reference, "electronic"))
    {
        const auto native = units::convert(reference, "electronic");
        build(native);
        return;
    }

    if (paw_.empty())
    {
        internal::assign_nc_species(reference, potentials());
    }
    else
    {
        internal::assign_nc_species(reference, radial_);
    }
    if (!poisson_)
    {
        poisson_ = std::make_unique<internal::PoissonSolver>();
        xc_builder_ = std::make_unique<internal::XCBuilder>(rounded_pw92());
        veff_ = std::make_unique<internal::VeffBuilder>();
        density_ = std::make_unique<internal::DensityBuilder>();
    }
    built_ = true;
}

PWResult& PW::calc_energy(const cpu::Frame& frame)
{
    if (units::needs_conversion(frame, "electronic"))
    {
        const auto native = units::convert(frame, "electronic");
        return calc_energy(native);
    }

    return run_native_(frame, nullptr);
}

/// One SCF run: the state its Driver stages share and the four occupation
/// paths. The stages borrow it, so it outlives `drive_stage_loop_`.
struct PW::ScfRun
{
    using TrialRefinement = internal::DavidsonSolver::TrialRefinement;
    PW& pw;
    const Frame& frame;
    MpiLayout layout = mpi_layout();
    const internal::PWSetup& prob = *pw.setup_;
    internal::PWWorkspace& ws = *pw.workspace_;
    int n_kpts = static_cast<int>(prob.mesh.kg.kpoints.size());
    int n_elec = prob.ions.n_elec;
    AccReal vol_bohr = prob.ions.vol_bohr;
    AccReal degauss_ha = static_cast<AccReal>(pw.degauss()) * static_cast<AccReal>(rounded_units::rydberg_to_hartree);
    AccReal band_target = internal::band_residual_target(pw.tol());
    AccReal density_target = pw.smearing() == electronic::Smearing::none && !pw.spin_polarized() && pw.fft_grid()
                                 ? internal::fixed_grid_density_target(pw.tol())
                                 : static_cast<AccReal>(pw.tol());

    std::array<int, 2> occupied; // Of each spin channel, fixed occupations.
    int n_bands;                 // Solved per spin channel and k point.
    internal::TsDispersion* ts;  // Null without the TS model.
    AccReal ts_correction = 0;
    // V(G-G') needs only the actual Fourier support, whereas nonlinear
    // XC quadrature retains the padded setup grid. Use a smaller smooth
    // even length only if both V and every k-sphere difference fit strictly
    // below Nyquist. Transform the new potential once per SCF sweep.
    internal::PWWorkspace compact;
    internal::PWWorkspace& band_ws = internal::prepare_band_workspace(ws, compact, prob.mesh.gv_k, !pw.paw_.empty());
    internal::DensityBuilder compact_density;
    internal::DensityBuilder& spin_density = pw.spin_polarized() && compact.fft ? compact_density : *pw.density_;
    std::unique_ptr<internal::PawAugmentation> paw;
    std::vector<internal::ProjectorPanel> panels;
    std::vector<std::vector<std::complex<AccReal>>> seeds;

    ScfRun(PW& method, const Frame& geometry, std::array<int, 2> spin_occupied, int bands,
           internal::TsDispersion* ts_model)
        : pw(method), frame(geometry), occupied(spin_occupied), n_bands(bands), ts(ts_model), panels(n_kpts),
          seeds(n_kpts)
    {
        if (!pw.davidson_ || pw.davidson_bands_ != n_bands)
        {
            pw.davidson_ = std::make_unique<internal::DavidsonSolver>(n_bands, band_target, 40);
            pw.davidson_bands_ = n_bands;
        }
        const bool fixed_closed_shell = pw.smearing() == electronic::Smearing::none && !pw.spin_polarized();
        pw.davidson_->set_tolerance(fixed_closed_shell ? internal::fixed_band_solve_target(band_target) : band_target);
        pw.density_->prepare(pw.smearing() != electronic::Smearing::none && !pw.spin_polarized() ? band_ws : ws);
        if (&spin_density == &compact_density)
            compact_density.prepare(compact);
        if (!pw.paw_.empty())
            paw = std::make_unique<internal::PawAugmentation>(prob, pw.result_, pw.rounded_pw92());
        pw.davidson_->prepare(band_ws, &prob.mesh, paw != nullptr);
        for (int ik = layout.rank; ik < n_kpts; ik += layout.nprocs)
        {
            panels[ik].prepare(prob.mesh.point(ik), n_bands,
                               paw ? paw->blocks() : std::span<const internal::PawBlock>{});
        }
        // Share independent Davidson seeds across smeared spins at each
        // k point, with fresh pools for each geometry. Ritz vectors stay separate.
        const auto initial_point = band_ws.point();
        for (int ik = layout.rank; ik < n_kpts; ik += layout.nprocs)
        {
            band_ws.bind(prob.mesh.point(ik));
            pw.davidson_->prepare_seeds(band_ws, seeds[ik]);
        }
        band_ws.bind(initial_point);
    }

    // TS sees the total valence density once per sweep. Its local
    // potential is shared by all spin channels and k points.
    void update_dispersion()
    {
        if (ts)
            ts_correction = ts->step(prob, ws, pw.result_);
    }

    [[nodiscard]] internal::PWEnergyTerms iteration_energy(AccReal e_band) const
    {
        auto terms = internal::iteration_energy(ws, e_band, prob.ions.ew_total, vol_bohr);
        // Replace the band sum's integral of n U by the explicit TS energy.
        terms.total += ts_correction;
        return terms;
    }

    void update_spin_potential()
    {
        for (int ig = 0; ig < ws.n_g; ++ig)
            ws.rho_G[ig] = ws.rho_spin_G[0][ig] + ws.rho_spin_G[1][ig];
        pw.poisson_->step(ws);
        pw.xc_builder_->step_spin(ws, pw.xc());
        update_dispersion();
    }

    void transform_spin_potential(int s)
    {
        for (int ig = 0; ig < ws.n_g; ++ig)
            ws.V_xc_G[ig] = ws.V_xc_spin_G[s][ig];
        pw.veff_->step(ws, &band_ws);
    }

    void extract_spin_density(xt::xarray<std::complex<AccReal>>& rho)
    {
#ifdef ATV_HAS_MPI
        if (layout.active)
        {
            MPI_Allreduce(MPI_IN_PLACE, spin_density.accumulation(), band_ws.nr, mpi_real_type(), MPI_SUM,
                          MPI_COMM_WORLD);
        }
#endif
        spin_density.extract(band_ws, rho);
    }

    /// Publish the actual accepted-iteration energy and mixing residual before
    /// user mix stages/criteria run, with the same eV metric convention as CUDA.
    void publish_metrics(AccReal energy_ha, AccReal residual, int iteration)
    {
        const double previous = pw.metrics_.energy;
        pw.metrics_.energy = static_cast<double>(energy_ha) * units::kHartreeInEv;
        pw.metrics_.residual = static_cast<double>(residual);
        pw.metrics_.energy_change =
            iteration == 0 ? std::numeric_limits<double>::infinity() : std::abs(pw.metrics_.energy - previous);
    }

    void smeared_spin();
    void smeared();
    void fixed_spin();
    void fixed();
    void seed_translations(std::span<std::optional<internal::TranslationPredictor>> translations);
};

void PW::ScfRun::smeared_spin()
{
    // Collinear UKS + metallic smearing: shared μ over spin-orbitals,
    // signed MP weights per (spin,k,band); M = N↑−N↓ is self-consistent.
    const int n_bs = n_bands;
    const auto n_k = static_cast<std::size_t>(n_kpts);
    auto& wfc_sk = ws.wfc_k;
    wfc_sk.resize(2 * n_k);
    std::vector<std::vector<AccReal>> evals_sk(2 * n_k);
    xt::xarray<std::complex<AccReal>> rho_out[2];
    AccReal e_band = 0;
    auto mu_ha = static_cast<AccReal>(0);
    auto n_occ = static_cast<AccReal>(0);
    auto n_up = static_cast<AccReal>(0);
    auto n_dn = static_cast<AccReal>(0);
    auto entropy_sum = static_cast<AccReal>(0);
    int iter_log = 0;

    internal::BandTolerance band_tol{pw.tol()};
    bool trial_only = false;
    pw.ensure_driver_built_(
        /*veff=*/
        [&] { update_spin_potential(); },
        /*diag=*/
        [&] {
            pw.sweep_ = {iter_log + 1 < pw.max_iter() ? band_tol.current() : band_target, trial_only};
            pw.davidson_->set_tolerance(pw.sweep_.band_tolerance);
            const auto saved_point = band_ws.point();
            for (int s = 0; s < 2; ++s)
            {
                // V_xc_σ / V_eff_σ live on the density G-sphere.
                band_ws.bind(saved_point);
                transform_spin_potential(s);

                for (int ik = layout.rank; ik < n_kpts; ik += layout.nprocs)
                {
                    band_ws.bind(prob.mesh.point(ik));

                    const auto sk = s * n_k + ik;
                    std::swap(band_ws.wfc, wfc_sk[sk]);
                    pw.davidson_->step(band_ws, &seeds[ik], trial_only, &panels[ik]);
                    evals_sk[sk].assign(band_ws.eigenvalues.begin(), band_ws.eigenvalues.end());
                    if (static_cast<int>(evals_sk[sk].size()) > n_bs)
                        evals_sk[sk].resize(static_cast<std::size_t>(n_bs));
                    std::swap(band_ws.wfc, wfc_sk[sk]);
                }
            }
            band_ws.bind(saved_point);

#ifdef ATV_HAS_MPI
            if (layout.active)
            {
                std::vector<AccReal> pack(2 * n_k * n_bs, AccReal(0));
                for (int s = 0; s < 2; ++s)
                {
                    for (int ik = layout.rank; ik < n_kpts; ik += layout.nprocs)
                    {
                        const auto& ev = evals_sk[s * n_k + ik];
                        for (int b = 0; b < n_bs && b < static_cast<int>(ev.size()); ++b)
                            pack[(s * n_k + ik) * n_bs + b] = ev[b];
                    }
                }
                MPI_Allreduce(MPI_IN_PLACE, pack.data(), 2 * n_kpts * n_bs, mpi_real_type(), MPI_SUM, MPI_COMM_WORLD);
                for (int s = 0; s < 2; ++s)
                {
                    for (int ik = 0; ik < n_kpts; ++ik)
                    {
                        auto& ev = evals_sk[s * n_k + ik];
                        ev.resize(static_cast<std::size_t>(n_bs));
                        for (int b = 0; b < n_bs; ++b)
                            ev[static_cast<std::size_t>(b)] = pack[(s * n_k + ik) * n_bs + b];
                    }
                }
            }
#endif
        },
        /*dens=*/
        [&] {
            const auto saved_point = band_ws.point();
            std::vector<AccReal> all_evals;
            std::vector<AccReal> all_weights;
            all_evals.reserve(2 * n_k * n_bs);
            all_weights.reserve(2 * n_k * n_bs);
            for (int s = 0; s < 2; ++s)
            {
                for (int ik = 0; ik < n_kpts; ++ik)
                {
                    const AccReal w = prob.mesh.kg.weights[ik];
                    const auto& ev = evals_sk[s * n_k + ik];
                    for (int b = 0; b < n_bs && b < static_cast<int>(ev.size()); ++b)
                    {
                        all_evals.push_back(ev[static_cast<std::size_t>(b)]);
                        all_weights.push_back(w);
                    }
                }
            }

            mu_ha =
                ATV::electronic::find_fermi_level(all_evals, all_weights, static_cast<AccReal>(prob.ions.n_elec),
                                                  degauss_ha, pw.smearing(), pw.mp_order(), static_cast<AccReal>(1));

            if (all_evals.size() != 2 * n_k * n_bs)
                throw std::runtime_error("PW spin filling: incomplete spectrum");
            auto fill = internal::fill_pw_spectrum(all_evals, all_weights, mu_ha, degauss_ha, pw.smearing(),
                                                   pw.mp_order(), static_cast<AccReal>(1), n_elec);
            n_occ = fill.n_occ;
            entropy_sum = fill.entropy;
            n_up = n_dn = 0;
            const auto split = fill.occ.size() / 2;
            for (std::size_t i = 0; i < split; ++i)
            {
                n_up += all_weights[i] * fill.occ[i];
                n_dn += all_weights[i + split] * fill.occ[i + split];
            }

            e_band = 0;
            for (int s = 0; s < 2; ++s)
            {
                spin_density.begin(band_ws);
                for (int ik = layout.rank; ik < n_kpts; ik += layout.nprocs)
                {
                    band_ws.bind(prob.mesh.point(ik));
                    const auto sk = s * n_k + ik;
                    std::swap(band_ws.wfc, wfc_sk[sk]);
                    band_ws.eigenvalues.resize({evals_sk[sk].size()});
                    for (std::size_t b = 0; b < evals_sk[sk].size(); ++b)
                        band_ws.eigenvalues[b] = evals_sk[sk][b];

                    const AccReal weight = prob.mesh.kg.weights[ik];
                    const auto* occ = fill.occ.data() + sk * n_bs;
                    const int nb = n_bs;
                    for (int b = 0; b < nb; ++b)
                        e_band += weight * band_ws.eigenvalues[b] * occ[static_cast<std::size_t>(b)];

                    spin_density.accumulate_kpoint(band_ws, weight, nb, occ);
                    std::swap(band_ws.wfc, wfc_sk[sk]);
                }
                band_ws.bind(saved_point);

                extract_spin_density(rho_out[s]);
            }
            pw.result_.scf_occupations = std::move(fill.occ);

#ifdef ATV_HAS_MPI
            if (layout.active)
            {
                MPI_Allreduce(MPI_IN_PLACE, &e_band, 1, mpi_real_type(), MPI_SUM, MPI_COMM_WORLD);
            }
#endif
        },
        /*mix=*/
        [&] {
            auto terms = iteration_energy(e_band);
            const AccReal e_ent_ha = -degauss_ha * entropy_sum;
            terms.total += e_ent_ha;
            const auto residual = pw.density_->mix_spin(ws, rho_out[0], rho_out[1]);
            // A warm subspace can miss a band crossing even at zero
            // residual. Confirm convergence with independent seeds and
            // always include them on the last allowed sweep.
            band_tol.tighten(residual);
            trial_only = !(residual < density_target) && iter_log + 2 < pw.max_iter();
            publish_metrics(terms.total, residual, iter_log);
            pw.result_.n_dn = n_dn;
            pw.result_.magnetization = static_cast<double>(n_up - n_dn);
            pw.result_.n_elec_occ = static_cast<double>(n_occ);
            pw.result_.e_fermi = static_cast<double>(mu_ha) / rounded_units::rydberg_to_hartree;

            pw.result_.energy_ha = static_cast<double>(terms.total);
            pw.result_.energy = pw.result_.energy_ha / rounded_units::rydberg_to_hartree;
            pw.result_.e_entropy = static_cast<double>(e_ent_ha) / rounded_units::rydberg_to_hartree;
            internal::log_iteration_energy(terms, ws, prob.ions.ew_total, iter_log);
            ++iter_log;
        },
        density_target, band_target);

    pw.drive_stage_loop_(pw.max_iter(), pw.result_, frame);
}

void PW::ScfRun::smeared()
{
    // Restricted metallic-smearing SCF via Driver stages.
    // Shared CPU/CUDA band-residual schedule (convergence.h): only a
    // sweep at the final residual target may satisfy the SCF test.
    internal::BandTolerance band_tol{pw.tol()};
    // Products of orbitals contain only differences of wave vectors.
    // The compact grid already resolves these for the local operator.
    band_ws.mix_beta = ws.mix_beta;
    band_ws.pulay_depth = ws.pulay_depth;
    auto& wfc_k = ws.wfc_k;
    wfc_k.resize(static_cast<std::size_t>(n_kpts));
    internal::RestrictedBands bands(n_kpts);
    int iter_log = 0;

    internal::XcPredictor predictor(pw.xc() == cpu::xc::XCType::PBE && !band_tol.at_target(), pw.max_iter());
    pw.ensure_driver_built_(
        /*veff=*/
        [&] {
            pw.poisson_->step(ws);
            predictor.step(*pw.xc_builder_, ws, pw.xc());
            update_dispersion();
            pw.veff_->step(ws, &band_ws);
            if (paw)
                paw->potential(ws);
        },
        /*diag=*/
        [&] {
            // Even a zero residual can hide a crossing. Restore the
            // independent pool before any potentially accepted step.
            const bool trial_only = !band_tol.at_target() && iter_log + 1 < pw.max_iter();
            pw.sweep_ = {band_tol.current(), trial_only || predictor.active()};
            pw.davidson_->set_tolerance(pw.sweep_.band_tolerance);
            const auto saved_point = band_ws.point();
            for (int ik = layout.rank; ik < n_kpts; ik += layout.nprocs)
            {
                band_ws.bind(prob.mesh.point(ik));
                // Swap the stored orbitals in and out instead of copying.
                auto& orbitals = wfc_k[ik];
                std::swap(band_ws.wfc, orbitals);
                pw.davidson_->step(band_ws, &seeds[ik], trial_only, &panels[ik],
                                   paw ? TrialRefinement::full : TrialRefinement::warm_only);
                std::swap(band_ws.wfc, orbitals);

                bands.store(ik, {band_ws.eigenvalues.data(), band_ws.eigenvalues.size()}, n_bands);
            }
            band_ws.bind(saved_point);

#ifdef ATV_HAS_MPI
            if (layout.active)
            {
                std::vector<AccReal> pack(static_cast<std::size_t>(n_kpts) * n_bands, AccReal(0));
                for (int ik = layout.rank; ik < n_kpts; ik += layout.nprocs)
                {
                    const auto ev = bands.energies(ik);
                    for (int b = 0; b < n_bands && b < static_cast<int>(ev.size()); ++b)
                        pack[static_cast<std::size_t>(ik) * n_bands + b] = ev[b];
                }
                MPI_Allreduce(MPI_IN_PLACE, pack.data(), n_kpts * n_bands, mpi_real_type(), MPI_SUM, MPI_COMM_WORLD);
                for (int ik = 0; ik < n_kpts; ++ik)
                    bands.store(ik,
                                std::span<const AccReal>(pack).subspan(static_cast<std::size_t>(ik) * n_bands, n_bands),
                                n_bands);
            }
#endif
        },
        /*dens=*/
        [&] {
            const auto saved_point = band_ws.point();
            bands.fill(prob.mesh.kg.weights, prob.ions.n_elec, degauss_ha, pw.smearing(), pw.mp_order());

            pw.density_->begin(band_ws);
            for (int ik = layout.rank; ik < n_kpts; ik += layout.nprocs)
            {
                band_ws.bind(prob.mesh.point(ik));
                band_ws.wfc = wfc_k[ik];
                const auto row = bands.energies(ik);
                band_ws.eigenvalues.resize({row.size()});
                std::ranges::copy(row, band_ws.eigenvalues.begin());

                const AccReal weight = prob.mesh.kg.weights[ik];
                const auto occ = bands.occupation_row(ik);
                const int nb = static_cast<int>(occ.size());
                pw.density_->accumulate_kpoint(band_ws, weight, nb, occ.data());
                if (paw)
                    paw->accumulate(panels[ik], weight, nb, occ.data());
            }
            band_ws.bind(saved_point);

#ifdef ATV_HAS_MPI
            if (layout.active)
            {
                MPI_Allreduce(MPI_IN_PLACE, pw.density_->accumulation(), band_ws.nr, mpi_real_type(), MPI_SUM,
                              MPI_COMM_WORLD);
            }
#endif
        },
        /*mix=*/
        [&] {
            // Band energies and potentials were formed at the input
            // density; finish() replaces rho_G with the mixed update.
            auto terms = iteration_energy(bands.band_energy_ha());
            if (compact.fft)
                compact.rho_G = std::move(ws.rho_G);
            const auto residual = paw ? paw->finish(band_ws, *pw.density_, terms.total) : pw.density_->finish(band_ws);
            if (compact.fft)
                ws.rho_G = std::move(compact.rho_G);
            band_tol.tighten(paw ? residual / vol_bohr : residual);
            predictor.advance(iter_log, residual, band_tol.at_target());
            bands.publish(pw.result_, terms.total);
            publish_metrics(pw.result_.energy_ha, residual, iter_log);

            internal::log_iteration_energy(terms, ws, prob.ions.ew_total, iter_log);
            ++iter_log;
        },
        density_target, band_target);

    pw.drive_stage_loop_(pw.max_iter(), pw.result_, frame);
}

void PW::ScfRun::fixed_spin()
{
    // Collinear fixed-occupation SCF via Driver stages.
    ws.wfc_k.resize(2 * static_cast<std::size_t>(n_kpts));
    AccReal e_band = 0;
    xt::xarray<std::complex<AccReal>> rho_out[2];
    int iter_log = 0;
    internal::BandTolerance band_tol{pw.tol()};
    bool trial_only = false;

    pw.ensure_driver_built_(
        /*veff=*/
        [&] { update_spin_potential(); },
        /*diag=*/
        [&] {
            pw.sweep_ = {trial_only ? band_tol.current() : band_target, trial_only};
            pw.davidson_->set_tolerance(pw.sweep_.band_tolerance);
            const auto saved_point = band_ws.point();
            e_band = 0;
            for (int s = 0; s < 2; ++s)
            {
                // A zero-occupation channel contributes no band energy
                // or density. Its unconstrained virtual solve must not
                // replace the occupied channel's next orbital guess.
                if (occupied[s] == 0)
                {
                    rho_out[s].resize(ws.rho_G.shape());
                    std::ranges::fill(rho_out[s], std::complex<AccReal>(0, 0));
                    continue;
                }
                transform_spin_potential(s);

                spin_density.begin(band_ws);
                for (int ik = layout.rank; ik < n_kpts; ik += layout.nprocs)
                {
                    band_ws.bind(prob.mesh.point(ik));

                    // Keep an independent trial for each spin and k point,
                    // including for the frozen-density derivative solve.
                    auto& orbitals = ws.wfc_k[s * n_kpts + ik];
                    std::swap(band_ws.wfc, orbitals);
                    pw.davidson_->step(band_ws, &seeds[ik], trial_only, &panels[ik],
                                       band_tol.at_target() ? TrialRefinement::full : TrialRefinement::warm_only);

                    const AccReal weight = prob.mesh.kg.weights[ik];
                    for (int b = 0; b < occupied[s]; ++b)
                        e_band += weight * band_ws.eigenvalues[b];

                    spin_density.accumulate_kpoint(band_ws, weight, occupied[s], static_cast<AccReal>(1));

                    std::swap(band_ws.wfc, orbitals);
                    band_ws.bind(saved_point);
                }

                extract_spin_density(rho_out[s]);
            }

#ifdef ATV_HAS_MPI
            if (layout.active)
            {
                MPI_Allreduce(MPI_IN_PLACE, &e_band, 1, mpi_real_type(), MPI_SUM, MPI_COMM_WORLD);
            }
#endif
        },
        /*dens=*/
        [&] {
            // Pre-mix bookkeeping hook (spin extract already done).
        },
        /*mix=*/
        [&] {
            // Eigenvalues, Hartree and XC belong to the same input
            // density. Form their energy before updating that density.
            auto terms = iteration_energy(e_band);
            const auto residual = pw.density_->mix_spin(ws, rho_out[0], rho_out[1]);
            // As in the restricted solve, certify with independent seeds.
            band_tol.tighten(residual);
            trial_only = residual > 10 * density_target && iter_log + 2 < pw.max_iter();
            publish_metrics(terms.total, residual, iter_log);

            pw.result_.energy_ha = static_cast<double>(terms.total);
            pw.result_.energy = pw.result_.energy_ha / rounded_units::rydberg_to_hartree;
            internal::log_iteration_energy(terms, ws, prob.ions.ew_total, iter_log);
            ++iter_log;
        },
        density_target, band_target);

    pw.drive_stage_loop_(pw.max_iter(), pw.result_, frame);
}

// Block-diagonalize the initial problem by lattice translations. For M
// copies each block has G/M modes and B/M occupied bands, reducing the
// O(G B²) Davidson products by M² over the M sectors. The resulting trial
// space need not have the right filling across sectors. Always restore
// independent seeds and solve on the original cell before acceptance.
void PW::ScfRun::seed_translations(std::span<std::optional<internal::TranslationPredictor>> translations)
{
    bool local_sectors = false;
    const auto saved = band_ws.point();
    for (int ik = layout.rank; ik < n_kpts; ik += layout.nprocs)
    {
        band_ws.bind(prob.mesh.point(ik));
        const auto& predictor = translations[ik].emplace(prob.grid(), ws, band_ws, n_bands);
        local_sectors = local_sectors || predictor.available();
    }
    band_ws.bind(saved);
    // A local sector solve supplies its own orbitals and density.
    // Otherwise try a repeated ionic motif, including nonlocal projectors.
    if (local_sectors || layout.active)
        return;
    std::vector<int> rows;
    const auto repeats = internal::translation_periods(frame, prob.ions.atom_species, rows);
    const int copies = repeats[0] * repeats[1] * repeats[2];
    if (copies == 1 || n_bands % copies)
        return;

    auto sampling = pw.k_points();
    sampling.time_reversal = false;
    // An odd mesh is already centred. Mixed half-shifts that cannot
    // be represented by one centring flag keep the ordinary seed.
    sampling.gamma_centered |= std::ranges::all_of(sampling.mesh, [](int n) { return n % 2 != 0; });
    auto cell = frame.box.cell();
    std::array grid{ws.fft_nx, ws.fft_ny, ws.fft_nz};
    for (int d = 0; d < 3; ++d)
    {
        if (grid[d] % (2LL * repeats[d]) || sampling.mesh[d] > std::numeric_limits<int>::max() / repeats[d] ||
            (!sampling.gamma_centered && sampling.mesh[d] % 2 && repeats[d] % 2 == 0))
            return;
        grid[d] /= repeats[d];
        sampling.mesh[d] *= repeats[d];
        for (int j = 0; j < 3; ++j)
            cell(j, d) /= repeats[d];
    }

    Frame motif(frame);
    motif.set_nlocal(static_cast<int>(rows.size()));
    const auto select = [&](auto key) {
        const auto source = frame.span(key);
        auto dest = motif.span(key);
        for (int i = 0; i < motif.nlocal(); ++i)
            dest[i] = source[rows[i]];
    };
    select(kAtom_x);
    select(kAtom_y);
    select(kAtom_z);
    select(kAtom_atomic_number);
    if (frame.has("atoms", kAtomPwSpecies.key))
        select(kAtomPwSpecies);
    motif.box.set_cell(cell);
    PW reduced = internal::copy_pw_params(pw);
    reduced.set_grid(grid);
    reduced.set_k_points(sampling);
    try
    {
        if (!reduced.calc_energy(motif).converged)
            return;
    }
    catch (const std::invalid_argument& error)
    {
        // A legal full grid can lose the FFT guard plane on division,
        // or a sector can have fewer modes than its nominal filling.
        ATV_DEBUG("[pw] translation seed unavailable: {}", error.what());
        return;
    }

    // q + g in motif coordinates maps to k + G, G = repeats * (q + g) - k.
    // Volume-normalized plane-wave coefficients transfer unchanged.
    const auto& small = *reduced.setup_;
    const auto& trial = *reduced.workspace_;
    const auto indices = [](const internal::GVectorList& modes) {
        std::map<std::array<int, 3>, int> lookup;
        for (int i = 0; i < modes.count(); ++i)
            lookup.emplace(std::array{modes.h[i], modes.k[i], modes.l[i]}, i);
        return lookup;
    };
    const int occupied_per_sector = n_bands / copies;
    auto folded = ws.wfc_k;
    for (int ik = 0; ik < n_kpts; ++ik)
    {
        const auto& modes = prob.mesh.gv_k[ik];
        const auto lookup = indices(modes);
        const auto& k = prob.mesh.kg.kpoints[ik];
        auto& vectors = folded[ik];
        vectors = xt::zeros<std::complex<AccReal>>({n_bands, modes.count()});
        int first = 0;
        for (std::size_t iq = 0; iq < small.mesh.gv_k.size(); ++iq)
        {
            const auto& q = small.mesh.kg.kpoints[iq];
            std::array<int, 3> shift{};
            bool matches = true;
            for (int d = 0; d < 3; ++d)
            {
                const double delta = repeats[d] * q[d] - k[d];
                shift[d] = static_cast<int>(std::lround(delta));
                matches = matches && std::abs(delta - shift[d]) < 1e-12;
            }
            if (!matches)
                continue;
            const auto& g = small.mesh.gv_k[iq];
            if (first > n_bands - occupied_per_sector)
                return;
            for (int j = 0; j < g.count(); ++j)
            {
                const auto it = lookup.find(
                    {repeats[0] * g.h[j] + shift[0], repeats[1] * g.k[j] + shift[1], repeats[2] * g.l[j] + shift[2]});
                if (it == lookup.end())
                    return;
                for (int b = 0; b < occupied_per_sector; ++b)
                    vectors(first + b, it->second) = trial.wfc_k[iq](b, j);
            }
            first += occupied_per_sector;
        }
        if (first != n_bands)
            return;
    }

    // Only reciprocal vectors of the motif carry charge. Density is
    // intensive, so no additional factor of the number of copies enters.
    const auto lookup = indices(prob.gv0);
    const auto& g = small.gv0;
    ws.rho_G.fill(0.);
    for (int i = 0; i < g.count(); ++i)
    {
        const auto it = lookup.find({repeats[0] * g.h[i], repeats[1] * g.k[i], repeats[2] * g.l[i]});
        if (it != lookup.end())
            ws.rho_G[it->second] = trial.rho_G[i];
    }
    ws.wfc_k = std::move(folded);
}

void PW::ScfRun::fixed()
{
    AccReal e_band = 0;
    int iter_log = 0;

    ws.wfc_k.resize(n_kpts);
    internal::BandTolerance band_tol{pw.tol()};
    bool trial_only = !band_tol.at_target() && pw.max_iter() > 1;
    bool converge_trial = false;
    std::vector<std::optional<internal::TranslationPredictor>> translations(n_kpts);
    bool allow_translation = trial_only && !paw;
    bool used_translation = false;
    if (allow_translation)
        seed_translations(translations);
    pw.ensure_driver_built_(
        /*veff=*/
        [&] {
            pw.poisson_->step(ws);
            pw.xc_builder_->step(ws, pw.xc());
            update_dispersion();
            pw.veff_->step(ws, &band_ws);
            if (paw)
                paw->potential(ws);
        },
        /*diag=*/
        [&] {
            // Only unaccepted sweeps may use the residual schedule.
            pw.sweep_ = {trial_only ? band_tol.current() : band_target, trial_only};
            // The on-site residual uses unscaled projector populations. Once
            // the predictor reaches its final band target, resolve them below
            // the working density threshold, including explicit-grid guards.
            const auto target = paw && (!trial_only || band_tol.at_target())
                                    ? internal::band_residual_target(density_target)
                                    : pw.sweep_.band_tolerance;
            const auto tolerance = internal::fixed_band_solve_target(target);
            pw.davidson_->set_tolerance(tolerance);
            // After the independent pool has tested the filling, never
            // impose sector occupations again, even if bands have crossed.
            allow_translation = allow_translation && trial_only;
            used_translation = false;
            const auto refinement = !trial_only || converge_trial ? TrialRefinement::full
                                    : paw                         ? TrialRefinement::warm_only
                                                                  : TrialRefinement::include_seeds;
            const auto sector_refinement = band_tol.at_target() ? TrialRefinement::full : TrialRefinement::fixed_warm;
            const auto saved_point = ws.point();
            const auto band_point = band_ws.point();
            pw.density_->begin(ws);
            e_band = 0;
            for (int ik = layout.rank; ik < n_kpts; ik += layout.nprocs)
            {
                ws.bind(prob.mesh.point(ik));

                if (compact.fft)
                    compact.bind(prob.mesh.point(ik));
                auto& orbitals = ws.wfc_k[ik];
                std::swap(band_ws.wfc, orbitals);
                const AccReal weight = prob.mesh.kg.weights[ik];
                const bool folded =
                    allow_translation && translations[ik]->step(band_ws, ws, weight, tolerance, sector_refinement,
                                                                pw.density_->accumulation());
                used_translation = used_translation || folded;
                if (!folded)
                    pw.davidson_->step(band_ws, &seeds[ik], trial_only, &panels[ik], refinement);
                // Accumulate density on the requested grid.
                if (compact.fft)
                {
                    std::swap(compact.wfc, ws.wfc);
                    std::swap(compact.eigenvalues, ws.eigenvalues);
                    compact.bind(band_point);
                }

                for (int b = 0; b < n_bands; ++b)
                    e_band += weight * ws.eigenvalues[b] * static_cast<AccReal>(2);

                if (!folded)
                    pw.density_->accumulate_kpoint(ws, weight, n_bands);
                if (paw)
                    paw->accumulate(panels[ik], weight, n_bands, nullptr);
                std::swap(ws.wfc, orbitals);

                ws.bind(saved_point);
            }

#ifdef ATV_HAS_MPI
            if (layout.active)
            {
                MPI_Allreduce(MPI_IN_PLACE, pw.density_->accumulation(), ws.nr, mpi_real_type(), MPI_SUM,
                              MPI_COMM_WORLD);
                // Every rank must take the same predictor decision.
                std::array<AccReal, 2> totals{e_band, static_cast<AccReal>(used_translation)};
                MPI_Allreduce(MPI_IN_PLACE, totals.data(), 2, mpi_real_type(), MPI_SUM, MPI_COMM_WORLD);
                e_band = totals[0];
                used_translation = totals[1] > 0;
            }
#endif
        },
        /*dens=*/
        [&] {
            // Pre-mix bookkeeping hook (accumulation already done).
        },
        /*mix=*/
        [&] {
            // Evaluate at the density that generated this Hamiltonian,
            // before finish() saves it and applies the Pulay update.
            auto terms = iteration_energy(e_band);
            const auto residual = paw ? paw->finish(ws, *pw.density_, terms.total) : pw.density_->finish(ws);
            // Finish the cheaper sector prediction to the density target
            // before transferring to the full space. Ordinary warm starts
            // restore the independent pool one decade earlier. Always
            // test for crossings on the last allowed sweep.
            band_tol.tighten(residual);
            const auto transfer = used_translation ? density_target : 10 * density_target;
            trial_only = residual > transfer && iter_log + 2 < pw.max_iter();
            // The band schedule can reach its floor several decades before
            // the guarded density. Keep the two-correction Davidson predictor
            // while the density residual falls. Resolve stalled trials and
            // PAW on-site populations fully at the band target.
            converge_trial = band_tol.at_target() && (paw || (iter_log > 0 && residual >= pw.metrics_.residual));
            publish_metrics(terms.total, residual, iter_log);
            pw.result_.energy_ha = static_cast<double>(terms.total);
            pw.result_.energy = pw.result_.energy_ha / rounded_units::rydberg_to_hartree;
            internal::log_iteration_energy(terms, ws, prob.ions.ew_total, iter_log);
            ++iter_log;
        },
        density_target, band_target);

    pw.drive_stage_loop_(pw.max_iter(), pw.result_, frame);
}

/// Spin densities of the first iteration: those of a strained reference, or
/// the atomic total split by the channel electron counts.
void PW::seed_spin_density_(std::array<int, 2> occupied, const PW* spin_reference)
{
    const auto& prob = *setup_;
    auto& ws = *workspace_;
    const int n_elec = prob.ions.n_elec;
    const auto ng = static_cast<std::size_t>(ws.n_g);
    ws.rho_spin_G.resize(2);
    ws.rho_spin_G_old.resize(2);
    ws.V_xc_spin_G.resize(2);
    for (int s = 0; s < 2; ++s)
    {
        ws.rho_spin_G[s].resize({ng});
        ws.rho_spin_G_old[s].resize({ng});
        ws.V_xc_spin_G[s].resize({ng});
    }
    if (spin_reference)
    {
        internal::seed_strained_spin_density(*spin_reference->setup_, spin_reference->workspace_->density(), prob, ws);
    }
    else
    {
        // A uniform empty-spin guess can converge to a different magnetic
        // state across infinitesimal strains. Use the GTH atomic seed.
        if (occupied[1] == 0 && cpu::xc::is_pbe_family(xc()) && smearing() == electronic::Smearing::methfessel_paxton &&
            mp_order() == 1)
            internal::seed_gth_spin_density(prob, potentials(), ws);
        // Seed spin densities by splitting the atomic total density.
        const AccReal fa =
            (n_elec > 0) ? static_cast<AccReal>(occupied[0]) / static_cast<AccReal>(n_elec) : static_cast<AccReal>(0.5);
        const AccReal fb =
            (n_elec > 0) ? static_cast<AccReal>(occupied[1]) / static_cast<AccReal>(n_elec) : static_cast<AccReal>(0.5);
        for (int ig = 0; ig < ws.n_g; ++ig)
        {
            ws.rho_spin_G[0][ig] = fa * ws.rho_G[ig];
            ws.rho_spin_G[1][ig] = fb * ws.rho_G[ig];
        }
    }
    for (int ig = 0; ig < ws.n_g; ++ig)
    {
        ws.rho_spin_G_old[0][ig] = ws.rho_spin_G[0][ig];
        ws.rho_spin_G_old[1][ig] = ws.rho_spin_G[1][ig];
    }
}

int PW::count_bands_(std::array<int, 2> occupied) const
{
    const int filled = spin_polarized() ? std::max({occupied[0], occupied[1], 1}) : setup_->n_bands;
    if (smearing() == electronic::Smearing::none)
        return filled;
    // Empty states near E_F: ceil(N_e/2) + extra_bands (per spin channel
    // when collinear; closed-shell band when restricted).
    const int smeared = std::max((setup_->ions.n_elec + 1) / 2, 1) + extra_bands();
    return spin_polarized() ? std::max(smeared, filled) : smeared;
}

PWResult& PW::run_native_(const Frame& frame, const PW* spin_reference)
{
    // Any SCF replaces the state a cached derivative final state belongs to.
    final_state_.reset();
    dispersion_term_.reset();
    // Lazy build — convenience for callers that skip explicit build().
    if (!built_)
        build(frame);

    const auto layout = mpi_layout();
    const bool log_rank0 = (layout.rank == 0);

    // ── Shared problem assembly (identical to the CUDA backend) ──
    // Admission may call third-party radial physics. Preserve the accepted
    // problem/result until the complete candidate has been assembled.
    auto candidate = std::make_unique<internal::PWSetup>();
    auto scratch = std::make_unique<internal::PWWorkspace>();
    internal::setup_pw_problem(frame, potentials(), ecut_ry(), k_points(), *candidate, *scratch,
                               fft_grid().value_or(std::array<int, 3>{}), ecutrho_ry(), radial_);
    // Collinear occupation split: N↑ − N↓ = multiplicity − 1, N↑ + N↓ = n_elec.
    std::array<int, 2> occupied{};
    if (spin_polarized())
        occupied = internal::collinear_occupations(candidate->ions.n_elec, multiplicity(), "PW::calc_energy");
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
    result_.n_kpts_local = n_kpts / layout.nprocs + (layout.rank < n_kpts % layout.nprocs ? 1 : 0);
    const int n_elec = prob.ions.n_elec;
    ws.mix_beta = static_cast<AccReal>(mix_beta());
    ws.pulay_depth = pulay_depth();

    // Metallic smearing makes an odd valence-electron count legal on the
    // restricted path.
    const bool use_smear = (smearing() != ATV::electronic::Smearing::none);

    std::unique_ptr<internal::TsDispersion> ts;
    if (const auto* model = std::get_if<ATV::pw::TS>(&dispersion()))
    {
        ws.ts_local_G.resize(prob.V_loc_G.size());
        result_.ts_volumes.reserve(frame.nlocal());
        result_.ts_ratios.reserve(frame.nlocal());
        ts = std::make_unique<internal::TsDispersion>(frame, prob, model->shell_tolerance_ha);
    }

    int n_alpha = n_elec / 2;
    int n_beta = n_elec - n_alpha;
    if (spin_polarized())
    {
        n_alpha = occupied[0];
        n_beta = occupied[1];
        ws.nspin = 2;
        result_.magnetization = n_alpha - n_beta;
        seed_spin_density_({n_alpha, n_beta}, spin_reference);
    }
    else
    {
        // Same gate the force and stress paths apply, for the same reason:
        // without smearing the restricted path derives its band count as
        // n_elec / 2, so an odd count would drop an electron and converge on
        // a different system than the one asked for. Refusing an energy the
        // gradient paths already refuse is what keeps the three in step.
        if (!use_smear)
            internal::require_closed_shell(n_elec, "PW::calc_energy");
        ws.nspin = 1;
        result_.magnetization = 0;
    }

    const int n_bands = count_bands_({n_alpha, n_beta});
    if (log_rank0)
    {
        ATV_INFO("[pw] start atoms={} elec={} bands={} ecut_ry={} {} "
                 "k_mesh={}x{}x{} k_points={} ranks={} spin={} mult={} Na={} Nb={} smear={}",
                 frame.nlocal(), n_elec, n_bands, ecut_ry(), paw_.empty() ? "NC provider" : "PAW provider",
                 k_points().mesh[0], k_points().mesh[1], k_points().mesh[2], n_kpts, layout.nprocs,
                 spin_polarized() ? 2 : 1, spin_polarized() ? n_alpha - n_beta + 1 : 1, n_alpha, n_beta,
                 use_smear ? 1 : 0);
    }

    // ── Step-helper preparation (grid-sized scratch) ──
    xc_builder_->configure_spin(*this);
    xc_builder_->prepare(ws);
    veff_->prepare(ws);
    density_->reset(ws);
    // Path-local StepFns capture the run; drive_stage_loop_ owns iteration
    // and PwConverged.
    reset_built_driver_();
    ScfRun run(*this, frame, {n_alpha, n_beta}, n_bands, ts.get());
    if (use_smear && spin_polarized())
    {
        run.smeared_spin();
    }
    else if (use_smear)
    {
        run.smeared();
    }
    else if (spin_polarized())
    {
        run.fixed_spin();
    }
    else
    {
        run.fixed();
    }

    if (log_rank0 && result_.converged)
    {
        ATV_INFO("[pw] converged iter={} energy_ry={:.8f} e_fermi_ry={:.6f} "
                 "mag={:.4f}",
                 result_.iterations, result_.energy, result_.e_fermi, result_.magnetization);
    }
    else if (log_rank0)
    {
        ATV_WARN("[pw] not converged after {} iters energy_ry={:.8f}", max_iter(), result_.energy);
    }

    if (!use_smear && result_.iterations > 0)
        result_.n_elec_occ = n_elec;
    if (!spin_polarized())
    {
        result_.n_dn = result_.n_elec_occ / 2;
    }
    else if (!use_smear)
    {
        result_.n_dn = n_beta;
    }
    // Geometry-only: the dispersion term joins the converged SCF energy; its
    // forces and virial are added by every derivative of this solve.
    if (const auto* d3 = std::get_if<ATV::pw::D3>(&dispersion()))
    {
        dispersion_term_ = std::make_unique<internal::DispersionTerm>(internal::periodic_d3(frame, *d3));
    }
    else if (const auto* d2 = std::get_if<ATV::pw::D2>(&dispersion()))
    {
        dispersion_term_ = std::make_unique<internal::DispersionTerm>(internal::periodic_d2(frame, *d2));
    }
    if (dispersion_term_)
        internal::add_dispersion_energy(dispersion_term_->energy_ha, result_);
    if (ts)
        dispersion_term_ = std::make_unique<internal::DispersionTerm>(ts->term());
    if (!paw_.empty())
        return result_;
    // Keep only the identity here. The first derivative request extracts
    // bands lazily from this solve, including after an energy-only run.
    final_state_ = std::make_unique<internal::FinalStateCache>(
        internal::FinalStateCache{internal::solve_key(frame, *this), std::nullopt});
    return result_;
}

PWResult& PW::calc_energy(Frame& frame)
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) -> PWResult& { return calc_energy(native); });

    PWResult& res = calc_energy(std::as_const(frame));
    frame.meta.get(kEnergy) = res.energy * rounded_units::rydberg_to_ev;
    return res;
}

void PW::build_on(cpu::Runtime& rt)
{
    this->adopt_parent_units_(rt.context().exec.inherited_units ? *rt.context().exec.inherited_units
                                                                : rt.context().units);
    if (host_runtime_ && host_runtime_ != &rt)
        throw std::logic_error("PW: already nested on another Runtime");
    host_runtime_ = &rt;
}

void PW::destroy_on(cpu::Runtime& rt)
{
    if (host_runtime_ == &rt)
        host_runtime_ = nullptr;
}

BigInt PW::run_nested_erased(cpu::Context& ctx, cpu::Frame& frame, BigInt budget)
{
    if (units::needs_conversion(frame, "electronic"))
    {
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            Runtime::ScopedFrame binding(*ctx.exec.runtime, native);
            return run_nested_erased(ctx, native, budget);
        });
    }
    const bool want_forces = ctx.exec.forces_requested;
    // The plane-wave virial costs a second assembly and is unsupported for
    // some occupations, so it is computed only when the hosting plan reads it.
    const bool want_stress =
        ctx.exec.stress_requested && (ctx.exec.runtime != nullptr) && ctx.exec.runtime->stress_consumed();
    std::vector<std::array<double, 3>> forces;
    std::array<double, 6> stress{};
    {
        struct Nested
        {
            bool& flag;
            explicit Nested(bool& active) : flag(active) { flag = true; }
            Nested(const Nested&) = delete;
            Nested& operator=(const Nested&) = delete;
            ~Nested() { flag = false; }
        } nested{nested_active_};
        evaluate_(frame, want_forces ? &forces : nullptr, want_stress ? &stress : nullptr);
    }
    if (want_forces && forces.size() != static_cast<std::size_t>(frame.nlocal()))
        throw std::runtime_error("PW: force count mismatch");
    // The hosting phase owns zeroing, so every write is `+=`.
    const double energy = result_.energy * rounded_units::rydberg_to_ev;
    frame.meta.get(kEnergy) += energy;
    frame.meta.get(kEnergyElectronic) += energy;
    if (want_forces)
    {
        const int n = frame.nlocal();
        AccReal* __restrict fx = frame.span(kAtom_fx);
        AccReal* __restrict fy = frame.span(kAtom_fy);
        AccReal* __restrict fz = frame.span(kAtom_fz);
        for (int i = 0; i < n; ++i)
        {
            const auto& f = forces[static_cast<std::size_t>(i)];
            fx[i] += static_cast<AccReal>(f[0]);
            fy[i] += static_cast<AccReal>(f[1]);
            fz[i] += static_cast<AccReal>(f[2]);
        }
    }
    if (want_stress)
    {
        // kStress is the extensive virial W = σΩ [eV].
        const double vol = frame.box.volume();
        auto& st = frame.meta.get(kStress);
        for (int k = 0; k < 6; ++k)
            st[static_cast<std::size_t>(k)] += stress[static_cast<std::size_t>(k)] * vol;
    }
    return result_.iterations;
}

void PW::evaluate_(const Frame& frame, std::vector<std::array<double, 3>>* forces_out,
                   std::array<double, 6>* stress_out, internal::FinalBandState* analytic_state)
{
    if (!paw_.empty() && (forces_out || stress_out || analytic_state))
        throw std::invalid_argument("PAW derivatives are unsupported");
    if (frame.nlocal() == 0 && (forces_out || stress_out))
        throw std::invalid_argument("PW derivatives require a nonempty frame");
    // Nested requests always execute the parent stages.
    if (nested_active_ || !final_state_ || !(final_state_->key == internal::solve_key(frame, *this)))
        calc_energy(frame);
    // Only a standalone calc_energy() hands an unconverged result to its caller, who
    // can read the flag. A parent loop cannot, and the force and stress
    // formulas hold only at self-consistency.
    if ((nested_active_ || forces_out || stress_out) && !result_.converged)
    {
        throw std::runtime_error("PW: the SCF did not converge within max_iter = " + std::to_string(max_iter()) +
                                 " iterations, so its energy, forces and stress are not usable. "
                                 "Raise max_iter, lower mix_beta or turn on smearing");
    }
    if (!paw_.empty())
        return;
    electronic_derivatives_(frame, forces_out, stress_out, analytic_state);
    if (dispersion_term_ && (forces_out || stress_out))
    {
        internal::add_dispersion_derivatives(frame.box.volume(), dispersion_term_->forces_ha_bohr.front().data(),
                                             dispersion_term_->virial_ha.data(), forces_out, stress_out);
    }
    if (forces_out && std::holds_alternative<ATV::pw::TS>(dispersion()))
    {
        // Remove the drift from the combined force.
        for (int axis = 0; axis < 3; ++axis)
        {
            double sum = 0;
            for (const auto& f : *forces_out)
                sum += f[axis];
            for (auto& f : *forces_out)
                f[axis] -= sum / forces_out->size();
        }
    }
}

void PW::electronic_derivatives_(const Frame& frame, std::vector<std::array<double, 3>>* forces_out,
                                 std::array<double, 6>* stress_out, internal::FinalBandState* analytic_state)
{
    // Qualified semilocal ensembles share all-k tensor assembly, for
    // populated and empty spin channels alike: an exactly empty channel has
    // zero orbital density and a constant zero-density XC tangent.
    // MP1 keeps its signed occupations; qualifies_mp_tensor names the qualified
    // functionals. Multiplicity seeds the common-mu solve and cannot predict
    // whether all minority weights vanish. Independent external evidence covers
    // Gamma and full2x2x2 meshes.
    const bool qualified_model = xc() == cpu::xc::XCType::LSDA || cpu::xc::has_pbe_correlation(xc()) ||
                                 (xc() == cpu::xc::XCType::BLYP && smearing() == electronic::Smearing::fermi_dirac) ||
                                 (xc() == cpu::xc::XCType::PZ81 && (smearing() == electronic::Smearing::none ||
                                                                    smearing() == electronic::Smearing::fermi_dirac));
    const bool empty_seed = spin_polarized() && setup_ &&
                            internal::collinear_occupations(setup_->ions.n_elec, multiplicity(), "PW stress")[1] == 0;
    const bool qualified_filling = smearing() == electronic::Smearing::none ||
                                   smearing() == electronic::Smearing::fermi_dirac ||
                                   smearing() == electronic::Smearing::gaussian ||
                                   (smearing() == electronic::Smearing::methfessel_paxton &&
                                    internal::qualifies_mp_tensor(xc(), mp_order(), empty_seed));
    const bool closed_form = (stress_out != nullptr) && qualified_model && qualified_filling && setup_;
    const auto& setup = *setup_;
    const auto& ws = *workspace_;
    if (!closed_form && stress_out)
        *stress_out = internal::pw_stress_from_density(frame, *this, setup.strain_reference(), ws.density(), result_);
    if (!closed_form && !forces_out)
        return;
    if (!final_state_->bands)
    {
        auto grid = setup.grid();
        grid.local_potential = ws.V_loc_G;
        final_state_->bands = internal::extract_final_bands(grid, setup.ions, setup.mesh, ws.density(), ws.wfc, *this,
                                                            result_, 0, ws.wfc_k);
        auto& extracted = *final_state_->bands;
        result_.final_eigenvalues_ha = std::move(extracted.eigenvalues_ha);
        result_.final_occupations = std::move(extracted.occupations);
    }
    const auto& bands = *final_state_->bands;
    if (closed_form)
    {
        std::vector<Vec3> positions(static_cast<std::size_t>(frame.nlocal()));
        for (int i = 0; i < frame.nlocal(); ++i)
            positions[i] = {frame.span(kAtom_x)[i], frame.span(kAtom_y)[i], frame.span(kAtom_z)[i]};
        const internal::EwaldSummation ionic(positions, setup_->ions.ionic_charges, frame.box);
        internal::XCBuilder xc_scratch(rounded_pw92());
        xc_scratch.configure_spin(*this);
        std::vector<Vec3> local_kb(forces_out ? positions.size() : 0);
        const auto tensor =
            internal::assemble_frozen_functional_virial(setup.ions, setup.gv0, setup.mesh.gv_k, setup.mesh.kg.weights,
                                                        ws.density(), bands, xc(), ionic, xc_scratch, local_kb);
        if (!std::isfinite(tensor.max_antisymmetric_ha) || tensor.max_antisymmetric_ha > static_cast<AccReal>(1e-9))
            throw std::runtime_error("PW closed-form stress: nonsymmetric virial");
        constexpr int a[6] = {0, 1, 2, 0, 0, 1};
        constexpr int b[6] = {0, 1, 2, 1, 2, 2};
        std::array<double, 6> stress{};
        const double conversion = units::kHartreeInEv / frame.box.volume();
        for (int k = 0; k < 6; ++k)
        {
            const auto w = (tensor.total.virial_ha[3 * a[k] + b[k]] + tensor.total.virial_ha[3 * b[k] + a[k]]) / 2;
            if (!std::isfinite(w))
                throw std::runtime_error("PW closed-form stress: nonfinite virial");
            stress[k] = static_cast<double>(w) * conversion;
        }
        std::vector<std::array<double, 3>> forces;
        if (forces_out)
        {
            forces = internal::pw_forces_from_bands(frame, setup.ions, setup.gv0, setup.mesh.gv_k, {}, bands, &ionic,
                                                    std::move(local_kb));
        }
        *stress_out = stress;
        if (analytic_state)
            *analytic_state = bands;
        if (forces_out)
            *forces_out = std::move(forces);
        return;
    }
    *forces_out =
        internal::pw_forces_from_bands(frame, setup.ions, setup.gv0, setup.mesh.gv_k, setup.mesh.kb_proj_k, bands);
    if (!stress_out && analytic_state)
        *analytic_state = bands;
}

PWResult& PW::calc_forces(Frame& frame)
{
    using internal::Derivatives;
    Derivatives::evaluate(*this, frame, Derivatives::Request::forces);
    return result_;
}

std::array<double, 6> PW::calc_stress(Frame& frame)
{
    using internal::Derivatives;
    return Derivatives::evaluate(*this, frame, Derivatives::Request::stress);
}

std::array<double, 6> pw_stress_fd(const cpu::Frame& frame, const PW& method, double h)
{
    if (!method.paw_potentials().empty())
        throw std::invalid_argument("PAW derivatives are unsupported");
    if (units::has_frame_units(frame))
    {
        auto native = units::convert(frame, "electronic");
        auto result = internal::pw_stress_fd_impl(native, method, h);
        const auto source =
            units::PhysicalUnits::from_style(units::frame_profile(frame), units::reduced_reference(frame));
        const auto e = units::PhysicalUnits::from_style("electronic");
        const units::Conversion pressure(e.pressure(), source.pressure());
        for (auto& value : result)
            value = pressure(value);
        return result;
    }
    return internal::pw_stress_fd_impl(frame, method, h);
}

std::vector<std::array<double, 3>> pw_forces_fd(const cpu::Frame& frame, const PW& method, double h_ang)
{
    if (!method.paw_potentials().empty())
        throw std::invalid_argument("PAW derivatives are unsupported");
    if (units::needs_conversion(frame, "electronic"))
    {
        auto native = units::convert(frame, "electronic");
        auto result = pw_forces_fd(native, method, h_ang);
        const auto source =
            units::PhysicalUnits::from_style(units::frame_profile(frame), units::reduced_reference(frame));
        const auto e = units::PhysicalUnits::from_style("electronic");
        const units::Conversion force(e.force(), source.force());
        for (auto& row : result)
        {
            for (auto& value : row)
                value = force(value);
        }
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

    std::vector<std::array<double, 3>> forces(static_cast<std::size_t>(n), {0.0, 0.0, 0.0});
    const auto converged_energy = [](PW& solver, const cpu::Frame& at) {
        const auto& result = solver.calc_energy(at);
        if (!result.converged)
        {
            throw std::runtime_error("pw_forces_fd: a displaced SCF did not converge. Raise "
                                     "max_iter or lower mix_beta");
        }
        return result.energy;
    };
    // Energy is in Ry; convert dE/dR to eV/Å for the Frame force convention.
    const double ry_to_ev = rounded_units::rydberg_to_ev;

    for (int a = 0; a < n; ++a)
    {
        for (int k = 0; k < 3; ++k)
        {
            const StorageReal r0 = axes[k][a];

            axes[k][a] = r0 + static_cast<StorageReal>(h_ang);
            PW plus = internal::copy_pw_params(method);
            plus.build(work);
            const double e_plus = converged_energy(plus, work); // Ry

            axes[k][a] = r0 - static_cast<StorageReal>(h_ang);
            PW minus = internal::copy_pw_params(method);
            minus.build(work);
            const double e_minus = converged_energy(minus, work);

            axes[k][a] = r0;
            // F = -dE/dR with E in eV, R in Å
            forces[static_cast<std::size_t>(a)][static_cast<std::size_t>(k)] =
                -(e_plus - e_minus) * ry_to_ev / (2.0 * h_ang);
        }
    }
    return forces;
}

} // namespace ATV::cpu::pw
