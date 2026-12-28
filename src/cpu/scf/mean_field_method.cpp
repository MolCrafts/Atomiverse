/// @file cpu/scf/mean_field_method.cpp
/// @brief `MeanFieldMethod<D>` template implementation — Frame API; a
///        Driver<scf::Phase> loop over the sub-spec-02 stages, funneled
///        through the private drive_scf_. Explicit instantiations for the four
///        concrete methods live here; the per-method ctor defaults +
///        resolve_occupation live in rhf/uhf/rks/uks.cpp.

#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/cpu/scf/methods.h"
#include "atomiverse/cpu/scf/stages/rohf_occupation_stage.h"
#include "atomiverse/cpu/units/frame.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include <omp.h>

#include "atomiverse/core/log.h"
#include "atomiverse/core/rhf_reflection.h"

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/core/xmath.hpp>
#include <xtensor/reducers/xnorm.hpp>
#include <xtensor/reducers/xreducer.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/electronic/aspc_predictor.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/linalg/density.h"    // build_density_matrix (CPMD fixed-density step)
#include "atomiverse/cpu/linalg/eigensolve.h" // CanonicalOrth, build_orthogonalization_matrix
#include "atomiverse/cpu/observe/mulliken.h"
#include "atomiverse/cpu/scf/dftd4.h"
#include "atomiverse/cpu/scf/ecp_potential.h"
#include "atomiverse/cpu/scf/internal/basis_lookup.h"
#include "atomiverse/cpu/scf/internal/external_field.h"
#include "atomiverse/cpu/scf/internal/gradient.h"
#include "atomiverse/cpu/scf/internal/hamiltonian_builder.h"
#include "atomiverse/cpu/scf/internal/hueckel_guess.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/level_shift.h" // kLevelShiftSkipThreshold
#include "atomiverse/cpu/scf/internal/mean_field_energy.h"
#include "atomiverse/cpu/scf/internal/minao.h"
#include "atomiverse/cpu/scf/internal/orbital_canonicalization.h"
#include "atomiverse/cpu/scf/internal/pcm.h"
#include "atomiverse/cpu/scf/internal/periodic_hf.h"
#include "atomiverse/cpu/scf/internal/point_charges.h"
#include "atomiverse/cpu/scf/internal/sap_guess.h"
#include "atomiverse/cpu/scf/internal/scf_moments.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "atomiverse/cpu/scf/internal/x2c.h"
#include "atomiverse/cpu/scf/scf_guess.h"     // apply_homo_lumo_mixing
#include "atomiverse/cpu/scf/spin_analysis.h" // compute_spin_contamination

namespace ATV::cpu::scf
{

namespace
{

/// @brief Publish the two Car-Parrinello electronic energies [eV] on the frame
///        so Thermo, observers and `cpu::md::CpmdConserved` see the
///        adiabaticity signal (which `CpmdConserved` requires: it throws on an
///        absent key rather than silently dropping T_e from E_cons).
///
/// The keys are open-schema (not pre-inserted by `Frame(int)`), so the first
/// step inserts and later steps overwrite — the `kDipole` pattern, mirrored
/// from the GPW CPMD twin (src/cpu/gpw/gpw_evaluator.cpp).
/// @param frame     Frame to write.
/// @param te_ev     Fictitious electronic kinetic energy T_e [eV].
/// @param etherm_ev Electronic Nosé–Hoover thermostat energy [eV].
void publish_electronic_energies(Frame& frame, double te_ev, double etherm_ev)
{
    if (!frame.meta.contains(kEnergyElectronKinetic.key))
    {
        frame.meta.insert(kEnergyElectronKinetic, te_ev);
    }
    else
    {
        frame.meta.set(kEnergyElectronKinetic, te_ev);
    }
    if (!frame.meta.contains(kEnergyElectronThermostat.key))
    {
        frame.meta.insert(kEnergyElectronThermostat, etherm_ev);
    }
    else
    {
        frame.meta.set(kEnergyElectronThermostat, etherm_ev);
    }
}

/// @brief Refuse a standalone (non-nested) entry under Car-Parrinello.
///
/// `calc_energy` / `calc_forces` evaluate ONE geometry, and CP is the dynamics of the
/// electrons ALONG a nuclear trajectory — there is no trajectory here to
/// follow, so the request is meaningless rather than merely unsupported.
/// Hence `std::logic_error`, matching the GPW twin's entry-point convention.
/// @param cpmd  The method's `cpmd` flag.
/// @param entry Fully-qualified entry name, interpolated into the message.
/// @throws std::logic_error when `cpmd` is true.
void refuse_standalone_cpmd(bool cpmd, const char* entry)
{
    if (!cpmd)
        return;
    throw std::logic_error(std::string(entry) + ": cpmd = true is a nested-MD-force-slot method — the electrons "
                                                "follow the nuclei, and a standalone single point has no nuclear "
                                                "trajectory. Bind this method at md::Phase::force in a cpu::md::MD "
                                                "loop, or clear cpmd.");
}

/// @brief Refuse a combination that would drop the VV10 term or its derivative.
[[noreturn]] void refuse_with_vv10(const char* other)
{
    throw std::invalid_argument(std::string("MeanFieldMethod: VV10 supports the standalone ground-state energy only, "
                                            "not ") +
                                other);
}

} // namespace

template <typename D>
void MeanFieldMethod<D>::set_threads(int n)
{
    if (n < 1)
        return;
    requested_threads_ = n;
    cpu::Driver<ATV::scf::Phase>::set_threads(n);
    if (n > 0)
        omp_set_num_threads(n);
}

// ── Lifecycle ─────────────────────────────────────────────────────────────────

template <typename D>
xc::XCType MeanFieldMethod<D>::select_functional_(std::shared_ptr<const ATV::electronic::XcFunctional> functional,
                                                  ATV::electronic::XcSpin spin)
{
    using namespace ATV::electronic;
    if (!functional)
        throw std::invalid_argument("KS: XC provider must not be null");
    const auto mask = static_cast<unsigned>(functional->ingredients());
    if ((mask & 1u) == 0 || (mask & ~7u) != 0)
    {
        throw std::invalid_argument("KS: molecular grids implement rho/sigma/tau "
                                    "only; Laplacian unavailable");
    }
    if (!functional->supports(spin, XcOrder::Energy) || !functional->supports(spin, XcOrder::First))
    {
        throw std::invalid_argument("KS: XC provider requires energy and first "
                                    "derivatives for this spin");
    }
    const auto* builtin = dynamic_cast<const xc::BuiltinXc*>(functional.get());
    xc_type_ = builtin ? builtin->type() : xc::XCType::Custom;
    xc_functional_ = std::move(functional);
    return xc_type_;
}

template <typename D>
MeanFieldMethod<D>::MeanFieldMethod(BasisSet basis_in, int charge_in) : basis_(basis_in), charge_(charge_in)
{
}
template <typename D>
MeanFieldMethod<D>::~MeanFieldMethod() = default;
template <typename D>
// NOLINTNEXTLINE(bugprone-exception-escape): moving a driver bound to a Runtime has to end the program
MeanFieldMethod<D>::MeanFieldMethod(MeanFieldMethod&&) noexcept = default;

// ── Settings ──────────────────────────────────────────────────────────────────

namespace
{

[[noreturn]] void refuse(const char* setter, const char* rule)
{
    throw std::invalid_argument(std::string("MeanFieldMethod::") + setter + ": " + rule);
}

} // namespace

template <typename D>
void MeanFieldMethod<D>::set_electrons_(const char* method, int n_alpha, int n_beta, bool excess_alpha)
{
    if (n_alpha < 0 || n_beta < 0 || (excess_alpha && n_alpha < n_beta))
    {
        throw std::invalid_argument(std::string(method) + ": n_alpha (" + std::to_string(n_alpha) + ") and n_beta (" +
                                    std::to_string(n_beta) + ") must be nonnegative" +
                                    (excess_alpha ? ", with the unpaired electrons in alpha (n_alpha >= n_beta)" : ""));
    }
    n_alpha_ = n_alpha;
    n_beta_ = n_beta;
}

template <typename D>
void MeanFieldMethod<D>::set_ghost_atoms(std::vector<int> indices)
{
    if (std::ranges::any_of(indices, [](int i) { return i < 0; }))
        refuse("set_ghost_atoms", "atom indices must be nonnegative");
    ghost_atoms_ = std::move(indices);
}

template <typename D>
void MeanFieldMethod<D>::set_ecp(std::string family)
{
    if (!family.empty())
        EcpPotential::family_table(family); // throws for an unknown name
    ecp_ = std::move(family);
}

template <typename D>
void MeanFieldMethod<D>::set_point_charges(std::vector<cpu::EmbeddingSite> sites, bool self_energy)
{
    if (!std::ranges::all_of(sites, [](const cpu::EmbeddingSite& s) {
            return std::isfinite(s.x) && std::isfinite(s.y) && std::isfinite(s.z) && std::isfinite(s.q);
        }))
        refuse("set_point_charges", "positions and charges must be finite");
    point_charges_ = std::move(sites);
    embed_self_energy_ = self_energy;
}

template <typename D>
void MeanFieldMethod<D>::set_external_field(const std::array<double, 3>& field)
{
    if (!std::ranges::all_of(field, [](double f) { return std::isfinite(f); }))
        refuse("set_external_field", "components must be finite");
    external_field_ = field;
}

template <typename D>
void MeanFieldMethod<D>::set_exact_exchange(std::optional<double> fraction)
{
    if (fraction && (!(*fraction >= 0) || !std::isfinite(*fraction)))
        refuse("set_exact_exchange", "fraction must be finite and >= 0");
    set_(exact_exchange_, fraction);
}

template <typename D>
void MeanFieldMethod<D>::set_vv10(bool enabled)
{
    if (enabled && (method_ != MeanFieldType::KS || xc_type_ != xc::XCType::WB97M))
        refuse("set_vv10", "the nonlocal correlation belongs to RKS and UKS with the WB97M functional");
    vv10_ = enabled;
}

template <typename D>
double MeanFieldMethod<D>::nonlocal_energy() const
{
    if (!has_result())
        throw std::logic_error("MeanFieldMethod::nonlocal_energy: requires a converged result");
    return e_nlc_;
}

template <typename D>
void MeanFieldMethod<D>::set_convergence(double tol, std::optional<double> residual)
{
    if (!(tol > 0) || !std::isfinite(tol))
        refuse("set_convergence", "tol must be finite and > 0 [Hartree]");
    if (residual && (!(*residual > 0) || !std::isfinite(*residual)))
        refuse("set_convergence", "residual must be finite and > 0");
    tol_ = tol;
    residual_ = residual;
}

template <typename D>
double MeanFieldMethod<D>::residual_tol_(double tol) const
{
    return residual_.value_or(std::sqrt(tol));
}

template <typename D>
void MeanFieldMethod<D>::set_max_iter(int n)
{
    if (n < 1)
        refuse("set_max_iter", "the cap must be at least 1");
    max_iter_ = n;
}

template <typename D>
void MeanFieldMethod<D>::set_diis(int history, int start)
{
    if (history < 0 || start < 0)
        refuse("set_diis", "history and start must be >= 0");
    diis_history_ = history;
    diis_start_ = start;
}

template <typename D>
void MeanFieldMethod<D>::set_mixer(MixerKind kind, double switch_tol)
{
    if (!(switch_tol >= 0) || !std::isfinite(switch_tol))
        refuse("set_mixer", "switch_tol must be finite and >= 0");
    set_(mixer_, kind);
    set_(mixer_switch_tol_, switch_tol);
}

template <typename D>
void MeanFieldMethod<D>::set_damping(double fraction)
{
    if (!(fraction >= 0 && fraction < 1))
        refuse("set_damping", "fraction must be in [0, 1)");
    set_(damping_, fraction);
}

template <typename D>
void MeanFieldMethod<D>::set_level_shift(double shift)
{
    if (!std::isfinite(shift))
        refuse("set_level_shift", "shift must be finite [Hartree]");
    set_(level_shift_, shift);
}

template <typename D>
void MeanFieldMethod<D>::set_linear_dependency_threshold(double threshold)
{
    if (!std::isfinite(threshold))
        refuse("set_linear_dependency_threshold", "threshold must be finite");
    lindep_threshold_ = threshold;
}

template <typename D>
void MeanFieldMethod<D>::set_soscf(bool enabled, double start, int max_micro, double trust)
{
    if (!std::isfinite(start))
        refuse("set_soscf", "start must be finite");
    if (max_micro < 1)
        refuse("set_soscf", "max_micro must be at least 1");
    if (!(trust > 0) || !std::isfinite(trust))
        refuse("set_soscf", "trust must be finite and > 0");
    set_(soscf_, enabled);
    set_(soscf_start_, start);
    set_(soscf_max_micro_, max_micro);
    set_(soscf_trust_, trust);
}

template <typename D>
void MeanFieldMethod<D>::set_mom(MomStyle style, const SlaterDeterminant& reference)
{
    if (style == MomStyle::Off)
        refuse("set_mom", "style must be MOM or IMOM; clear_mom() returns to the Aufbau filling");
    store_mom_reference_(reference);
    mom_ = style;
}

template <typename D>
void MeanFieldMethod<D>::clear_mom()
{
    mom_ = MomStyle::Off;
    mom_ref_C_alpha_ = RealMatrix{};
    mom_ref_C_beta_ = RealMatrix{};
}

template <typename D>
void MeanFieldMethod<D>::set_density_fitting(RI mode, AuxBasis aux_basis)
{
    set_(ri_, mode);
    set_(aux_basis_, aux_basis);
}

template <typename D>
void MeanFieldMethod<D>::set_coulomb(Coulomb kind, int cfmm_order, double cfmm_threshold)
{
    if (cfmm_order < 0)
        refuse("set_coulomb", "cfmm_order must be >= 0");
    if (!(cfmm_threshold > 0 && cfmm_threshold < 1))
        refuse("set_coulomb", "cfmm_threshold must be in (0, 1)");
    set_(coulomb_, kind);
    set_(cfmm_order_, cfmm_order);
    set_(cfmm_threshold_, cfmm_threshold);
}

template <typename D>
void MeanFieldMethod<D>::set_grid(GridLevel level)
{
    set_(grid_level_, level);
}

template <typename D>
void MeanFieldMethod<D>::set_grid(int n_radial, int n_angular)
{
    if (n_radial < 1 || n_angular < 1)
        refuse("set_grid", "n_radial and n_angular must be at least 1");
    set_(grid_level_, GridLevel::SG0);
    set_(n_radial_, n_radial);
    set_(n_angular_, n_angular);
}

template <typename D>
void MeanFieldMethod<D>::set_max_memory_mb(double megabytes)
{
    if (!(megabytes >= 0) || !std::isfinite(megabytes))
        refuse("set_max_memory_mb", "the budget must be finite and >= 0 [MB]");
    max_memory_mb_ = megabytes;
}

template <typename D>
void MeanFieldMethod<D>::copy_settings_(const MeanFieldMethod& other)
{
    ghost_atoms_ = other.ghost_atoms_;
    ecp_ = other.ecp_;
    x2c_ = other.x2c_;
    point_charges_ = other.point_charges_;
    embed_self_energy_ = other.embed_self_energy_;
    external_field_ = other.external_field_;
    dispersion_ = other.dispersion_;
    exact_exchange_ = other.exact_exchange_;
    vv10_ = other.vv10_;
    tol_ = other.tol_;
    residual_ = other.residual_;
    max_iter_ = other.max_iter_;
    diis_history_ = other.diis_history_;
    diis_start_ = other.diis_start_;
    mixer_ = other.mixer_;
    mixer_switch_tol_ = other.mixer_switch_tol_;
    damping_ = other.damping_;
    level_shift_ = other.level_shift_;
    lindep_threshold_ = other.lindep_threshold_;
    soscf_ = other.soscf_;
    soscf_start_ = other.soscf_start_;
    soscf_max_micro_ = other.soscf_max_micro_;
    soscf_trust_ = other.soscf_trust_;
    init_guess_ = other.init_guess_;
    ri_ = other.ri_;
    aux_basis_ = other.aux_basis_;
    coulomb_ = other.coulomb_;
    cfmm_order_ = other.cfmm_order_;
    cfmm_threshold_ = other.cfmm_threshold_;
    grid_level_ = other.grid_level_;
    n_radial_ = other.n_radial_;
    n_angular_ = other.n_angular_;
    max_memory_mb_ = other.max_memory_mb_;
    mpi_ = other.mpi_;
    compute_force_ = other.compute_force_;
    requested_threads_ = other.requested_threads_;
    if constexpr (std::is_same_v<D, RHF>)
    {
        auto& self = static_cast<RHF&>(*this);
        const auto& source = static_cast<const RHF&>(other);
        self.set_periodic(source.periodic());
        self.set_convergence(other.tol_, other.residual_, source.density_tol());
    }
    stages_stale_ = true;
}

template <typename D>
void MeanFieldMethod<D>::set_predictor(int order, int corrector_steps, double corrector_tol, bool fallback)
{
    if (corrector_steps < 1)
        throw std::invalid_argument("MeanFieldMethod::set_predictor: corrector_steps must be at least 1");
    if (!(corrector_tol > 0) || !std::isfinite(corrector_tol))
        throw std::invalid_argument("MeanFieldMethod::set_predictor: corrector_tol must be finite and > 0");
    use_predictor_ = true;
    corrector_steps_ = corrector_steps;
    corrector_tol_ = corrector_tol;
    fallback_full_scf_ = fallback;
    aspc_alpha_ = std::make_unique<electronic::ASPCPredictor>(order);
    aspc_beta_ = std::make_unique<electronic::ASPCPredictor>(order);
}

// ── Stage wiring + Plan compile (lazy, once) ──────────────────────────────────

template <typename D>
void MeanFieldMethod<D>::release_host_plan_()
{
    if (host_registered_ && host_runtime_)
        host_runtime_->destroy_plan(this->plan());
    host_registered_ = false;
}

template <typename D>
void MeanFieldMethod<D>::reset_built_driver_()
{
    // Drop the wired stages and every trace of their Plan / criterion
    // registration, so ensure_driver_built_ can rebind cleanly against the
    // current object. Reaches the loop-node internals directly (they are
    // protected precisely so a subclass can drive its own loop). A parent
    // Runtime that holds the old stages releases them first.
    release_host_plan_();
    fock_stage_ = nullptr;
    rohf_couple_stage_ = nullptr;
    mix_stage_ = nullptr;
    diag_stage_ = nullptr;
    density_stage_ = nullptr;
    converged_stage_ = nullptr;
    soscf_stepper_ = nullptr;
    this->pending_.clear();
    this->owned_components_.clear();
    this->plan_ = {};
    this->criteria_.clear();
    this->criteria_owned_.clear();
    this->backend_.reset();
    driver_built_ = false;
}

template <typename D>
void MeanFieldMethod<D>::ensure_driver_built_()
{
    if (driver_built_)
    {
        if (wired_self_ == this && !stages_stale_)
            return;
        // A move invalidates the references of the stages, a setter the values
        // that they copied.
        reset_built_driver_();
    }

    // Wire each stage to this method's PLAINLY-NAMED members by reference (no
    // state bag); the discrete method config is captured by value now that all
    // knobs are finalized. restricted_ / is_hf_ are set by the caller
    // (drive_scf_) before this runs.
    //
    // ROHF (RestrictedOpen) is the same stage sequence with a hybrid wiring:
    // unrestricted Fock build → RohfCoupleStage (F_α/F_β → Roothaan F_eff in
    // the α channel; mix @ order −1) → single-channel DIIS on F_eff with the
    // P_tot commutator → restricted diagonalization (one MO set, C_β = C_α) →
    // unrestricted split-occupation density whose energy reads the preserved
    // TRUE spin Focks (never F_eff).
    // Generalized (GHF) is a single-channel loop at spinor dimension 2n:
    // FockStage/DensityStage take the explicit spinor branch, while the
    // mix / diagonalize / converged stages run their restricted
    // (single-channel) path unchanged — on the 2n-dimensional members with
    // the spinor metric S⊗1₂ (the DIIS error FPS − SPF is then exactly the
    // spinor commutator).
    const bool rohf = (spin_ == SpinType::RestrictedOpen);
    const bool generalized = (spin_ == SpinType::Generalized);
    // RI (density fitting) is wired for the RHF/UHF and RKS/UKS Fock
    // builds only. ROHF routes through the unrestricted Fock build but is
    // deliberately refused until its RI path is validated; GHF uses
    // the exact spin-block J/K engine; the SOSCF stepper builds its own
    // exact-ERI Fock internally and would silently desynchronize from a
    // fitted loop. No silent fallback — throw with the reason.
    if (ri_ != RI::None)
    {
        if (rohf)
        {
            throw std::runtime_error("MeanFieldMethod: RI (density fitting) is not wired for "
                                     "ROHF in this link — use set_density_fitting(RI::None).");
        }
        if (generalized)
        {
            throw std::runtime_error("MeanFieldMethod: RI (density fitting) is not wired for "
                                     "GHF (generalized spinor Fock uses exact J/K) — use "
                                     "set_density_fitting(RI::None).");
        }
        if (soscf_)
        {
            throw std::runtime_error("MeanFieldMethod: RI (density fitting) cannot be combined "
                                     "with soscf — the CIAH stepper builds exact-ERI Fock "
                                     "matrices internally and would be inconsistent with the "
                                     "fitted SCF loop.");
        }
    }
    if (coulomb_ == Coulomb::CFMM && ri_ != RI::None)
    {
        throw std::runtime_error("MeanFieldMethod: Coulomb::CFMM is mutually exclusive with "
                                 "RI::J/JK — pick one J route (CFMM multipole or density fitting).");
    }
    if (coulomb_ == Coulomb::CFMM && generalized)
    {
        throw std::runtime_error("MeanFieldMethod: Coulomb::CFMM is not wired for GHF — use "
                                 "set_coulomb(Coulomb::Direct) with GHF.");
    }
    fock_stage_ = std::make_unique<FockStage>(
        restricted_, is_hf_, xc_type_, grid_level_, n_radial_, n_angular_, exact_exchange_.value_or(-1.0),
        /*fixed_grid=*/nullptr, integral_view_(), P_alpha_, P_beta_, F_alpha_, F_beta_, J_, e_xc_grid_,
        e_exact_exchange_, int_n_alpha_, int_n_beta_, ri_, aux_basis_, generalized, pcm_.get(), e_solvent_,
        e_pcm_fock_half_, coulomb_, cfmm_order_, cfmm_threshold_, xc_functional_.get(), max_memory_mb_, mpi_);
    if (rohf)
    {
        rohf_couple_stage_ = std::make_unique<RohfCoupleStage>(S_, P_alpha_, P_beta_, F_alpha_, F_beta_,
                                                               F_alpha_uncoupled_, F_beta_uncoupled_, P_total_);
    }
    if (soscf_)
    {
        soscf_stepper_ = std::make_unique<internal::SOSCFStepper>(
            restricted_, integral_view_(), n_alpha_, n_beta_, Hcore_, v_nuc_, F_alpha_, F_beta_, P_alpha_, P_beta_,
            C_alpha_, C_beta_, eig_alpha_, eig_beta_, soscf_max_micro_, soscf_trust_);
    }
    mix_stage_ = std::make_unique<MixStage>(restricted_ || rohf || generalized, diis_history_ > 0, diis_start_,
                                            std::max(diis_history_, 1), level_shift_, mixer_, mixer_switch_tol_, soscf_,
                                            soscf_start_, S_, X_, rohf ? P_total_ : P_alpha_, P_beta_, iter_, e_total_,
                                            F_alpha_, F_beta_, err_alpha_, err_beta_, soscf_active_);
    diag_stage_ = std::make_unique<DiagonalizeStage>(restricted_ || rohf || generalized, F_alpha_, F_beta_, S_, X_,
                                                     n_dropped_, C_alpha_, C_beta_, eig_alpha_, eig_beta_,
                                                     soscf_stepper_.get(), soscf_active_);
    density_stage_ = std::make_unique<DensityStage>(
        restricted_, is_hf_, damping_, C_alpha_, C_beta_,
        rohf ? F_alpha_uncoupled_ : (is_hf_ ? fock_stage_->physical_alpha_ : F_alpha_),
        rohf ? F_beta_uncoupled_ : (is_hf_ ? fock_stage_->physical_beta_ : F_beta_), Hcore_, J_, n_alpha_, n_beta_,
        n_basis_, diis_active_, e_xc_grid_, e_exact_exchange_, v_nuc_, P_alpha_, P_beta_, e_total_, e_one_, e_coulomb_,
        generalized, e_solvent_, e_pcm_fock_half_, S_, mom_, mom_ref_C_alpha_, mom_ref_C_beta_);
    converged_stage_ = std::make_unique<ScfConverged>(tol_, residual_tol(), restricted_ || rohf || generalized,
                                                      e_total_, err_alpha_, err_beta_);

    this->on(ATV::scf::Phase::fock).add_ref(*fock_stage_);
    if (rohf)
    {
        this->on(ATV::scf::Phase::mix)
            .add_ref(*rohf_couple_stage_,
                     /*order=*/-1);
    }
    this->on(ATV::scf::Phase::mix).add_ref(*mix_stage_);
    this->on(ATV::scf::Phase::diagonalize).add_ref(*diag_stage_);
    if (rohf && is_hf_)
    {
        this->on(ATV::scf::Phase::diagonalize)
            .add(RohfOccupationStage(n_basis_, n_alpha_, n_beta_, F_alpha_uncoupled_, C_alpha_, C_beta_, eig_alpha_,
                                     eig_beta_),
                 +1);
    }
    this->on(ATV::scf::Phase::density).add_ref(*density_stage_);
    this->add_criterion_ref(*converged_stage_);

    // Whole-molecule serial evaluator — no spatial decomposition.
    this->set_serial_on_replica();
    this->build(); // Driver::build — compile the Plan (un-hidden via using).
    driver_built_ = true;
    stages_stale_ = false;
    wired_self_ = this;
}

// ── Nested driver lifecycle ───────────────────────────────────────────────────

template <typename D>
void MeanFieldMethod<D>::build_on(cpu::Runtime& rt)
{
    this->adopt_parent_units_(rt.context().exec.inherited_units ? *rt.context().exec.inherited_units
                                                                : rt.context().units);
    // Stage wiring needs geometry (internal::IntegralWorkspace dimensions), so
    // each nested solve registers the stage plan on this Runtime itself
    // (drive_scf_core_) and runs every iteration on it — no private backend.
    if (host_runtime_ && host_runtime_ != &rt)
    {
        throw std::logic_error("MeanFieldMethod: already nested on another "
                               "Runtime");
    }
    host_runtime_ = &rt;
    // The one thing a nested build CAN check: Car-Parrinello shares the
    // nuclear clock, and only a `TimestepProvider` in the same loop can
    // publish it. `cpu::md::MD::build()` refuses the missing provider itself;
    // this catches the loop that pushes nothing at all (Evaluate / Minimize),
    // where `cpmd_dt_fs_ = 0` would otherwise propagate the electrons by zero
    // and silently produce a Born-Oppenheimer-looking trajectory with a frozen
    // wavefunction.
    if (cpmd_ && !(cpmd_dt_fs_ > 0.0))
    {
        throw std::runtime_error("MeanFieldMethod: cpmd requires an MD integrator publishing the "
                                 "timestep — no timestep was pushed into this method (nest it at "
                                 "md::Phase::force in a cpu::md::MD loop whose integrator "
                                 "implements TimestepProvider).");
    }
}

template <typename D>
void MeanFieldMethod<D>::destroy_on(cpu::Runtime& rt)
{
    if (host_runtime_ != &rt)
        return;
    reset_built_driver_();
    host_runtime_ = nullptr;
}

template <typename D>
int MeanFieldMethod<D>::run_nested_erased(cpu::Context& ctx, cpu::Frame& f, int budget)
{
    // The ASPC predictor is MD-only, and this is the only place that can see
    // otherwise. `mc::Transaction::rollback` restores a rejected trial's
    // geometry bitwise but cannot notify an evaluator, so the rejected density
    // stays in the history — and the predictor then extrapolates a
    // time-continuous history across an accept/reject jump and corrects it at
    // the loosened `corrector_tol_`. The returned energy becomes a function of
    // configurations the chain never visited, so Metropolis is applied to
    // history-dependent energies and detailed balance breaks silently. (Plain
    // last-density reuse is fine: a guess does not survive convergence.)
    //
    // FIRST, before any SCF work — including the CPMD cold seed and XL-BOMD's
    // engagement below — so a refused configuration costs no solve.
    if (vv10_)
        refuse_with_vv10("a parent loop");
    if (use_predictor_ && ctx.mc.proposal != nullptr)
    {
        throw std::runtime_error("MeanFieldMethod: the ASPC predictor is MD-only — rejected MC "
                                 "moves poison the density history and break detailed balance; "
                                 "build the method without set_predictor() for sampling");
    }
    // XL-BOMD engages here and nowhere else: the auxiliary density lives on
    // the nuclear clock, so the nested entry is both the only place it may
    // propagate and the natural place to refuse a second guess owner (and a
    // dissipation order Table I does not have) before any SCF is spent.
    if (cpmd_ && ctx.exec.trial_evaluation)
    {
        throw std::runtime_error("MeanFieldMethod: Car-Parrinello propagation "
                                 "cannot score reversible trials");
    }
    engage_xl_bomd_();
    if (cpmd_)
    {
        // Production Car-Parrinello step: no SCF at all — a fixed-density
        // evaluation plus one electronic velocity-Verlet advance.
        if (cpmd_alpha_ && cpmd_alpha_->ready())
        {
            cpmd_step_(f, !(ctx.exec.initializing_forces || ctx.exec.trial_evaluation));
            return 0;
        }
        // Cold seed. Validate BEFORE any SCF work so a refused configuration
        // costs a driver build, and so the CPMD gate (not a downstream
        // force-path gate of the same knob) is the one that speaks.
        validate_cpmd_config_();
        DriveOpts opts;
        opts.nested = true;
        opts.apply_aspc = !(ctx.exec.initializing_forces || ctx.exec.trial_evaluation);
        opts.warm_start = opts.apply_aspc;
        opts.forces = true; // CP nuclei need Born-Oppenheimer forces at t = 0
        opts.write_energy = true;
        opts.accumulate = true; // in-plan: the driver zeroed; we are a co-author
        if (budget > 0)
            opts.max_iter = budget;
        drive_scf_(f, nullptr, opts);
        if (!this->converged())
        {
            throw std::runtime_error("MeanFieldMethod: the Car-Parrinello seed SCF did not "
                                     "converge (" +
                                     this->stop_reason() +
                                     ") — CP propagates FROM a stationary state, and seeding off "
                                     "it injects fictitious kinetic energy that never leaves.");
        }
        cpmd_seed_();
        // The electrons have not moved yet: publish zeros so a consumer of
        // `kEnergyElectronKinetic` (cpu::md::CpmdConserved) sees the key from
        // the first step rather than throwing on the seed.
        last_te_ev_ = 0.0;
        last_etherm_ev_ = 0.0;
        publish_electronic_energies(f, last_te_ev_, last_etherm_ev_);
        return iterations_;
    }
    DriveOpts opts;
    opts.nested = true;
    // Force preparation is an evaluation, not a tick of the nuclear clock.
    // Bypass both history-based guesses and all predictor/XL history writes.
    opts.apply_aspc = !(ctx.exec.initializing_forces || ctx.exec.trial_evaluation);
    // A minimizer's line-search trial still warm-starts from (and leaves) the
    // plain last density: it may become the committed evaluation
    // (`trial_invariant`). MC trials and force preparation stay cold.
    opts.warm_start = opts.apply_aspc || ctx.opt.line_search_trial;
    // The outer loop's per-phase force policy, ANDed down the Context by the
    // Runtime: an energy-only phase (MC's trial `energy`) skips the whole
    // gradient — for a QM method the dominant cost of the sweep.
    opts.forces = compute_force_ && ctx.exec.forces_requested;
    opts.write_energy = true;
    // THE in-plan entry: the hosting driver owns zeroing (ZeroForces @ -1000,
    // ZeroEnergy @ -999), so every write below is `+=` and a classical
    // potential co-bound in the same phase keeps its contribution. Overwriting
    // here is what made "electronic structure x molecular mechanics" silently
    // drop whichever source ran first.
    opts.accumulate = true;
    // The parent loop consumes this energy and gradient without looking at
    // converged(). Only a budget below the method's own cap asks for a
    // truncated solve.
    if (budget > 0)
        opts.max_iter = budget;
    opts.unconverged = budget > 0 && budget < max_iter_ ? Unconverged::accept : Unconverged::refuse;
    drive_scf_(f, nullptr, opts);
    return iterations_;
}

// ── XL-BOMD engagement: refuse a second guess owner, seat the propagators ────

template <typename D>
void MeanFieldMethod<D>::engage_xl_bomd_()
{
    if (!xl_bomd_)
    {
        // Turned off (or never on): drop any history so a later re-enable
        // starts a fresh trajectory instead of splicing across the gap.
        xl_alpha_.reset();
        xl_beta_.reset();
        return;
    }
    // Competing guess owners. ASPC extrapolates a polynomial through past
    // densities and CP propagates the coefficients, while XL propagates an
    // auxiliary density with its own equation of motion — each answers "what
    // is the density now", so running two means two answers. `GPWEvaluator`
    // refuses the same pairs.
    if (use_predictor_)
    {
        throw std::invalid_argument("MeanFieldMethod: xl_bomd and the ASPC density predictor are "
                                    "mutually exclusive (ASPC extrapolates past densities; XL-BOMD "
                                    "propagates an auxiliary density). Drop set_predictor(...) or "
                                    "XL-BOMD.");
    }
    if (cpmd_)
    {
        throw std::invalid_argument("MeanFieldMethod: xl_bomd and cpmd are mutually exclusive "
                                    "(Car-Parrinello propagates the orbital coefficients and never "
                                    "re-converges the SCF that XL-BOMD would guess for). Clear one.");
    }

    // Seat the propagators (the constructor is the Table-I lookup, so an
    // unsupported dissipation order throws here — before the first SCF —
    // rather than after the first converged solve). A changed `xl_bomd_k`
    // re-seats: the history belongs to one recursion, not two.
    const bool dual_channel = (spin_ == SpinType::Unrestricted) || (spin_ == SpinType::RestrictedOpen);
    if (!xl_alpha_ || xl_alpha_->order() != xl_bomd_k_)
    {
        xl_alpha_.emplace(xl_bomd_k_);
        if (dual_channel)
        {
            xl_beta_.emplace(xl_bomd_k_);
        }
        else
        {
            xl_beta_.reset();
        }
    }
}

// ── THE funnel ────────────────────────────────────────────────────────────────

template <typename D>
const SCFInitialGuess* MeanFieldMethod<D>::resolve_guess_(const SCFInitialGuess* guess, const DriveOpts& opts,
                                                          SCFInitialGuess& storage, bool& predicted) const
{
    //   1. the caller's explicit guess   — a caller who hands calc_energy() a density
    //      has a reason (a chosen SCF branch, a continuous finite-difference
    //      path), so no internal warm state may silently displace it;
    //   2. the XL-BOMD auxiliary density — a dynamical variable on the nuclear
    //      clock, available once its history is seeded;
    //   3. the ASPC extrapolation        — a polynomial through the recorded
    //      densities, available once its history is long enough;
    //   4. the previous run's converged density (plain warm start).
    //
    // A prediction that loses is also not *corrected*: `predicted` stays false,
    // so rung 1 takes the same plain full solve a cold method would take.
    // Rungs 2-3 belong to the nuclear clock (`apply_aspc`); rung 4 is shared
    // by line-search trials and committed solves (`warm_start`).
    predicted = false;
    if (guess)
        return guess;
    storage.has_alpha = true;
    storage.has_beta = true;

    // Restricted / GHF carry one channel (the factor-2 total, resp. spinor,
    // density); UHF/UKS/ROHF/ROKS carry α and β.
    if (opts.apply_aspc && xl_alpha_ && xl_alpha_->ready())
    {
        storage.P_alpha = xl_alpha_->aux();
        storage.P_beta = (xl_beta_ && xl_beta_->ready()) ? xl_beta_->aux() : xl_alpha_->aux();
        return &storage;
    }

    // Both channels are polled (predict has no side effect and the pair is
    // used or dropped together).
    if (opts.apply_aspc && use_predictor_ && aspc_alpha_ && aspc_beta_)
    {
        const bool have_alpha = aspc_alpha_->predict(storage.P_alpha);
        const bool have_beta = aspc_beta_->predict(storage.P_beta);
        if (have_alpha && have_beta)
        {
            predicted = true;
            return &storage;
        }
    }

    if (opts.warm_start && has_last_density_)
    {
        storage.P_alpha = last_P_alpha_;
        storage.P_beta = last_P_beta_;
        return &storage;
    }
    return nullptr;
}

template <typename D>
void MeanFieldMethod<D>::check_vv10_(const DriveOpts& opts) const
{
    if (opts.forces)
        refuse_with_vv10("analytic forces");
    if (opts.nested)
        refuse_with_vv10("a parent loop");
    if (solvent_eps_ > 0)
        refuse_with_vv10("a continuum solvent");
    if (dispersion_)
        refuse_with_vv10("the D4 correction, which would count the dispersion twice");
    if (exact_exchange_)
        refuse_with_vv10("set_exact_exchange");
    if (soscf_)
        refuse_with_vv10("set_soscf");
    if (mom_ != MomStyle::Off)
        refuse_with_vv10("a MOM reference");
}

template <typename D>
void MeanFieldMethod<D>::drive_scf_(Frame& frame, const SCFInitialGuess* guess, const DriveOpts& opts)
{
    // A failed/retried solve must not expose an accepted result.
    *has_result_sp_ = false;
    e_nlc_ = 0;
    if (vv10_)
        check_vv10_(opts);
    if (units::needs_conversion(frame, "electronic"))
    {
        units::evaluate_in(frame, "electronic", [&](Frame& native) {
            std::optional<Runtime::ScopedFrame> binding;
            if (opts.nested && host_runtime_)
                binding.emplace(*host_runtime_, native);
            drive_scf_(native, guess, opts);
        });
        return;
    }
    if (xc_type_ == xc::XCType::Custom && exact_exchange_.value_or(0.0) > 0)
        throw std::invalid_argument("Custom XC: exact-exchange overrides are unsupported");
    SCFInitialGuess density_guess;
    bool predicted = false;
    const SCFInitialGuess* effective_guess = resolve_guess_(guess, opts, density_guess, predicted);

    if (opts.apply_aspc && use_predictor_ && predicted)
    {
        // ASPC corrector: short SCF at loosened tol; fall back to full solve.
        DriveOpts copts = opts;
        copts.max_iter = corrector_steps_;
        copts.tol_override = corrector_tol_;
        copts.apply_aspc = false;
        // A missed corrector that will be solved again writes nothing: only
        // the full solve below contributes to the driver-owned accumulators.
        // Without the fallback the fixed corrector steps are the result.
        copts.unconverged = fallback_full_scf_ ? Unconverged::retry : Unconverged::accept;
        drive_scf_core_(frame, effective_guess, copts);
        if (!this->converged() && fallback_full_scf_)
        {
            DriveOpts full = opts;
            full.apply_aspc = false;
            drive_scf_core_(frame, effective_guess, full);
        }
    }
    else
    {
        DriveOpts core = opts;
        core.apply_aspc = false;
        drive_scf_core_(frame, effective_guess, core);
    }

    // Converged densities live on the plainly-named members; the restricted
    // alpha member carries the factor-2 total density (old result convention).
    const RealMatrix& P_alpha = P_alpha_;
    const RealMatrix& P_beta = restricted_ ? P_alpha_ : P_beta_;

    // XL-BOMD: exactly one auxiliary propagation per converged nested run —
    // the recursion is integrating the nuclear trajectory, so a standalone
    // single point (no nuclear step) must not enter it, and an unconverged
    // step has no density worth propagating (its residual would leak into
    // every later guess). Both cases match the GPW evaluator's treatment.
    if (opts.apply_aspc && opts.nested && xl_alpha_)
    {
        if (this->converged())
        {
            xl_alpha_->advance(P_alpha);
            if (xl_beta_)
                xl_beta_->advance(P_beta);
            ++xl_advances_;
        }
        else
        {
            xl_alpha_->reset();
            if (xl_beta_)
                xl_beta_->reset();
        }
    }

    if (opts.apply_aspc && this->converged() && use_predictor_ && aspc_alpha_ && aspc_beta_)
    {
        if (predicted)
        {
            xt::xtensor<double, 2> Pa_corr;
            xt::xtensor<double, 2> Pb_corr;
            aspc_alpha_->correct(P_alpha, density_guess.P_alpha, Pa_corr);
            aspc_beta_->correct(P_beta, density_guess.P_beta, Pb_corr);
            aspc_alpha_->record(Pa_corr);
            aspc_beta_->record(Pb_corr);
        }
        else
        {
            aspc_alpha_->record(P_alpha);
            aspc_beta_->record(P_beta);
        }
    }
    if (opts.warm_start && this->converged())
    {
        has_last_density_ = true;
        last_P_alpha_ = P_alpha;
        last_P_beta_ = P_beta;
    }
    // One publication after the FINAL attempt and every requested epilogue.
    // Read method-owned effective nuclei and the accepted loop density, also
    // used by the force projector. Never run an SCF or rebuild a determinant.
    if (this->converged())
    {
        if constexpr (std::is_same_v<D, RKS> || std::is_same_v<D, UKS>)
        {
            if (opts.write_energy || opts.forces)
            {
                const RealMatrix total = restricted_ ? P_alpha_ : RealMatrix(P_alpha_ + P_beta_);
                internal::ScfMoments{ints_atoms_, *ints_shells_sp_, total, *ints_c2s_sp_}.publish(frame);
            }
        }
        *has_result_sp_ = true;
    }
}

// @brief Rebuild private integral fields at the current geometry and resolve
// occupation — see the header for why OpenPositions and ghost/x2c guards stay
// with the caller. Fill still uses a transitional temporary storage type.
template <typename D>
void MeanFieldMethod<D>::materialize_eri_()
{
    if (ints_ERI_.size() == 0)
        ints_ERI_ = integral_view_().eri_working();
}

template <typename D>
const RealMatrix& MeanFieldMethod<D>::post_hf_fitted_pairs_() const
{
    return fock_stage_->hamiltonian_.fitted_pairs();
}

template <typename D>
const internal::ExactJK* MeanFieldMethod<D>::response_exchange_() const
{
    return fock_stage_ ? &fock_stage_->hamiltonian_.attenuated_engine() : nullptr;
}

template <typename D>
const internal::ExactJK* MeanFieldMethod<D>::post_hf_coulomb_cache_() const
{
    if constexpr (std::is_same_v<D, RHF> || std::is_same_v<D, UHF> || std::is_same_v<D, ROHF> || std::is_same_v<D, RKS>)
    {
        if (ri_ == RI::None && coulomb_ == Coulomb::Direct && fock_stage_ && ints_ERI_.size() == 0)
        {
            const auto& engine = fock_stage_->hamiltonian_.coulomb_engine();
            if (engine.cached())
                return &engine;
        }
    }
    return nullptr;
}

template <typename D>
internal::IntegralView MeanFieldMethod<D>::rebuild_integrals_(const Frame& frame, bool compute_pvp)
{
    // Fill into a temporary, then move into method-owned **fields** (no bag kept).
    internal::IntegralWorkspace fill{frame, basis_,       charge_,     false,
                                     ecp_,  ghost_atoms_, compute_pvp, std::is_same_v<D, UHF>};
    if constexpr (std::is_same_v<D, RHF>)
    {
        if (static_cast<const D*>(this)->periodic())
        {
            if (!frame.box.is_orthorhombic())
                throw std::invalid_argument("a periodic RHF needs an orthorhombic Frame.box");
            if (fill.spherical())
            {
                throw std::invalid_argument("a periodic RHF takes Cartesian bases only (e.g. "
                                            "BasisSet::STO3G)");
            }
            const double L[3] = {
                units::convert(frame.box.length(0), units::Length::Angstrom, units::Length::Bohr),
                units::convert(frame.box.length(1), units::Length::Angstrom, units::Length::Bohr),
                units::convert(frame.box.length(2), units::Length::Angstrom, units::Length::Bohr),
            };
            const auto spec = internal::lattice_spec(L, internal::shell_pair_rcut(fill.shells));
            if (spec.has_extra())
            {
                const auto blocks = blocks_from_shells(fill.shells);
                const auto n = static_cast<std::size_t>(fill.n_basis);
                fill.ERI = xt::zeros<double>({n, n, n, n});
                internal::fill_eri_lattice(blocks, spec, fill.ERI);
                internal::apply_gamma_images(fill, spec);
            }
        }
    }
    ints_S_ = std::move(fill.S);
    ints_T_ = std::move(fill.T);
    ints_V_ = std::move(fill.V);
    ints_Hcore_ = std::move(fill.Hcore);
    ints_W_ = std::move(fill.W);
    ints_ERI_ = std::move(fill.ERI);
    ints_V_nuc_ = fill.V_nuc;
    ints_n_basis_ = fill.n_basis;
    ints_n_basis_cart_ = fill.n_basis_cart;
    ints_n_electrons_ = fill.n_electrons;
    ints_ecp_ = std::move(fill.ecp);
    ints_has_ecp_ = fill.has_ecp;
    ints_ecp_centers_ = std::move(fill.ecp_centers);
    ints_embed_charges_.clear();
    ints_embed_self_energy_ = true;
    ints_external_field_ = {{0.0, 0.0, 0.0}};
    ints_solvent_eps_ = 0.0;
    ints_solvent_radii_scale_ = fill.solvent_radii_scale;
    ints_solvent_x_ = fill.solvent_x;
    ints_solvent_model_ = fill.solvent_model;
    ints_atoms_ = std::move(fill.atoms);
    ints_shell_data_ = std::move(fill.shell_data);
    ints_shell_atom_ = std::move(fill.shell_atom);
    *ints_shells_sp_ = std::move(fill.shells);
    for (std::size_t i = 0; i < ints_shells_sp_->size(); ++i)
    {
        auto& sh = (*ints_shells_sp_)[i];
        const int np = sh.n_prim;
        sh.alpha = ints_shell_data_[i].data();
        sh.coeff = ints_shell_data_[i].data() + np;
    }
    *ints_c2s_sp_ = std::move(fill.c2s);
    resolve_occupation(ints_n_electrons_);
    return integral_view_();
}

template <typename D>
bool MeanFieldMethod<D>::prepare_projection_(const Frame& frame)
{
    // UHF::initial_density owns a fresh method. A supported MINAO
    // projection consumes only S and the normalized target shells. Keep
    // the full rebuild for Hcore fallback and environment validation.
    if constexpr (std::is_same_v<D, UHF>)
    {
        if (init_guess_ == InitGuess::MINAO && !x2c_ && ecp_.empty() && internal::default_orbital_ecp(basis_).empty() &&
            point_charges_.empty() && external_field_ == std::array<double, 3>{} &&
            angular_convention(basis_) == basis_data::AngularConvention::Cartesian)
        {
            AtomList atoms{frame, charge_, ghost_atoms_};
            ShellList shells{atoms, basis_, /*normalize_sto3g=*/true};
            ints_atoms_ = std::move(atoms.atoms);
            if (minao_supported(integral_view_()))
            {
                ints_S_ = internal::IntegralWorkspace::overlap(shells);
                ints_n_basis_ = shells.n_basis;
                ints_n_electrons_ = atoms.n_electrons;
                ints_shell_data_ = std::move(shells.shell_storage);
                *ints_shells_sp_ = std::move(shells.shells);
                ints_shell_atom_ = std::move(shells.atom_of);
                resolve_occupation(ints_n_electrons_);
                return true;
            }
        }
    }
    return false;
}

template <typename D>
void MeanFieldMethod<D>::refuse_unsupported_(const internal::IntegralView& ints) const
{
    // SOSCF is HF-only in this link: the CIAH Hessian products carry no XC
    // second-order kernel, so a Kohn-Sham run would silently Newton-step the
    // wrong surface. Refuse — no fallback.
    if (soscf_ && !is_hf_)
    {
        throw std::invalid_argument("MeanFieldMethod::calc_energy: soscf is supported for HF "
                                    "(RHF/UHF) "
                                    "only — the Kohn-Sham orbital Hessian needs the XC second-order "
                                    "kernel, which this SOSCF link does not include. Disable soscf "
                                    "or run RHF/UHF.");
    }

    // GHF-unsupported knobs — explicit refusal instead of a silently wrong
    // Restricted/Unrestricted branch (no fallback). Analytic forces are
    // supported (spinor W + unsymmetrized four-block exchange); see
    // ScfGradient and accumulate_two_electron_gradient.
    if (spin_ == SpinType::Generalized)
    {
        if (soscf_)
        {
            throw std::invalid_argument("MeanFieldMethod::calc_energy: soscf is not supported for "
                                        "GHF "
                                        "— the CIAH orbital Hessian has no spinor rotation blocks. "
                                        "Disable soscf.");
        }
        if (std::abs(level_shift_) > internal::kLevelShiftSkipThreshold)
        {
            throw std::invalid_argument("MeanFieldMethod::calc_energy: level_shift is not supported "
                                        "for GHF "
                                        "— the restricted shift projector 0.5*P is not the spinor "
                                        "occupied projector. Use set_level_shift(0).");
        }
        if (mixer_ != MixerKind::CDIIS)
        {
            throw std::invalid_argument("MeanFieldMethod::calc_energy: EDIIS/ADIIS mixers are not "
                                        "validated "
                                        "for the GHF spinor loop — use MixerKind::CDIIS.");
        }
        if (use_predictor_)
        {
            throw std::invalid_argument("MeanFieldMethod::calc_energy: the "
                                        "ASPC density predictor is not "
                                        "supported for GHF in this link.");
        }
        if (init_guess_ != InitGuess::Hcore)
        {
            throw std::invalid_argument("MeanFieldMethod::calc_energy: GHF supports InitGuess::Hcore "
                                        "only — "
                                        "the MINAO/Hueckel/SAP guesses are spin-balanced, which "
                                        "makes the collinearity-breaking spin rotation a no-op "
                                        "(silent UHF-saddle trap). Keep the GHF default.");
        }
    }

    // ROHF-unsupported knobs — explicit refusal instead of a silently wrong
    // Restricted/Unrestricted branch (no fallback).
    const bool rohf = (spin_ == SpinType::RestrictedOpen);
    if (rohf)
    {
        if (soscf_)
        {
            throw std::invalid_argument("MeanFieldMethod::calc_energy: soscf is not supported for "
                                        "ROHF "
                                        "— the CIAH orbital Hessian does not include the Roothaan "
                                        "coupling terms. Disable soscf.");
        }
        if (std::abs(level_shift_) > internal::kLevelShiftSkipThreshold)
        {
            throw std::invalid_argument("MeanFieldMethod::calc_energy: level_shift is not supported "
                                        "for ROHF "
                                        "— the restricted shift projector 0.5*P_tot is not the "
                                        "open-shell occupied projector. Use set_level_shift(0).");
        }
    }
    if (mom_ != MomStyle::Off)
    {
        if (spin_ == SpinType::Generalized || rohf)
        {
            throw std::invalid_argument("MeanFieldMethod::calc_energy: mom != Off is not supported for "
                                        "ROHF/"
                                        "GHF in this link — use RHF/UHF/RKS/UKS with set_mom "
                                        "or UHF::delta_scf");
        }
        if (static_cast<int>(mom_ref_C_alpha_.shape()[1]) != n_alpha_ ||
            (!restricted_ && static_cast<int>(mom_ref_C_beta_.shape()[1]) != n_beta_))
        {
            throw std::invalid_argument("MeanFieldMethod::calc_energy: MOM reference occupation count "
                                        "does "
                                        "not match n_alpha/n_beta (got C_ref_a cols=" +
                                        std::to_string(mom_ref_C_alpha_.shape()[1]) +
                                        ", n_alpha=" + std::to_string(n_alpha_) + ")");
        }
        if (static_cast<int>(mom_ref_C_alpha_.shape()[0]) != ints.n_basis)
        {
            throw std::invalid_argument("MeanFieldMethod::calc_energy: MOM reference AO dimension " +
                                        std::to_string(mom_ref_C_alpha_.shape()[0]) + " != n_basis " +
                                        std::to_string(ints.n_basis));
        }
    }
    const int n_alpha = n_alpha_;
    const int n_beta = n_beta_;

    // Occupation validity guard (no-fallback discipline).
    if (n_alpha < 0 || n_beta < 0 || n_alpha + n_beta != ints.n_electrons || (restricted_ && n_alpha != n_beta))
    {
        throw std::invalid_argument("MeanFieldMethod::calc_energy: inconsistent occupation "
                                    "configuration "
                                    "(n_electrons=" +
                                    std::to_string(ints.n_electrons) + ", n_alpha=" + std::to_string(n_alpha) +
                                    ", n_beta=" + std::to_string(n_beta) +
                                    "): requires n_alpha >= 0, n_beta >= 0, n_alpha + n_beta == "
                                    "n_electrons, and n_alpha == n_beta when Restricted. Check the "
                                    "molecular charge / spin multiplicity.");
    }
}

template <typename D>
void MeanFieldMethod<D>::apply_environment_(const internal::IntegralView& ints)
{
    const bool field_active =
        std::abs(external_field_[0]) > 0.0 || std::abs(external_field_[1]) > 0.0 || std::abs(external_field_[2]) > 0.0;

    // Apply environment to the n-dimensional Hcore / classical energy
    // *before* any GHF spinor embed so both spin blocks share the same
    // one-electron environment (Frame-pure: env is never parked on Frame).
    RealMatrix H = ints.Hcore;
    double v_nuc = ints.V_nuc;
    if (!point_charges_.empty())
    {
        const internal::PointChargeEmbedding emb(point_charges_);
        RealMatrix Venv = emb.core_matrix(ints.shells);
        if (ints.spherical())
        {
            const auto ct = xt::transpose(ints.c2s);
            Venv = xt::linalg::dot(ct, xt::linalg::dot(Venv, ints.c2s));
        }
        H += Venv;
        v_nuc += emb.nuclear_energy(ints.atoms);
        if (embed_self_energy_)
            v_nuc += emb.self_energy();
        // Retain charges + self-energy gate for the analytic gradient.
        ints_embed_charges_ = point_charges_;
        ints_embed_self_energy_ = embed_self_energy_;
    }
    if (field_active)
    {
        const internal::ExternalField field(external_field_, ints.atoms);
        RealMatrix Vf = field.core_matrix(ints.shells);
        if (ints.spherical())
        {
            const auto ct = xt::transpose(ints.c2s);
            Vf = xt::linalg::dot(ct, xt::linalg::dot(Vf, ints.c2s));
        }
        H += Vf;
        v_nuc += field.nuclear_energy(ints.atoms);
        // Retain the field on the pack so the analytic gradient can rebuild
        // dV_field/dR + the nuclear field-energy derivative.
        ints_external_field_ = external_field_;
    }

    // Publish the environment-augmented Hcore back onto the private pack so
    // FockStage / HamiltonianBuilder (which read `integrals.Hcore`, not the
    // method member) build F = H_env + G. Energy uses Hcore_ + v_nuc_ below;
    // if only the member were updated, ½Tr[(H_env+F_vac)P] would undercount
    // the field/embedding by exactly ½.
    ints_Hcore_ = H;
    ints_V_nuc_ = v_nuc;
}

template <typename D>
void MeanFieldMethod<D>::prepare_solvent_(const internal::IntegralView& ints)
{
    // C-PCM: private reaction-field workspace. Rebuilt every run (geometry
    // may have moved). solvent_eps_ == 0 keeps pcm_ null so FockStage is a
    // pure vacuum path. FockStage captures pcm_.get() at wire time, so any
    // rebuild of pcm_ (or a toggle on/off) must re-wire the stages.
    const bool solvent_active = solvent_eps_ > 0.0;
    e_solvent_ = 0;
    e_pcm_fock_half_ = 0;
    const bool had_pcm = (pcm_ != nullptr);
    if (solvent_active)
    {
        if (spin_ == SpinType::Generalized)
        {
            throw std::invalid_argument("MeanFieldMethod::calc_energy: solvent_eps_ > 0 is not "
                                        "supported for "
                                        "GHF in this link — clear solvent_eps_ or use "
                                        "RHF/UHF/RKS/UKS.");
        }
        pcm_ = std::make_unique<internal::Pcm>(ints.atoms, solvent_eps_, solvent_radii_scale_, solvent_x_,
                                               /*lebedev_n=*/302, solvent_model_);
        if (ints.spherical())
        {
            pcm_->prepare(ints.shells, ints.c2s);
        }
        else
        {
            pcm_->prepare(ints.shells);
        }
        // Retain solvent parameters so ScfGradient can rebuild the cavity at
        // displaced geometries for ∂ΔG_el/∂R at fixed density.
        ints_solvent_eps_ = solvent_eps_;
        ints_solvent_radii_scale_ = solvent_radii_scale_;
        ints_solvent_x_ = solvent_x_;
        ints_solvent_model_ = solvent_model_;
    }
    else
    {
        pcm_.reset();
        ints_solvent_eps_ = 0.0;
        ints_solvent_radii_scale_ = solvent_radii_scale_;
        ints_solvent_x_ = solvent_x_;
        ints_solvent_model_ = solvent_model_;
    }
    // Rebind whenever the solvent workspace is present (pointer always new)
    // or when it was dropped after a previous solvent run.
    if (driver_built_ && (solvent_active || had_pcm))
        reset_built_driver_();
}

template <typename D>
RealMatrix MeanFieldMethod<D>::orthogonalizer_(const RealMatrix& S, int* dropped) const
{
    if (!(lindep_threshold_ > 0))
        return linalg::build_orthogonalization_matrix(S);
    linalg::CanonicalOrth ortho(S, lindep_threshold_);
    if (dropped)
        *dropped = ortho.n_dropped;
    return (ortho.n_dropped > 0) ? std::move(ortho.X) : std::move(ortho.lowdin);
}

template <typename D>
std::pair<RealVector, RealMatrix> MeanFieldMethod<D>::diagonalize_(const RealMatrix& F) const
{
    const internal::EigenSolver eigen;
    return (n_dropped_ > 0) ? eigen.step_orthogonal(F, X_) : eigen.step(F, S_);
}

template <typename D>
void MeanFieldMethod<D>::seed_spinor_density_(const internal::IntegralView& ints, const SCFInitialGuess* guess)
{
    // GHF initial guess: the noncollinear-magnetism standard "charge
    // density + per-site moment directions" construction (the shape of
    // a plane-wave code's MAGMOM/SAXIS guess). The spin-scalar charge
    // half of an n-dimensional aufbau reference is embedded unrotated
    // (½P_c⊗1₂ — rotating charge would leak spurious spin-off-diagonal
    // weight), and each AO μ is decorated with a full-strength local
    // moment of magnitude d_μ = clamp(P_c(μ,μ), 0, 2−P_c(μ,μ)) pointing
    // along (sin θ_μ, 0, cos θ_μ) in the real-algebra x-z spin plane,
    // θ_μ = guess_spin_rotation·μ. θ = 0 keeps the guess collinear —
    // DIIS then converges onto a collinear UHF stationary point (a
    // saddle on spin-frustrated systems); this trap is test-pinned.
    const int n = ints.n_basis;
    const int N = n_alpha_; // resolve_occupation put the total N here
    const int n_a = (N + 1) / 2;
    const int n_b = N / 2;
    const bool valid_spinor_guess = (guess != nullptr) && guess->has_alpha && guess->P_alpha.dimension() == 2 &&
                                    static_cast<int>(guess->P_alpha.shape()[0]) == 2 * n &&
                                    static_cast<int>(guess->P_alpha.shape()[1]) == 2 * n;
    RealMatrix P0;
    if (valid_spinor_guess)
    {
        P0 = 0.5 * (guess->P_alpha + xt::transpose(guess->P_alpha));
    }
    else
    {
        // n-dim aufbau charge density (own n-dim orthogonalization —
        // the member X_ is spinor).
        const RealMatrix Xn = orthogonalizer_(ints.S, nullptr);
        auto [eig_n, C_n] = internal::EigenSolver{}.step_orthogonal(ints_Hcore_, Xn);
        (void)eig_n;
        const internal::DensityBuilder density;
        const RealMatrix P_c = density.step(C_n, n_a, n) + density.step(C_n, n_b, n);
        P0 = xt::zeros<double>({2 * n, 2 * n});
        xt::view(P0, xt::range(0, n), xt::range(0, n)) = 0.5 * P_c;
        xt::view(P0, xt::range(n, 2 * n), xt::range(n, 2 * n)) = 0.5 * P_c;

        double theta = 0.0;
        if constexpr (std::is_same_v<D, GHF>)
            theta = static_cast<D*>(this)->guess_spin_rotation();
        for (int mu = 0; mu < n; ++mu)
        {
            const double d = std::min(std::max(P_c(mu, mu), 0.0), 2.0 - P_c(mu, mu));
            const double th = theta * mu;
            const double mz = 0.5 * d * std::cos(th);
            const double mx = 0.5 * d * std::sin(th);
            P0(mu, mu) += mz;
            P0(n + mu, n + mu) -= mz;
            P0(mu, n + mu) += mx;
            P0(n + mu, mu) += mx;
        }
    }
    P_alpha_ = std::move(P0);
    P_beta_ = P_alpha_;
    // Placeholders only: the diagonalize stage overwrites C/ε before the
    // density stage ever reads them (fock → mix → diagonalize → density).
    C_alpha_ = xt::zeros<double>({2 * n, 2 * n});
    C_beta_ = C_alpha_;
    eig_alpha_ = xt::zeros<double>({2 * n});
    eig_beta_ = eig_alpha_;
}

template <typename D>
void MeanFieldMethod<D>::seed_density_(const internal::IntegralView& ints, const SCFInitialGuess* guess, bool seed_only)
{
    const int n = ints.n_basis;
    const int n_alpha = n_alpha_;
    const int n_beta = n_beta_;
    const internal::DensityBuilder density;
    RealMatrix P_alpha;
    RealMatrix P_beta;
    const bool valid_guess_alpha = (guess != nullptr) && guess->has_alpha && guess->P_alpha.dimension() == 2 &&
                                   static_cast<int>(guess->P_alpha.shape()[0]) == n &&
                                   static_cast<int>(guess->P_alpha.shape()[1]) == n;
    const bool valid_guess_beta = (guess != nullptr) && guess->has_beta && guess->P_beta.dimension() == 2 &&
                                  static_cast<int>(guess->P_beta.shape()[0]) == n &&
                                  static_cast<int>(guess->P_beta.shape()[1]) == n;
    const bool request_minao = init_guess_ == InitGuess::MINAO && !valid_guess_alpha;
    int missing_z = 0;
    const bool want_minao =
        request_minao && minao_supported(ints, &missing_z, (!is_hf_ || std::is_same_v<D, UHF>) && n_dropped_ == 0);
    RealMatrix P_minao;
    if (want_minao)
    {
        P_minao = build_minao_density(ints);
    }
    else if (missing_z)
    {
        ATV_WARN("MINAO unavailable for Z={}, using Hcore", missing_z);
    }

    // A projected density needs no Hcore orbitals for inspection.
    // The SCF loop still initializes its orbital buffers as before.
    RealVector eig0;
    RealMatrix C0;
    if (!seed_only || !want_minao)
        std::tie(eig0, C0) = diagonalize_(Hcore_);

    // Hückel / SAP: diagonalize a guess Fock instead of Hcore, then flow
    // through the same orbital-based density branches below (open shell
    // keeps the existing split + HOMO-LUMO mixing rule — both guesses are
    // spin-symmetric; see the guess headers for the averaging limitation).
    const bool want_hueckel = (init_guess_ == InitGuess::Hueckel) && !valid_guess_alpha;
    const bool want_sap = (init_guess_ == InitGuess::SAP) && !valid_guess_alpha;
    if ((want_hueckel || want_sap) && ints.has_ecp)
    {
        throw std::runtime_error("MeanFieldMethod::calc_energy: the Hueckel/SAP initial guesses "
                                 "are not "
                                 "available with an ECP (the pack stores valence-reduced Z, so "
                                 "the atomic tables would resolve the wrong element). Use "
                                 "InitGuess::MINAO or InitGuess::Hcore.");
    }
    if (want_hueckel)
    {
        internal::HueckelGuess hueckel(ints.shells, ints.S, ints.atoms);
        std::tie(eig0, C0) = diagonalize_(hueckel.F);
    }
    else if (want_sap)
    {
        const MolecularGrid sap_grid(ints.atoms.data(), static_cast<int>(ints.atoms.size()), grid_level_, n_radial_,
                                     n_angular_);
        internal::SapGuess sap(ints.shells, ints.T, ints.atoms, sap_grid, ints.c2s);
        std::tie(eig0, C0) = diagonalize_(sap.F);
    }

    if (restricted_ && valid_guess_alpha)
    {
        P_alpha = 0.5 * (guess->P_alpha + xt::transpose(guess->P_alpha));
        P_beta = P_alpha;
    }
    else if (!restricted_ && valid_guess_alpha && valid_guess_beta)
    {
        P_alpha = 0.5 * (guess->P_alpha + xt::transpose(guess->P_alpha));
        P_beta = 0.5 * (guess->P_beta + xt::transpose(guess->P_beta));
    }
    else if (want_minao && restricted_)
    {
        P_alpha = P_minao;
        P_beta = P_alpha;
    }
    else if (want_minao)
    {
        // The guess does not break the spin symmetry.
        P_alpha = 0.5 * P_minao;
        P_beta = 0.5 * P_minao;
    }
    else if (restricted_)
    {
        P_alpha = density.step(C0, n_alpha, n, static_cast<double>(2));
        P_beta = P_alpha;
    }
    else
    {
        RealMatrix C_alpha_init = C0;
        // See the MINAO branch: ROHF skips the UHF symmetry-breaking guess.
        // Different spin occupations already give a polarized Hcore
        // density. Preserve Aufbau orbitals also for a MINAO request
        // that reached this branch because the pack was unsupported.
        const bool polarized_hcore = is_hf_ && n_alpha != n_beta && (init_guess_ == InitGuess::Hcore || request_minao);
        const bool skip_mixing = (!is_hf_ && n_alpha == n_beta) || spin_ == SpinType::RestrictedOpen || polarized_hcore;
        if (n_alpha > 0 && n_beta > 0 && !skip_mixing)
            apply_homo_lumo_mixing(C_alpha_init, n_alpha, n);
        P_alpha = density.step(C_alpha_init, n_alpha, n);
        P_beta = density.step(C0, n_beta, n);
    }

    // A spin channel with no occupied orbitals has zero physical density,
    // including at the first Fock build from MINAO or a caller guess.
    if (!restricted_ && n_alpha == 0)
        P_alpha.fill(0.0);
    if (!restricted_ && n_beta == 0)
        P_beta.fill(0.0);
    P_alpha_ = std::move(P_alpha);
    P_beta_ = std::move(P_beta);
    C_alpha_ = C0;
    C_beta_ = C0;
    eig_alpha_ = eig0;
    eig_beta_ = eig0;
}

template <typename D>
int MeanFieldMethod<D>::run_loop_(Frame& frame, cpu::Runtime* host, int budget)
{
    const auto saved_window = frame.resolution_window();
    // Nested: the stage plan runs on the parent Runtime (an electronic,
    // non-physical plan borrows its services without touching geometry).
    // Standalone: this method is the root loop and owns its backend.
    cpu::Context* host_ctx = nullptr;
    LoopServices parent_loop{};
    if (host)
    {
        // Stages cache geometry-dependent state in build(), so the plan is
        // built for this solve and released after it — the same per-solve
        // lifecycle a standalone run gets from setup_pass/teardown_pass.
        host->build_plan(this->plan());
        host_registered_ = true;
        host_ctx = &host->context();
        parent_loop = host_ctx->loop;
        host_ctx->loop.status = &this->mutable_outer_status();
        host_ctx->loop.metrics = &this->metrics_;
        this->metrics_ = ConvergenceMetrics{};
    }
    else
    {
        setup_pass(frame);
    }
    const ATV::detail::ScopeExit restore_loop([host_ctx, parent_loop] {
        if (host_ctx)
            host_ctx->loop = parent_loop;
    });
    const ATV::detail::ScopeExit release_host_plan([this] { release_host_plan_(); });

    const auto loop_start = LogClock::now();
    int executed = 0;
    for (iter_ = 0; iter_ < budget; ++iter_)
    {
        // diis_active is (diis_->size() >= 2) AFTER the MixStage's step this
        // iteration. DIISMixer::step pushes one
        // pair then trims to max_vectors, so size == min(pushes, max_vectors).
        if (iter_ >= diis_start_ && diis_history_ > 0)
        {
            diis_pairs_ = std::min(diis_pairs_ + 1, diis_history_);
            diis_active_ = (diis_pairs_ >= 2);
        }
        else
        {
            diis_active_ = false;
        }

        mutable_outer_status().reset();
        ++executed;
        if (host)
        {
            host->step_plan(this->plan(), iter_);
            if (this->poll_criteria_(iter_, frame, *host_ctx) != ATV::Verdict::Continue)
                break;
        }
        else
        {
            step_once(iter_);
            if (poll_criteria_(iter_) != ATV::Verdict::Continue)
                break;
        }
    }

    ATV_INFO("[scf] iterations={} loop_ms={:.3f} level_shift_ha={}", executed, elapsed_ms(loop_start), level_shift_);
    if (!host)
    {
        teardown_pass();
    }
    else
    {
        release_host_plan_();
    }
    frame.restore_resolution_window(saved_window);
    return executed;
}

template <typename D>
bool MeanFieldMethod<D>::level_shift_active_() const
{
    return std::abs(level_shift_) > internal::kLevelShiftSkipThreshold;
}

template <typename D>
void MeanFieldMethod<D>::canonicalize_converged_(const internal::IntegralView& ints)
{
    // KS retains the unmodified physical Fock. HF level shifts
    // and the SOSCF finish use the existing unshifted canonicalization below.
    if (!is_hf_ && spin_ != SpinType::RestrictedOpen && mom_ == MomStyle::Off)
    {
        // KS energy convergence does not constrain the eigenvalues of a DIIS
        // extrapolate. Publish the physical operator already built by this
        // solve, retaining the accepted occupied projector for Pulay forces.
        internal::semicanonicalize(fock_stage_->physical_alpha_, C_alpha_, eig_alpha_, n_alpha_);
        if (restricted_)
        {
            C_beta_ = C_alpha_;
            eig_beta_ = eig_alpha_;
        }
        else
        {
            internal::semicanonicalize(fock_stage_->physical_beta_, C_beta_, eig_beta_, n_beta_);
        }
    }
    else if (level_shift_active_() || soscf_active_)
    {
        internal::HamiltonianBuilder deshift;
        // Same ri/aux as the loop's Fock build: the de-shifted orbital
        // energies must diagonalize the SAME (possibly fitted) Fock the
        // SCF converged, or ε would carry the fit error as an artifact.
        deshift.prepare(ints, is_hf_, xc_type_, exact_exchange_.value_or(-1.0), grid_level_, n_radial_, n_angular_,
                        /*fixed_grid=*/nullptr, ri_, aux_basis_, coulomb_, cfmm_order_, cfmm_threshold_, max_memory_mb_,
                        mpi_, vv10_);
        internal::FockResult fock = deshift.step(ints, restricted_, P_alpha_, P_beta_, xc_functional_.get());
        std::tie(eig_alpha_, C_alpha_) = diagonalize_(fock.F_alpha);
        if (restricted_)
        {
            eig_beta_ = eig_alpha_;
            C_beta_ = C_alpha_;
        }
        else
        {
            std::tie(eig_beta_, C_beta_) = diagonalize_(fock.F_beta);
        }
        // Deshifting changes the orbital order. Select again in that basis.
        if (mom_ != MomStyle::Off)
        {
            density_stage_->select_(C_alpha_, mom_ref_C_alpha_, n_alpha_, density_stage_->alpha_);
            if (!restricted_)
                density_stage_->select_(C_beta_, mom_ref_C_beta_, n_beta_, density_stage_->beta_);
        }
    }
}

template <typename D>
void MeanFieldMethod<D>::publish_determinant_()
{
    // Publish the wavefunction: assign into the stable shared slot (the
    // handle-before-run contract). Preserve the density stage's MO indices.
    const int n_mo = static_cast<int>(C_alpha_.shape()[1]);
    const bool locked = mom_ != MomStyle::Off;
    auto occupations = [&](int count, const auto& selected) -> RealVector {
        if (locked)
            return selected.mask;
        RealVector f = xt::zeros<double>({n_mo});
        for (int i = 0; i < count && i < n_mo; ++i)
            f(i) = 1.0;
        return f;
    };
    const auto& alpha = density_stage_->alpha_;
    const auto& beta = density_stage_->beta_;
    const RealVector f_alpha = occupations(n_alpha_, alpha);
    if (spin_ == SpinType::Generalized)
    {
        // Spinor determinant: one channel, N electrons aufbau over the 2n
        // spinors (n_alpha_ carries the total N for the generalized form).
        *det_sp_ = SlaterDeterminant(SlaterDeterminant::Generalized{}, C_alpha_, eig_alpha_, f_alpha, n_alpha_);
    }
    else if (restricted_)
    {
        *det_sp_ = SlaterDeterminant(C_alpha_, eig_alpha_, f_alpha, n_alpha_);
    }
    else
    {
        const RealVector f_beta = occupations(n_beta_, beta);
        *det_sp_ = SlaterDeterminant(C_alpha_, eig_alpha_, f_alpha, n_alpha_, C_beta_, eig_beta_, f_beta, n_beta_);
        det_sp_->set_spin_contamination(compute_spin_contamination(
            locked ? alpha.occupied : C_alpha_, locked ? beta.occupied : C_beta_, S_, n_alpha_, n_beta_));
    }
}

template <typename D>
void MeanFieldMethod<D>::compute_gradient_(const Frame& frame, bool did_converge)
{
    if (ri_ != RI::None)
    {
        throw std::runtime_error("MeanFieldMethod: analytic forces are not wired for RI "
                                 "(density fitting) — the gradient of the fitted energy "
                                 "needs the 2-/3-center derivative integrals (a later "
                                 "link). Use set_density_fitting(RI::None) for forces.");
    }
    // The D4 flag carries into the gradient: `e_total_` above
    // already includes E_disp, so the force must include −∂E_disp/∂R.
    internal::ScfGradient gradient{method_,   spin_,      xc_type_,    grid_level_,
                                   n_radial_, n_angular_, dispersion_, xc_functional_.get()};
    // Fresh view after env (embed/field/solvent) was written onto storage —
    // IntegralView scalars (V_nuc, embed_self_energy, …) are by value and
    // the prologue view is stale for those; refs alone are not enough.
    // DIIS can change orbital energies even at a stationary projector.
    // Contract the physical Fock in the accepted occupied space for the
    // Pulay weight. Shifted and SOSCF finishes already rediagonalize.
    bool molecular_aufbau_rhf = false;
    if constexpr (std::is_same_v<D, RHF>)
        molecular_aufbau_rhf = did_converge && mom_ == MomStyle::Off && !static_cast<const D*>(this)->periodic();
    if (molecular_aufbau_rhf && !level_shift_active_() && !soscf_active_)
    {
        const RealMatrix occupied = xt::view(C_alpha_, xt::all(), xt::range(0, n_alpha_));
        last_grad_ = gradient.compute_at_density(frame, integral_view_(), occupied, fock_stage_->physical_alpha_, {},
                                                 {}, e_total_);
    }
    else
    {
        last_grad_ = gradient.compute(frame, integral_view_(), *det_sp_, e_total_);
    }
    if constexpr (std::is_same_v<D, RHF>)
    {
        if (molecular_aufbau_rhf && external_field_ == std::array<double, 3>{} && point_charges_.empty() &&
            ghost_atoms_.empty() && solvent_eps_ == 0)
        {
            for (int d = 0; d < 3; ++d)
            {
                ATV::scf::internal::project_rhf_reflection(
                    static_cast<int>(ints_atoms_.size()), d, [&](int i) { return ints_atoms_[i].pos; },
                    [&](int i) { return ints_atoms_[i].Z; }, [&](int i) -> double& { return last_grad_.forces(i, d); });
            }
        }
    }
    // Republish embedding-site forces for the public accessor.
    embed_site_forces_.clear();
    if (last_grad_.embedding_forces.size() > 0)
    {
        const int nc = static_cast<int>(last_grad_.embedding_forces.shape(0));
        embed_site_forces_.resize(static_cast<std::size_t>(nc));
        for (int c = 0; c < nc; ++c)
        {
            embed_site_forces_[static_cast<std::size_t>(c)] = {last_grad_.embedding_forces(c, 0),
                                                               last_grad_.embedding_forces(c, 1),
                                                               last_grad_.embedding_forces(c, 2)};
        }
    }
}

template <typename D>
void MeanFieldMethod<D>::publish_forces_(Frame& frame, bool accumulate) const
{
    const int natm = frame.nlocal();
    AccReal* __restrict fx = frame.span(kAtom_fx);
    AccReal* __restrict fy = frame.span(kAtom_fy);
    AccReal* __restrict fz = frame.span(kAtom_fz);
    // `accumulate` (the in-plan entry) vs overwrite (the standalone
    // entries) — see DriveOpts::accumulate. `kEnergyElectronic` carries
    // this method's own share and is written with the SAME operator as
    // `kEnergy`, so the per-term key never drifts from the total.
    if (accumulate)
    {
        for (int A = 0; A < natm; ++A)
        {
            fx[A] += last_grad_.forces(A, 0);
            fy[A] += last_grad_.forces(A, 1);
            fz[A] += last_grad_.forces(A, 2);
        }
        frame.meta.get(kEnergy) += last_grad_.energy;
        frame.meta.get(kEnergyElectronic) += last_grad_.energy;
    }
    else
    {
        for (int A = 0; A < natm; ++A)
        {
            fx[A] = last_grad_.forces(A, 0);
            fy[A] = last_grad_.forces(A, 1);
            fz[A] = last_grad_.forces(A, 2);
        }
        frame.meta.get(kEnergy) = last_grad_.energy;
        frame.meta.get(kEnergyElectronic) = last_grad_.energy;
    }
}

template <typename D>
void MeanFieldMethod<D>::drive_scf_core_(Frame& frame, const SCFInitialGuess* guess, const DriveOpts& opts)
{
    if (requested_threads_ > 0)
        omp_set_num_threads(requested_threads_);
    // ── Prologue: per-run assembly ────────────────────────────────────────────
    const cpu::internal::OpenPositions open(frame);

    restricted_ = (spin_ == SpinType::Restricted);
    is_hf_ = (method_ == MeanFieldType::HF);
    if (mpi_ && (!is_hf_ || ri_ != RI::None || coulomb_ != Coulomb::Direct || soscf_))
        throw std::invalid_argument("mpi=true currently requires exact HF without SOSCF or RI/CFMM");
    const bool restricted = restricted_;
    const bool is_hf = is_hf_;

    // Ghost atoms are HF-only in this link: KS grids key atomic radii off Z,
    // and a ghost Z=0 would silently pick the wrong radius. Refuse — no
    // fallback (counterpoise for KS is a follow-up chain link).
    if (!ghost_atoms_.empty() && !is_hf)
    {
        throw std::invalid_argument("MeanFieldMethod::calc_energy: ghost_atoms is non-empty but the "
                                    "method is "
                                    "Kohn-Sham (RKS/UKS) — ghost / counterpoise support is pure HF "
                                    "only in this link. Use RHF/UHF, or clear ghost_atoms.");
    }

    const bool projection_only = opts.seed_only && guess == nullptr && prepare_projection_(frame);
    const internal::IntegralView ints =
        projection_only ? integral_view_() : rebuild_integrals_(frame, /*compute_pvp=*/x2c_);
    // x2c-1e: replace the non-relativistic core Hamiltonian with the
    // one-step exact-two-component h^X2C. S / ERI / Fock loop are untouched
    // (two-electron integrals stay non-relativistic by definition of
    // x2c-1e). W was assembled only when x2c=true.
    if (x2c_)
    {
        // RealMatrix is column-major; internal::IntegralWorkspace stores
        // row-major — copy into RealMatrix so the workspace binds cleanly.
        const RealMatrix S = ints_S_;
        const RealMatrix T = ints_T_;
        const RealMatrix V = ints_V_;
        const RealMatrix W = ints_W_;
        const internal::X2cWorkspace x2c_ws(S, T, V, W, internal::kLightSpeedAU);
        ints_Hcore_ = x2c_ws.hcore();
    }

    refuse_unsupported_(ints);
    const int n = ints.n_basis;
    const bool generalized = (spin_ == SpinType::Generalized);

    // Environment: point charges, external field, and C-PCM all have force
    // paths in ScfGradient::compute (embed/field = semi-numerical 1e +
    // classical; C-PCM = vacuum HF terms on the solvent density + fixed-P
    // finite difference of ΔG_el over the rebuilt cavity).
    apply_environment_(ints);
    prepare_solvent_(ints);

    // n-dimensional Hcore (with environment) kept for the GHF n-dim aufbau
    // seed below; the loop members may then be spinor-embedded.
    const RealMatrix& H_ao = ints_Hcore_;

    // Generalized (GHF): the loop members live at spinor dimension 2n. The
    // spin-independent one-electron operators are embedded block-diagonally
    // (S⊗1₂, h⊗1₂ in the blocked [α-rows; β-rows] layout); the AO integrals
    // themselves stay n-dimensional inside the FockStage spinor branch.
    if (generalized)
    {
        S_ = internal::DensityBuilder::spinor_embed(ints.S);
        Hcore_ = internal::DensityBuilder::spinor_embed(H_ao);
    }
    else
    {
        S_ = ints.S;
        Hcore_ = H_ao;
    }
    n_basis_ = n;
    v_nuc_ = ints_V_nuc_;
    diis_pairs_ = 0;
    e_xc_grid_ = 0;
    e_exact_exchange_ = 0;
    int_n_alpha_ = 0;
    int_n_beta_ = 0;

    // Orthogonalization matrix X + linear-dependence handling —
    // canonical-orth path only when columns drop.
    n_dropped_ = 0;
    // Projection solves with S directly. A diagonal entry bounds the
    // largest eigenvalue from below, so retain the all-dropped check
    // whenever the threshold could remove the entire basis.
    if (!projection_only || n == 0 || !(S_(0, 0) > lindep_threshold_))
        X_ = orthogonalizer_(S_, &n_dropped_);

    if (generalized)
    {
        seed_spinor_density_(ints, guess);
    }
    else
    {
        seed_density_(ints, guess, opts.seed_only);
    }

    if (opts.seed_only)
        return;

    // Wire stages after pcm_ is ready so FockStage's non-owning pointer is
    // live for the whole SCF loop.
    ensure_driver_built_();

    if (requested_threads_ > 0)
        cpu::Driver<ATV::scf::Phase>::set_threads(requested_threads_);

    fock_stage_->max_memory_mb_ = max_memory_mb_;
    fock_stage_->mpi_ = mpi_;
    fock_stage_->vv10_ = vv10_;

    mix_stage_->reset(diis_history_ > 0, diis_start_, std::max(diis_history_, 1));
    if constexpr (std::is_same_v<D, RHF>)
    {
        (*converged_stage_).reset(&P_alpha_, static_cast<const D*>(this)->density_tol().value_or(0.0));
    }
    else
    {
        (*converged_stage_).reset();
    }
    soscf_active_ = false; // per-run SOSCF latch + stepper state
    if (soscf_stepper_)
        (*soscf_stepper_).reset();
    // Retarget the criterion for this run: a loosened threshold for the ASPC
    // corrector (opts.tol_override), else the method's own tol — restoring the
    // old corrector_loop's tolerance behavior without a second criterion.
    const double eff_tol = (opts.tol_override > 0) ? opts.tol_override : tol_;
    double eff_grad = residual_tol_(eff_tol);
    if constexpr (std::is_same_v<D, RHF>)
    {
        // Forces are first order in orbital error even when the energy is
        // stationary. Cartesian g shells retain the trace components, and
        // small forces can still drift at a 1e-10 DIIS residual (seen for ZnH2).
        if (opts.forces && !ints.spherical() &&
            std::any_of(ints.shells.begin(), ints.shells.end(), [](const auto& shell) { return shell.l == 4; }))
            eff_grad = std::min(eff_grad, 1e-11);
    }
    converged_stage_->set_tolerances(eff_tol, eff_grad);

    // ── Loop: fock → mix → diagonalize → density → check ──────────────────────
    const int budget = (opts.max_iter > 0) ? opts.max_iter : max_iter_;
    const int executed = run_loop_(frame, opts.nested ? host_runtime_ : nullptr, budget);
    const bool did_converge = this->converged();
    iterations_ = executed; // loop state lives on the Driver (converged()).
    if (!did_converge && opts.unconverged == Unconverged::retry)
        return;
    if (!did_converge && opts.unconverged == Unconverged::refuse)
    {
        // An auxiliary density cannot be continued across the missing step.
        if (opts.nested && xl_alpha_)
        {
            xl_alpha_->reset();
            if (xl_beta_)
                xl_beta_->reset();
        }
        throw std::runtime_error(std::string(static_cast<const D*>(this)->name()) +
                                 ": the SCF did not converge "
                                 "in " +
                                 std::to_string(executed) + " iterations (" + this->stop_reason() +
                                 "), so its energy and gradient are not usable by a parent loop "
                                 "or as forces. Raise max_iter, loosen tol, or change the initial "
                                 "guess, the level shift or the DIIS settings.");
    }

    // ── Epilogue: physical orbitals, wavefunction publish, energy / forces ──
    // DensityStage advances P after the last physical build. Reuse the
    // prepared grid and J engine so the standalone LSDA and VV10 totals,
    // moments and semicanonical orbitals all refer to that accepted density.
    const bool at_accepted_density = vv10_ || (std::is_same_v<D, RKS> && xc_type_ == xc::XCType::LSDA);
    if (at_accepted_density && did_converge && !opts.nested && !opts.forces && !pcm_)
    {
        fock_stage_->build_physical_fock_();
        e_nlc_ = fock_stage_->e_nlc_;
        const auto e =
            internal::mean_field_energy_at_density(restricted, is_hf, Hcore_, F_alpha_, F_beta_, J_, P_alpha_, P_beta_,
                                                   e_xc_grid_, e_exact_exchange_, v_nuc_, e_solvent_, e_pcm_fock_half_);
        e_total_ = e.total;
        e_one_ = e.one_electron;
        e_coulomb_ = e.coulomb;
    }
    if (did_converge)
        canonicalize_converged_(ints);

    publish_determinant_();

    // Geometry-only D4 correction, with its matching gradient leg below and
    // in post-HF forces. D3BJ composes separately beside the method.
    e_disp_ = dispersion_ ? dispersion_->calc_energy(frame) : 0.0;
    e_total_ += e_disp_;

    if (opts.forces)
    {
        compute_gradient_(frame, did_converge);
        publish_forces_(frame, opts.accumulate);
    }
    else if (opts.write_energy)
    {
        const double e_ev = e_total_ * units::kHartreeInEv;
        if (opts.accumulate)
        {
            frame.meta.get(kEnergy) += e_ev;
            frame.meta.get(kEnergyElectronic) += e_ev;
        }
        else
        {
            frame.meta.get(kEnergy) = e_ev;
            frame.meta.get(kEnergyElectronic) = e_ev;
        }
    }
}

// ── Car–Parrinello (cpmd = true) ──────────────────────────────────────────────

template <typename D>
void MeanFieldMethod<D>::set_timestep(double dt_fs)
{
    if (!(dt_fs > 0.0) || !std::isfinite(dt_fs))
    {
        throw std::invalid_argument("MeanFieldMethod::set_timestep: nuclear timestep must be finite "
                                    "and > 0 (fs), got " +
                                    std::to_string(dt_fs));
    }
    cpmd_dt_fs_ = dt_fs;
}

template <typename D>
void MeanFieldMethod<D>::validate_cpmd_config_() const
{
    // Spin shapes that are not a pair of independently propagated coefficient
    // matrices. ROHF/ROKS share one set of spatial orbitals between the
    // channels (the extended Lagrangian is a different constrained problem);
    // GHF propagates two-component spinors (the RATTLE metric is the spinor
    // overlap). Neither is "RHF with more columns".
    if (spin_ == SpinType::RestrictedOpen)
    {
        throw std::invalid_argument("MeanFieldMethod: cpmd is not supported for ROHF/ROKS — the "
                                    "restricted-open channels share one set of spatial orbitals, so "
                                    "there are no independent alpha/beta coefficients to propagate. "
                                    "Use RHF/RKS (occ = 2) or UHF/UKS (dual channel, occ = 1).");
    }
    if (spin_ == SpinType::Generalized)
    {
        throw std::invalid_argument("MeanFieldMethod: cpmd is not supported for GHF — Car-Parrinello "
                                    "on a two-component spinor manifold is new physics (the "
                                    "constraint metric is the spinor overlap), not RHF with twice the "
                                    "columns. Use RHF/RKS or UHF/UKS.");
    }

    // Competing density propagators: ASPC extrapolates the density across
    // nuclear steps while CP propagates the coefficients — running both means
    // two answers to "what is P now". The GPW twin refuses the same pair.
    if (use_predictor_)
    {
        throw std::invalid_argument("MeanFieldMethod: cpmd and the ASPC density predictor are "
                                    "mutually exclusive (ASPC extrapolates the density; CP propagates "
                                    "the coefficients). Drop set_predictor(...) or CP.");
    }
    if (xl_bomd_)
    {
        throw std::invalid_argument("MeanFieldMethod: cpmd and xl_bomd are mutually exclusive "
                                    "(XL-BOMD propagates an auxiliary density to guess an SCF that a "
                                    "CP production step never runs). Clear one.");
    }

    // Fock builds / one-electron operators the CP force does not cover.
    if (ri_ != RI::None)
    {
        throw std::invalid_argument("MeanFieldMethod: cpmd excludes density fitting — the analytic "
                                    "gradient of a density-fitted energy needs the 2-/3-center "
                                    "derivative integrals, which ScfGradient does not carry.");
    }
    if (x2c_)
    {
        throw std::invalid_argument("MeanFieldMethod: cpmd is not supported with x2c — the "
                                    "production step rebuilds the non-relativistic core "
                                    "(compute_pvp = false) and never forms h^X2C. Analytic x2c "
                                    "forces are wired through forces(), not this propagator.");
    }
    if (solvent_eps_ > 0.0)
    {
        throw std::invalid_argument("MeanFieldMethod: cpmd is not supported with a continuum solvent "
                                    "— the reaction field is a fixed-point of the SCF density, which "
                                    "a propagated density never solves. Set solvent_eps_ = 0.");
    }
    if (mom_ != MomStyle::Off)
    {
        throw std::invalid_argument("MeanFieldMethod: cpmd and mom != Off are mutually exclusive — "
                                    "maximum-overlap occupation re-selects the occupied subspace at "
                                    "every diagonalization, and a CP production step never "
                                    "diagonalizes.");
    }
    if (soscf_)
    {
        throw std::invalid_argument("MeanFieldMethod: cpmd and soscf are mutually exclusive — SOSCF "
                                    "is a second-order accelerator for the SCF loop that a CP "
                                    "production step deliberately does not run.");
    }
    if (!point_charges_.empty())
    {
        throw std::invalid_argument("MeanFieldMethod: cpmd with QM/MM point charges is not "
                                    "productized — the embedding force on the MM sites and the "
                                    "electron-MM Pulay response at a non-stationary density are the "
                                    "whole QM/MM x CPMD integration, not a flag. Clear "
                                    "point_charges.");
    }
    if (external_field_[0] != 0.0 || external_field_[1] != 0.0 || external_field_[2] != 0.0)
    {
        throw std::invalid_argument("MeanFieldMethod: cpmd with a uniform external field is not "
                                    "productized — clear external_field.");
    }

    // Energy terms the CP functional does not carry. `ScfGradient` now has
    // analytic D3(BJ)/D4 legs (BOMD is conservative with them), but the CP
    // step evaluates `mean_field_energy_at_density`, which folds in no E_disp
    // — so under CP the dispersion would be a force with no energy, the exact
    // mirror of the BOMD defect this refusal was written for. Lifting it means
    // adding E_disp to the CP total and to the conserved-energy bookkeeping,
    // not deleting these lines.
    if (dispersion_)
    {
        throw std::invalid_argument("MeanFieldMethod: cpmd with d4 is refused — the "
                                    "Car-Parrinello energy functional carries no E_disp, so a "
                                    "dispersion force would be work done against an energy the "
                                    "conserved quantity never sees. Use set_dispersion(std::nullopt).");
    }

    // Propagator parameters (validated here so a bad mu is reported before a
    // full seed SCF is spent).
    if (!(cpmd_mu_ > 0.0) || !std::isfinite(cpmd_mu_))
        throw std::invalid_argument("MeanFieldMethod: cpmd_mu must be finite and > 0 (a.u. mass)");
    if (cpmd_thermostat_)
    {
        if (!(cpmd_ekin_target_ha_ > 0.0) || !std::isfinite(cpmd_ekin_target_ha_))
        {
            throw std::invalid_argument("MeanFieldMethod: cpmd_thermostat requires "
                                        "cpmd_ekin_target_ha finite and > 0 (Hartree)");
        }
        if (!(cpmd_tau_e_ > 0.0) || !std::isfinite(cpmd_tau_e_))
        {
            throw std::invalid_argument("MeanFieldMethod: cpmd_thermostat requires cpmd_tau_e finite "
                                        "and > 0 (fs)");
        }
    }
    if (!compute_force_)
    {
        throw std::invalid_argument("MeanFieldMethod: cpmd requires set_compute_force(true) — the "
                                    "nuclei are integrated from the CP force, so a force-free CP "
                                    "step would move nothing and conserve nothing.");
    }
}

template <typename D>
void MeanFieldMethod<D>::cpmd_seed_()
{
    // A near-singular overlap makes the holonomic constraint CᵀSC = I
    // ill-conditioned, so the propagated coefficients drift off the manifold.
    // Discovered while driving (the drop count is known only after the seed
    // SCF built X), hence runtime_error rather than invalid_argument.
    if (n_dropped_ > 0)
    {
        throw std::runtime_error(
            "MeanFieldMethod: cpmd cannot seed from a wavefunction with " + std::to_string(n_dropped_) +
            " dropped overlap direction(s) (lindep_threshold = " + std::to_string(lindep_threshold_) +
            ") — the RATTLE metric CᵀSC = I is ill-conditioned there. "
            "Lower set_linear_dependency_threshold or use a less redundant basis.");
    }
    if (n_alpha_ < 1)
    {
        throw std::runtime_error("MeanFieldMethod: cpmd seed requires at least one occupied alpha "
                                 "orbital to propagate.");
    }
    const int n = static_cast<int>(C_alpha_.shape()[0]);
    if (n < 1 || static_cast<int>(C_alpha_.shape()[1]) < n_alpha_)
    {
        throw std::runtime_error("MeanFieldMethod: cpmd seed: the converged alpha MO set has "
                                 "fewer columns than occupied orbitals.");
    }

    // Occupied columns only. They are S-orthonormal by construction on both
    // the Löwdin and the canonical-orthogonalization paths (CᵀSC = I is what
    // the generalized eigensolver returns), which is exactly the seed
    // contract of `electronic::Cpmd::seed`.
    const auto occupied = [](const RealMatrix& C, int n_occ, int n_basis) {
        RealMatrix out = xt::zeros<double>({n_basis, n_occ});
        for (int mu = 0; mu < n_basis; ++mu)
        {
            for (int i = 0; i < n_occ; ++i)
                out(mu, i) = C(mu, i);
        }
        return out;
    };

    cpmd_alpha_.emplace(cpmd_mu_);
    if (cpmd_thermostat_)
        cpmd_alpha_->set_thermostat(cpmd_ekin_target_ha_, cpmd_tau_e_);
    cpmd_alpha_->seed(occupied(C_alpha_, n_alpha_, n));

    // UHF/UKS: the beta channel is independent (occ = 1 each). A doublet with
    // no beta electrons simply has no beta propagator.
    if (spin_ == SpinType::Unrestricted && n_beta_ > 0)
    {
        if (static_cast<int>(C_beta_.shape()[1]) < n_beta_)
        {
            throw std::runtime_error("MeanFieldMethod: cpmd seed: the converged beta MO set has "
                                     "fewer columns than occupied beta orbitals.");
        }
        cpmd_beta_.emplace(cpmd_mu_);
        if (cpmd_thermostat_)
            cpmd_beta_->set_thermostat(cpmd_ekin_target_ha_, cpmd_tau_e_);
        cpmd_beta_->seed(occupied(C_beta_, n_beta_, n));
    }
    else
    {
        cpmd_beta_.reset();
    }
}

template <typename D>
void MeanFieldMethod<D>::cpmd_step_(Frame& frame, bool advance_electrons)
{
    if (xc_type_ == xc::XCType::Custom && exact_exchange_.value_or(0.0) > 0)
        throw std::invalid_argument("Custom XC: exact-exchange overrides are unsupported");
    // A production Car-Parrinello step is NOT the stage Plan: DIIS,
    // diagonalization and the density rebuild are exactly what CP skips, and
    // `DriveOpts.max_iter = 0` cannot express "build one Fock at a given
    // density" (the loop body would never run, so no Fock would be built).
    // Drive `internal::HamiltonianBuilder` directly — the precedent is the
    // de-shift epilogue in drive_scf_core_.
    const cpu::internal::OpenPositions open(frame);

    // Preparing forces must not change the electronic trajectory, even when
    // geometry transport changes C or the tangent velocity. Work on copies
    // only for that infrequent evaluation; production steps retain the state.
    auto setup_alpha = advance_electrons ? decltype(cpmd_alpha_){} : cpmd_alpha_;
    auto setup_beta = advance_electrons ? decltype(cpmd_beta_){} : cpmd_beta_;
    auto& alpha_state = advance_electrons ? cpmd_alpha_ : setup_alpha;
    auto& beta_state = advance_electrons ? cpmd_beta_ : setup_beta;
    if (!alpha_state)
        throw std::logic_error("Car-Parrinello step without seeded electrons");
    auto* const alpha = &*alpha_state;
    // Null for a closed shell and for a beta channel without electrons.
    auto* const beta = (beta_state && beta_state->ready()) ? &*beta_state : nullptr;

    restricted_ = (spin_ == SpinType::Restricted);
    is_hf_ = (method_ == MeanFieldType::HF);
    const bool restricted = restricted_;
    const bool is_hf = is_hf_;

    // 1. Integrals at the new geometry (ERI is direct; CP never needs the
    //    dense tensor, and the guards already refused every knob that would).
    const internal::IntegralView ints = rebuild_integrals_(frame, /*compute_pvp=*/false);
    const int n = ints.n_basis;
    S_ = ints.S;
    Hcore_ = ints.Hcore;
    v_nuc_ = ints.V_nuc;
    n_basis_ = n;

    // 2. Löwdin-transport the coefficients under the NEW metric (a geometry
    //    change is not a dynamics step) and project the electronic velocity
    //    back onto the constraint manifold.
    alpha->align_to_overlap(S_);
    if (beta)
        beta->align_to_overlap(S_);

    // 3. Density from the propagated coefficients. Restricted folds occ = 2
    //    into the alpha channel (the loop's convention: P_alpha carries the
    //    factor-2 closed-shell density and P_beta aliases it).
    const RealMatrix& C_a = alpha->C();
    const int n_occ_a = static_cast<int>(C_a.shape()[1]);
    RealMatrix P_a = linalg::build_density_matrix(C_a, n_occ_a, n, restricted ? 2.0 : 1.0);
    RealMatrix P_b;
    if (restricted)
    {
        P_b = P_a;
    }
    else if (beta)
    {
        const RealMatrix& C_b = beta->C();
        P_b = linalg::build_density_matrix(C_b, static_cast<int>(C_b.shape()[1]), n, 1.0);
    }
    else
    {
        P_b = xt::zeros<double>({n, n});
    }

    // 4. One Fock/KS build at that fixed density.
    internal::HamiltonianBuilder hb;
    hb.prepare(ints, is_hf, xc_type_, exact_exchange_.value_or(-1.0), grid_level_, n_radial_, n_angular_,
               /*fixed_grid=*/nullptr, ri_, aux_basis_, coulomb_, cfmm_order_, cfmm_threshold_, max_memory_mb_, mpi_);
    const internal::FockResult fock = hb.step(ints, restricted, P_a, P_b, xc_functional_.get());
    F_alpha_ = fock.F_alpha;
    F_beta_ = fock.F_beta;
    J_ = fock.J;
    e_xc_grid_ = fock.E_xc_grid;
    e_exact_exchange_ = fock.E_exact_exchange;
    int_n_alpha_ = fock.int_n_alpha;
    int_n_beta_ = fock.int_n_beta;
    // Solvent / dispersion are refused under cpmd; keep the members honest.
    e_solvent_ = 0;
    e_pcm_fock_half_ = 0;
    e_disp_ = 0;

    // 5. The same four-branch functional the SCF loop evaluates, at a density
    //    that is both the Fock's input and this step's output.
    const internal::MeanFieldEnergy e =
        internal::mean_field_energy_at_density(restricted, is_hf, Hcore_, F_alpha_, F_beta_, J_, P_a, P_b, e_xc_grid_,
                                               e_exact_exchange_, v_nuc_, e_solvent_, e_pcm_fock_half_);
    e_total_ = e.total;
    e_one_ = e.one_electron;
    e_coulomb_ = e.coulomb;
    P_alpha_ = P_a;
    P_beta_ = P_b;

    // 6. Nuclear forces at the propagated (non-stationary) state: the Pulay
    //    weight is the full Lagrange-multiplier form, not sum_i eps_i c_i c_i^T.
    //    Accumulate with `+=`: MD zeroes forces and energy at pre_force, so
    //    this method is one contributor among however many the loop binds.
    // No D4 dispersion leg here (`false`): the Car-Parrinello energy
    // functional evaluated at step 5 — `mean_field_energy_at_density` — carries
    // no E_disp (e_disp_ is zeroed above), so its gradient must not carry one
    // either. `validate_cpmd_config_` rejects d4 before this point, so
    // the flag is false anyway; the literal is what keeps force and energy
    // describing the same surface if that refusal is ever lifted without also
    // folding E_disp into the CP total.
    internal::ScfGradient gradient{method_,
                                   spin_,
                                   xc_type_,
                                   grid_level_,
                                   n_radial_,
                                   n_angular_,
                                   /*dispersion=*/std::nullopt,
                                   xc_functional_.get()};
    const RealMatrix empty;
    last_grad_ = gradient.compute_at_density(frame, ints, C_a, F_alpha_, restricted || !beta ? empty : beta->C(),
                                             restricted ? empty : F_beta_, e_total_);
    // The CP step is only ever reached from the in-plan entry, so it accumulates.
    publish_forces_(frame, /*accumulate=*/true);

    // 7. Advance the electrons one velocity-Verlet + RATTLE step on the
    //    nuclear clock, then publish the adiabaticity signal. Closed shell is
    //    one channel at occ = 2; UHF/UKS are two channels at occ = 1 each and
    //    T_e is their sum.
    if (advance_electrons)
        alpha->advance(F_alpha_, S_, cpmd_dt_fs_, restricted ? 2.0 : 1.0);
    double te_ha = alpha->kinetic_ha();
    double etherm_ha = alpha->thermostat_energy_ha();
    if (beta)
    {
        if (advance_electrons)
            beta->advance(F_beta_, S_, cpmd_dt_fs_, /*occ=*/1.0);
        te_ha += beta->kinetic_ha();
        etherm_ha += beta->thermostat_energy_ha();
    }
    last_te_ev_ = te_ha * units::kHartreeInEv;
    last_etherm_ev_ = etherm_ha * units::kHartreeInEv;
    publish_electronic_energies(frame, last_te_ev_, last_etherm_ev_);

    // The defining CP signature: zero SCF iterations, forever after the seed.
    iterations_ = 0;
}

// ── Entry points ──────────────────────────────────────────────────────────────

template <typename D>
void MeanFieldMethod<D>::calc_energy(Frame& frame, const SCFInitialGuess* guess)
{
    refuse_standalone_cpmd(cpmd_, "MeanFieldMethod::calc_energy");
    DriveOpts opts;
    opts.write_energy = true; // Frame-out: the mutating entry always writes.
    opts.forces = false;
    drive_scf_(frame, guess, opts);
}

template <typename D>
void MeanFieldMethod<D>::calc_energy(const Frame& frame, const SCFInitialGuess* guess)
{
    refuse_standalone_cpmd(cpmd_, "MeanFieldMethod::calc_energy");
    // The SCF writes no field, but it moves wrapped atoms while it runs.
    Frame whole(frame);
    DriveOpts opts;
    opts.write_energy = false;
    opts.forces = false;
    drive_scf_(whole, guess, opts);
}

template <typename D>
GradientResult MeanFieldMethod<D>::calc_forces(Frame& frame, const SCFInitialGuess* guess)
{
    refuse_standalone_cpmd(cpmd_, "MeanFieldMethod::calc_forces");
    DriveOpts opts;
    opts.write_energy = false;
    opts.forces = true;
    opts.unconverged = Unconverged::refuse;
    drive_scf_(frame, guess, opts);
    return last_grad_;
}

// ── MOM/IMOM reference install ────────────────────────────────────────────────

namespace internal
{

RealMatrix gather_occupied_columns(const SlaterDeterminant& det, SlaterDeterminant::Spin spin)
{
    const RealMatrix& C = det.coefficients(spin);
    const RealVector& f = det.occupations(spin);
    const int n = static_cast<int>(C.shape()[0]);
    const int n_mo = static_cast<int>(C.shape()[1]);
    int n_occ = 0;
    for (int i = 0; i < n_mo; ++i)
    {
        if (f(i) > 0.5)
            ++n_occ;
    }
    if (n_occ == 0 && spin == SlaterDeterminant::Spin::alpha)
    {
        throw std::invalid_argument("MeanFieldMethod::set_mom: spin channel has no occupied "
                                    "orbitals (f_i > 0.5)");
    }
    RealMatrix C_occ = xt::zeros<double>({n, n_occ});
    int col = 0;
    for (int i = 0; i < n_mo; ++i)
    {
        if (f(i) <= 0.5)
            continue;
        xt::view(C_occ, xt::all(), col) = xt::view(C, xt::all(), i);
        ++col;
    }
    return C_occ;
}

} // namespace internal

template <typename D>
void MeanFieldMethod<D>::store_mom_reference_(const SlaterDeterminant& det)
{
    using Spin = SlaterDeterminant::Spin;
    if (det.generalized())
    {
        throw std::invalid_argument("MeanFieldMethod::set_mom_reference: "
                                    "generalized (GHF) determinants "
                                    "are not supported for MOM/IMOM in this "
                                    "link — use RHF/UHF/RKS/UKS");
    }
    mom_ref_C_alpha_ = internal::gather_occupied_columns(det, Spin::alpha);
    if (det.restricted())
    {
        mom_ref_C_beta_ = mom_ref_C_alpha_;
    }
    else
    {
        mom_ref_C_beta_ = internal::gather_occupied_columns(det, Spin::beta);
    }
}

// ── QmEvaluator / EmbeddingEvaluator (esmm-qmmm-02) ─────────────────────────

template <typename D>
std::string MeanFieldMethod<D>::qm_evaluator_name() const
{
    return std::string(static_cast<const D*>(this)->name());
}

template <typename D>
void MeanFieldMethod<D>::prepare(const cpu::BuildContext& /*qm_ctx*/)
{
    // Integrals need geometry at evaluate time; nothing to allocate cold.
}

template <typename D>
void MeanFieldMethod<D>::evaluate(const cpu::LaunchContext& qm_ctx)
{
    if (cpmd_ || xl_bomd_)
    {
        throw std::runtime_error("MeanFieldMethod::evaluate: QM/MM does not support CPMD or "
                                 "XL-BOMD; "
                                 "use a directly mounted method for electronic propagation");
    }
    if (use_predictor_ && qm_ctx.runtime.mc.proposal)
    {
        throw std::runtime_error("MeanFieldMethod::evaluate: the ASPC predictor is MD-only; "
                                 "build the method without set_predictor() for sampling");
    }
    cpu::Runtime* const host = qm_ctx.runtime.exec.runtime;
    if (host_runtime_ && host_runtime_ != host)
        throw std::logic_error("MeanFieldMethod: already nested on another Runtime");
    const ATV::detail::ScopeExit restore_host([this, saved = host_runtime_] { host_runtime_ = saved; });
    host_runtime_ = host;
    DriveOpts opts;
    opts.write_energy = true;
    opts.forces = qm_ctx.forces_requested && qm_ctx.runtime.exec.forces_requested;
    opts.nested = host != nullptr;
    opts.apply_aspc = !(qm_ctx.runtime.exec.initializing_forces || qm_ctx.runtime.exec.trial_evaluation);
    opts.warm_start = opts.apply_aspc || qm_ctx.runtime.opt.line_search_trial;
    // Standalone-style overwrite of energy/forces on the private QM frame
    // (couplings pre-zero the channels).
    opts.accumulate = false;
    drive_scf_(qm_ctx.frame, /*guess=*/nullptr, opts);
    if (!this->converged())
        throw std::runtime_error("MeanFieldMethod::evaluate: QM SCF did not converge (" + this->stop_reason() + ")");

    // Mulliken charges [e] onto the private QM frame when a density exists.
    if (det_sp_ && ints_n_basis_ > 0)
    {
        const auto charges = cpu::mulliken_charge(integral_view_(), det_sp_->density_total());
        StorageReal* __restrict q = qm_ctx.frame.span(kAtom_charge);
        const int n = qm_ctx.frame.nlocal();
        const int nc = static_cast<int>(charges.size());
        for (int i = 0; i < n && i < nc; ++i)
            q[i] = static_cast<StorageReal>(charges[static_cast<std::size_t>(i)]);
    }
}

template <typename D>
void MeanFieldMethod<D>::reset_history()
{
    aspc_alpha_.reset();
    aspc_beta_.reset();
    has_last_density_ = false;
    use_predictor_ = false;
    // XL / CPMD state is owned by AIMD wrappers; clear any residual seed flags
    // that would warm-start a second evaluate after reset.
    xl_alpha_.reset();
    xl_beta_.reset();
    cpmd_alpha_.reset();
    cpmd_beta_.reset();
}

// explicit instantiations
template class MeanFieldMethod<RHF>;
template class MeanFieldMethod<ROHF>;
template class MeanFieldMethod<UHF>;
template class MeanFieldMethod<GHF>;
template class MeanFieldMethod<RKS>;
template class MeanFieldMethod<UKS>;
template class MeanFieldMethod<ROKS>;

} // namespace ATV::cpu::scf
