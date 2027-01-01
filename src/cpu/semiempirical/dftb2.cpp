/// @file src/cpu/semiempirical/dftb2.cpp
/// @brief SCC-DFTB2 on the mio-1-1 and 3ob sets: parameters, lifecycle, results and the
///        charge predictor. The physics is in dftb2_hamiltonian, dftb2_scc, dftb2_scc_kmesh,
///        dftb2_3ob, dftb2_forces, dftb2_dispersion, dftb2_hubbard and td_dftb2.
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "dftb2_cm5.h"
#include "dftb2_molecular_rows.h"
#include "dftb2_workspace.h"
#include "result_units.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/electronic/aspc_predictor.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"

namespace ATV::cpu::semiempirical
{
using internal::dftb2::EnergyTerms;

DFTB2::DFTB2(DftbSkSet sk_set, DftbBoundary boundary, int charge, int multiplicity, double electronic_temperature)
    : SccControls("DFTB2", 50, 0.3), sk_set_(sk_set), boundary_(boundary), charge_(charge), multiplicity_(multiplicity),
      electronic_temperature_(electronic_temperature), workspace_(std::make_unique<Workspace>(*this))
{
    if (multiplicity < 1)
        throw std::invalid_argument("DFTB2: multiplicity must be >= 1");
    if (!std::isfinite(electronic_temperature) || electronic_temperature < 0)
        throw std::invalid_argument("DFTB2: electronic_temperature must be finite and >= 0 K");
    if (electronic_temperature > 0 && multiplicity != 1)
        throw std::invalid_argument("DFTB2: a positive electronic_temperature needs a closed shell");
    if (sk_set == DftbSkSet::ThreeOb && boundary == DftbBoundary::lattice && electronic_temperature > 0)
        throw std::invalid_argument("DFTB2: periodic ThreeOb requires zero electronic temperature");
    if (sk_set == DftbSkSet::ThreeOb && boundary == DftbBoundary::lattice && (multiplicity != 1 || charge != 0))
        throw std::invalid_argument("DFTB2: ThreeOb requires a closed shell and a neutral lattice");
    cpu::Driver<ATV::scc::Phase>::build();
}

void DFTB2::set_ewald(double cutoff, double accuracy)
{
    if (!(cutoff > 0.0) || !std::isfinite(cutoff))
        throw std::invalid_argument("DFTB2: the Ewald cutoff must be finite and > 0");
    if (!(accuracy > 0.0 && accuracy < 1.0))
        throw std::invalid_argument("DFTB2: the Ewald accuracy must be in (0, 1)");
    if (cutoff != ewald_cutoff_ || accuracy != ewald_accuracy_)
        invalidate_results();
    workspace_->gamma_3ob.reset();
    ewald_cutoff_ = cutoff;
    ewald_accuracy_ = accuracy;
    reset_predictor();
}

void DFTB2::set_dispersion(std::optional<Dispersion> correction)
{
    if (auto* params = correction ? std::get_if<DftbD4>(&*correction) : nullptr)
    {
        if (boundary_ != DftbBoundary::cluster)
            throw std::invalid_argument("DFTB2: molecular D4 requires boundary=cluster");
        // DFTB-D4(BJ), DOI 10.1063/1.5143190. The ATM and pair-only fits differ.
        struct Fit
        {
            double s8, a1, a2;
        };
        constexpr Fit mio[]{{1.1948145, 0.6074567, 4.9336133}, {1.2916225, 0.5965326, 4.8778602}};
        constexpr Fit three_ob[]{{0.4727337, 0.5467502, 4.4955068}, {0.6635015, 0.5523240, 4.3537076}};
        const auto& fit = (sk_set_ == DftbSkSet::MioSketch ? mio : three_ob)[params->three_body];
        params->s8 = params->s8.value_or(fit.s8);
        params->a1 = params->a1.value_or(fit.a1);
        params->a2 = params->a2.value_or(fit.a2);
        for (double value : {params->s6, *params->s8, *params->a1, *params->a2})
        {
            if (!std::isfinite(value))
                throw std::invalid_argument("DFTB2: the D4 damping parameters must be finite");
        }
    }
    else if (const auto* d3 = correction ? std::get_if<DftbD3>(&*correction) : nullptr)
    {
        if (!(d3->cutoff > 0.0) || !std::isfinite(d3->cutoff))
            throw std::invalid_argument("DFTB2: the D3 cutoff must be finite and > 0");
        for (double value : {d3->s6, d3->s8, d3->a1, d3->a2})
        {
            if (!std::isfinite(value))
                throw std::invalid_argument("DFTB2: the D3 damping parameters must be finite");
        }
        if (d3->periodic && onsite_)
            throw std::invalid_argument("DFTB2: on-site correction needs cluster D3");
        if (d3->periodic && electronic_temperature_ > 0)
            throw std::invalid_argument("DFTB2: a positive electronic_temperature needs cluster D3");
    }
    dispersion_ = correction;
    invalidate_results();
    workspace_->dispersion_params = nullptr;
    if (d4())
        workspace_->prepare_molecular_rows();
}

void DFTB2::set_k_points(const ATV::electronic::MonkhorstPack& k_points)
{
    (void)k_points.validate();
    if (boundary_ != DftbBoundary::lattice && !k_points.is_gamma_only())
        throw std::invalid_argument("DFTB2: a cluster has no reciprocal cell; a k mesh needs boundary=lattice");
    if (k_points_ != k_points)
    {
        workspace_->mesh_3ob.reset();
        workspace_->periodic_filling.reset();
        workspace_->spin_species.clear();
        invalidate_results();
    }
    k_points_ = k_points;
    reset_predictor();
}

void DFTB2::set_shell_resolved_scc(bool enabled)
{
    if (enabled == shell_resolved_scc_)
        return;
    if (enabled && (sk_set_ != DftbSkSet::MioSketch || boundary_ != DftbBoundary::cluster || onsite_))
        throw std::invalid_argument("DFTB2: shell SCC requires a mio cluster without on-site correction");
    shell_resolved_scc_ = enabled;
    workspace_->spin_species.clear();
    reset_predictor();
    invalidate_results();
    if (enabled)
        workspace_->prepare_molecular_rows();
}

void DFTB2::set_spin(std::vector<basis_data::DftbSpinConstant> w_ha, bool shell_resolved,
                     const std::array<double, 96>& u_eff)
{
    if (!std::ranges::all_of(u_eff, [](double u) { return u >= 0.0 && std::isfinite(u); }))
        throw std::invalid_argument("DFTB2: u_eff must be finite and >= 0 eV");
    const bool hubbard = std::ranges::any_of(u_eff, [](double u) { return u > 0.0; });
    if (hubbard && solvation())
        throw std::invalid_argument("DFTB2: remove GBSA before setting u_eff");
    if (hubbard && onsite_)
        throw std::invalid_argument("DFTB2: on-site correction is incompatible with u_eff");
    if (hubbard && (sk_set_ != DftbSkSet::MioSketch || electronic_temperature_ > 0))
        throw std::invalid_argument("DFTB2: u_eff needs MioSketch at 0 K");
    if (shell_resolved && electronic_temperature_ > 0)
        throw std::invalid_argument("DFTB2: shell-resolved spin needs 0 K");
    if (shell_resolved && boundary_ != DftbBoundary::cluster)
        throw std::invalid_argument("DFTB2: shell-resolved spin needs boundary=cluster");
    const auto same_spin = [](const auto& a, const auto& b) {
        return a.z == b.z && a.n_shell == b.n_shell && std::ranges::equal(a.w_ha[0], b.w_ha[0]) &&
               std::ranges::equal(a.w_ha[1], b.w_ha[1]);
    };
    if (u_eff_ != u_eff || shell_resolved_spin_ != shell_resolved || !std::ranges::equal(spin_w_ha_, w_ha, same_spin))
        invalidate_results();
    spin_w_ha_ = std::move(w_ha);
    shell_resolved_spin_ = shell_resolved;
    u_eff_ = u_eff;
    workspace_->spin_species.clear();
    reset_predictor();
}

bool DFTB2::has_hubbard_u() const
{
    return std::ranges::any_of(u_eff_, [](double u) { return u > 0.0; });
}

double DFTB2::last_electron_count() const
{
    if (!occupations_.empty() && workspace_->periodic_filling)
        return workspace_->periodic_filling->electron_count();
    return std::accumulate(occupations_.begin(), occupations_.end(), 0.);
}

std::array<double, 6> DFTB2::last_stress() const
{
    auto stress = last_stress_;
    for (double& value : stress)
        value *= stress_scale_;
    return stress;
}

std::span<const double> DFTB2::last_cm5_charges() const { return workspace_->cm5; }

void DFTB2::invalidate_results()
{
    clear_results_();
    workspace_->e_gb = workspace_->e_surface = 0.;
    e_disp_ = 0.;
    e_u_ = 0.;
    occupations_.clear();
    entropy_ = internal_energy_ = 0;
    last_dq_.clear();
    workspace_->cm5.clear();
    last_spin_.clear();
    last_shell_populations_.clear();
    last_stress_.fill(0.);
    stress_scale_ = 1.;
    scc_residual_ = 0.;
    mutable_scc_iterations_() = 0;
    mutable_outer_status().reset();
}

void DFTB2::accept_units(const Frame& frame)
{
    accept_results_(frame);
    stress_scale_ = internal::pressure_per_ev_a3(frame);
}

DFTB2::~DFTB2()
{
    try
    {
        if (attached_runtime_)
        {
            DFTB2::destroy_on(*attached_runtime_);
        }
        else
        {
            DFTB2::shutdown();
        }
    }
    catch (...) // NOLINT(bugprone-empty-catch): the Runtime released every component before it threw
    {
    }
}

// Each base takes only its own part of `other`.
// NOLINTNEXTLINE(bugprone-unsafe-to-allow-exceptions): a mounted method refuses the move
DFTB2::DFTB2(DFTB2&& other) noexcept(false)
    : cpu::Semiempirical(static_cast<cpu::Semiempirical&&>(other)),
      cpu::Driver<ATV::scc::Phase>(static_cast<cpu::Driver<ATV::scc::Phase>&&>(other)),
      SccControls(static_cast<SccControls&&>(other)), sk_set_(other.sk_set_), boundary_(other.boundary_),
      charge_(other.charge_), multiplicity_(other.multiplicity_),
      electronic_temperature_(other.electronic_temperature_), electric_field_(other.electric_field_),
      ewald_cutoff_(other.ewald_cutoff_), ewald_accuracy_(other.ewald_accuracy_), dispersion_(other.dispersion_),
      k_points_(other.k_points_), spin_w_ha_(std::move(other.spin_w_ha_)),
      shell_resolved_spin_(other.shell_resolved_spin_), shell_resolved_scc_(other.shell_resolved_scc_),
      last_shell_populations_(std::move(other.last_shell_populations_)), u_eff_(other.u_eff_),
      onsite_(std::move(other.onsite_)), workspace_(std::move(other.workspace_)),
      occupations_(std::move(other.occupations_)), entropy_(other.entropy_), internal_energy_(other.internal_energy_),
      e_band_(other.e_band_), e_scc_(other.e_scc_), e_rep_(other.e_rep_), e_disp_(other.e_disp_), e_u_(other.e_u_),
      scc_residual_(other.scc_residual_), last_stress_(other.last_stress_), stress_scale_(other.stress_scale_),
      last_dq_(std::move(other.last_dq_)), last_spin_(std::move(other.last_spin_))
{
    workspace_->owner = this;
}

BigInt DFTB2::run_nested_erased(cpu::Context& ctx, cpu::Frame& frame, BigInt budget)
{
    const ATV::detail::ScopeExit restore([this, old = workspace_->budget] { workspace_->budget = old; });
    workspace_->budget = ATV::detail::iteration_cap(budget);
    launch({ctx, frame, 0, 0, ctx.exec.forces_requested, ctx.exec.stress_requested});
    return last_scc_iterations();
}

void DFTB2::set_predictor(int order)
{
    if (order < 0)
        throw std::invalid_argument("ASPC order must be non-negative");
    const bool changed = predictor_order() != order;
    workspace_->weights = electronic::kolafa_aspc_weights(order + 2);
    if (changed)
        invalidate_results();
    reset_predictor();
    workspace_->prepare_predictor();
}

std::optional<int> DFTB2::predictor_order() const
{
    const auto& weights = workspace_->weights;
    return weights.empty() ? std::nullopt : std::optional<int>(static_cast<int>(weights.size()) - 2);
}

void DFTB2::reset_predictor() { workspace_->recorded = workspace_->next = 0; }

// Match the length conversion in units::convert exactly. The reciprocal table
// compares all nine entries with the solver cell, including after deformation.
Box DFTB2::Workspace::cell_in_angstrom(const Frame& frame)
{
    Box box = frame.box;
    if (units::has_frame_units(frame))
    {
        const auto run = units::PhysicalUnits::from_style(units::frame_profile(frame), units::reduced_reference(frame));
        const auto native = units::PhysicalUnits::from_style("electronic");
        const double scale = units::convert(1., run.length(), native.length());
        if (scale != 1.)
            box.scale_isotropic(scale);
    }
    return box;
}

void DFTB2::prepare_neighbor_cell(const Frame& frame) const
{
    workspace_->prepare_molecular_rows(&frame);
    if (sk_set_ != DftbSkSet::ThreeOb || boundary_ != DftbBoundary::lattice)
        return;
    if (!workspace_->gamma_3ob)
    {
        workspace_->prepare_spin(frame);
    }
    else
    {
        const auto box = Workspace::cell_in_angstrom(frame);
        workspace_->gamma_3ob->prepare_cell(box);
        workspace_->prepare_mesh_3ob(box);
    }
}

void DFTB2::Workspace::prepare_molecular_rows(const Frame* frame)
{
    // Setters can enable a correction between build and the next neighbor rebuild.
    if (frame)
        prepared_atoms = frame->nlocal();
    const int n = prepared_atoms;
    if (!owner->needs_molecular_scc_rows() && !owner->d4())
        return;
    if (n > 1 && n - 1 > std::numeric_limits<int>::max() / n)
        throw std::length_error("DFTB2: molecular NeighborList exceeds the pair index range");

    // A setter can enable shell SCC after build, even with rows already prepared for D4.
    // Each mio atom has at most s and p sites for both charge and spin.
    if (owner->shell_resolved_scc_)
    {
        const int sites = 2 * n;
        charge_offsets.reserve(n + 1);
        reference.reserve(sites);
        hubbard.reserve(sites);
        shell_dq.reserve(sites);
        owner->last_shell_populations_.reserve(sites);
        mixer.reserve(owner->multiplicity_ == 1 ? sites : 2 * sites, internal::gfn1_history_depth(sites));
    }
    if (molecular_rows.inum == n)
        return;
    auto& rows = molecular_rows;
    rows.ilist.resize(n);
    std::iota(rows.ilist.begin(), rows.ilist.end(), 0);
    rows.numneigh.assign(n, n - 1);
    rows.firstneigh.resize(n);
    for (int i = 0; i < n; ++i)
        rows.firstneigh[i] = i * (n - 1);
    rows.total_pairs = n * (n - 1);
    rows.neighbors.resize(rows.total_pairs);
    seen.resize(n);
    rows.inum = rows.n_rows = n;
}

const PairList* DFTB2::Workspace::project_molecular_rows(const LaunchContext* mounted)
{
    if (!mounted || (!owner->needs_molecular_scc_rows() && !owner->d4()))
        return nullptr;
    auto& partners = molecular_rows.neighbors;
    if (owner->shell_resolved_scc_)
    {
        internal::dftb2::molecular_partners<std::invalid_argument>(*mounted, partners, seen, "DFTB2 shell SCC");
    }
    else
    {
        internal::dftb2::molecular_partners(*mounted, partners, seen, "DFTB2");
    }
    return &molecular_rows;
}

void DFTB2::build_on(Runtime& rt)
{
    workspace_->prepare_molecular_rows(&rt.frame());
    workspace_->prepare_dispersion(rt.frame());
    workspace_->prepare_spin(rt.frame());
    cpu::Driver<ATV::scc::Phase>::build_on(rt);
}

void DFTB2::prepare(const BuildContext& ctx)
{
    workspace_->prepare_molecular_rows(&ctx.frame);
    workspace_->prepare_dispersion(ctx.frame);
    workspace_->prepare_spin(ctx.frame);
    cpu::Driver<ATV::scc::Phase>::build();
}

void DFTB2::build(const BuildContext& ctx)
{
    if (ctx.runtime.exec.runtime)
    {
        build_on(*ctx.runtime.exec.runtime);
    }
    else
    {
        prepare(ctx);
    }
    workspace_->prepare_force_3ob(ctx.frame);
}

void DFTB2::destroy(const DestroyContext& ctx)
{
    if (attached_runtime_)
        destroy_on(*ctx.runtime.exec.runtime);
}

ATV::electronic::EnergyResult DFTB2::calc_energy(Frame& frame)
{
    evaluate(frame, false, false, nullptr);
    return result_();
}

void DFTB2::calc_forces(Frame& frame) { evaluate(frame, true, false, nullptr); }

std::array<double, 6> DFTB2::calc_stress(Frame& frame)
{
    evaluate(frame, false, true, nullptr);
    return last_stress();
}

bool DFTB2::provides_system_stress() const
{
    return !onsite_ && (!has_hubbard_u() || (boundary_ == DftbBoundary::lattice && k_points_.is_gamma_only()));
}

void DFTB2::launch(const LaunchContext& ctx)
{
    evaluate(ctx.frame, ctx.forces_requested, ctx.stress_requested && provides_system_stress(), &ctx);
}

void DFTB2::evaluate(Frame& frame, bool forces, bool stress, const LaunchContext* mounted)
{
    // Conversion, preparation and publication may also fail outside the SCC solve.
    bool success = false;
    const ATV::detail::ScopeExit on_exit([&] {
        if (!success)
            invalidate_results();
    });
    const auto run = [&](Frame& native, const LaunchContext* ctx) {
        if (!ctx)
            workspace_->prepare_dispersion(native);
        const bool record = !ctx || !(ctx->runtime.exec.initializing_forces || ctx->runtime.exec.trial_evaluation);
        compute(native, forces, stress, record, ctx);
        publish(native, forces, stress, ctx != nullptr);
    };
    if (units::needs_conversion(frame, "electronic"))
    {
        units::evaluate_in(frame, "electronic", [&](Frame& native) {
            if (!mounted)
            {
                run(native, nullptr);
                return;
            }
            std::optional<Runtime::ScopedFrame> binding;
            if (mounted->runtime.exec.runtime)
                binding.emplace(*mounted->runtime.exec.runtime, native);
            const LaunchContext ctx{
                mounted->runtime,         native, mounted->stage, mounted->step, mounted->forces_requested,
                mounted->stress_requested};
            run(native, &ctx);
        });
        accept_units(frame);
    }
    else
    {
        run(frame, mounted);
    }
    success = true;
}

void DFTB2::publish(Frame& frame, bool forces, bool stress, bool accumulate) const
{
    auto& energy = frame.meta.get(kEnergy);
    auto& electronic = frame.meta.get(kEnergyElectronic);
    energy = (accumulate ? energy : 0.0) + energy_ev_();
    electronic = (accumulate ? electronic : 0.0) + energy_ev_() - e_disp_;
    auto charges = frame.span(kAtom_charge);
    for (int a = 0; a < frame.nlocal(); ++a)
        charges[a] = last_charges()[static_cast<std::size_t>(a)];
    if (forces)
    {
        const std::array output{frame.span(kAtom_fx), frame.span(kAtom_fy), frame.span(kAtom_fz)};
        for (int k = 0; k < 3; ++k)
        {
            for (int a = 0; a < frame.nlocal(); ++a)
                output[k][a] = (accumulate ? output[k][a] : 0.0) + workspace_->force[k][a];
        }
    }
    if (stress)
    {
        auto& virial = frame.meta.get(kStress);
        for (int k = 0; k < 6; ++k)
            virial[k] = (accumulate ? virial[k] : 0.0) + last_stress_[k] * frame.box.volume();
    }
}

void DFTB2::Workspace::predict()
{
    const auto depth = weights.size();
    const auto size = prediction.size();
    std::ranges::fill(prediction, 0.0);
    auto slot = next;
    for (double weight : weights)
    {
        slot = (slot + depth - 1) % depth;
        const auto* snapshot = history.data() + slot * size;
        for (std::size_t i = 0; i < size; ++i)
            prediction[i] += weight * snapshot[i];
    }
}

void DFTB2::Workspace::accept(const std::vector<double>& atomic_dq, const std::vector<double>& spins)
{
    const auto& dq = owner->shell_resolved_scc_ ? shell_dq : atomic_dq;
    std::ranges::copy(dq, accepted.begin());
    auto spin = accepted.begin() + static_cast<std::ptrdiff_t>(dq.size());
    if (spins.empty())
    {
        std::fill(spin, accepted.end(), 0.0);
    }
    else
    {
        std::ranges::copy(spins, spin);
    }
}

void DFTB2::Workspace::record(bool predicted)
{
    const auto depth = weights.size();
    const auto size = prediction.size();
    auto* dest = history.data() + next * size;
    if (predicted)
    {
        // Kolafa corrector, depth = K + 2. Blend directly into the ring.
        const double scf = static_cast<double>(depth) / (2 * depth - 1);
        const double pred = static_cast<double>(depth - 1) / (2 * depth - 1);
        for (std::size_t i = 0; i < size; ++i)
            dest[i] = scf * accepted[i] + pred * prediction[i];
    }
    else
    {
        std::ranges::copy(accepted, dest);
        ++recorded;
    }
    next = (next + 1) % depth;
}

void DFTB2::Workspace::require_finite(bool want_forces, bool want_stress) const
{
    if (!std::isfinite(owner->energy_ev_()))
        throw std::runtime_error("DFTB2: non-finite total energy");
    for (double q : owner->last_dq_)
    {
        if (!std::isfinite(q))
            throw std::runtime_error("DFTB2: non-finite charge");
    }
    for (double q : cm5)
    {
        if (!std::isfinite(q))
            throw std::runtime_error("DFTB2: non-finite CM5 charge");
    }
    if (want_forces)
    {
        for (const auto& component : force)
        {
            for (double value : component)
            {
                if (!std::isfinite(value))
                    throw std::runtime_error("DFTB2: non-finite force");
            }
        }
    }
    if (want_stress)
    {
        for (double value : owner->last_stress_)
        {
            if (!std::isfinite(value))
                throw std::runtime_error("DFTB2: non-finite stress");
        }
    }
}

namespace
{
double checked_extent(const Frame& f)
{
    if (f.nlocal() < 1)
        throw std::invalid_argument("DFTB2: empty frame");
    double extent = 0.;
    const std::array coordinates{f.span(kAtom_x), f.span(kAtom_y), f.span(kAtom_z)};
    for (const auto& component : coordinates)
    {
        for (int a = 0; a < f.nlocal(); ++a)
        {
            if (!std::isfinite(component[a]))
                throw std::invalid_argument("DFTB2: non-finite coordinate");
            extent = std::max<double>(extent, std::abs(component[a]));
        }
    }
    return extent;
}

// The molecular Coulomb terms need every atom, even beyond the SK cutoffs.
// Share one full list on unwrapped positions, separate from periodic images.
class MolecularRows
{
  public:
    MolecularRows(bool needed, const Frame& frame, const LaunchContext* mounted) : context_(mounted)
    {
        if (!needed || mounted)
            return;
        const int n = frame.nlocal();
        Frame positions(n);
        positions.box = Box{};
        double diameter2 = 0.;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            const auto* column = frame.span(key).data();
            std::copy_n(column, n, positions.span(key).data());
            const auto [lo, hi] = std::minmax_element(column, column + n);
            const double span = static_cast<double>(*hi) - *lo;
            diameter2 += span * span;
        }
        provider_.emplace(std::sqrt(diameter2) * 1.001 + .01, .01);
        snapshot_.emplace(positions, *provider_);
        context_ = &local_.emplace(snapshot_->context());
    }

    [[nodiscard]] const LaunchContext* context() const { return context_; }
    [[nodiscard]] const PairList* list() const { return context_ ? context_->runtime.md.full_pair_list : nullptr; }

  private:
    std::optional<NeighborList<>> provider_;
    std::optional<FramePairs> snapshot_;
    std::optional<LaunchContext> local_;
    const LaunchContext* context_;
};

// Both sums borrow the same list. A standalone snapshot owns the wrapped
// positions and their images until the last dispersion derivative is read.
class PeriodicRows
{
  public:
    PeriodicRows(const NeighborConsumer& method, const Frame& frame, double extent, const LaunchContext* mounted)
        : reach_(method.neighbor_cutoff()), context_(mounted)
    {
        if (reach_ == 0.)
            return;
        if (!mounted)
        {
            // Pad only the candidate radius because the cell list has a strict distance bound.
            const double pad = 16 * std::numeric_limits<StorageReal>::epsilon() * std::max(reach_, extent);
            snapshot_.emplace(frame, reach_ + pad, NeighborListMode::Full);
            context_ = &local_.emplace(snapshot_->context());
            return;
        }
        // ScopedFrame converts coordinates but the list retains the parent's length unit.
        const auto& runtime = mounted->runtime;
        const auto* parent = runtime.exec.inherited_units;
        reach_ = method.cutoff_conversion(parent ? *parent : runtime.units)(reach_);
        const auto* list = runtime.md.full_pair_list;
        if (!list || !(list->cutoff >= reach_))
            throw std::runtime_error("DFTB2 requires a full NeighborList covering its cutoff");
    }
    [[nodiscard]] const LaunchContext* context() const { return context_; }
    [[nodiscard]] double reach() const { return reach_; }

  private:
    double reach_;
    const LaunchContext* context_;
    std::optional<FramePairs> snapshot_;
    std::optional<LaunchContext> local_;
};
} // namespace

void DFTB2::compute(Frame& f, bool want_forces, bool want_stress, bool history_step, const LaunchContext* mounted)
{
    Runtime* host = mounted ? mounted->runtime.exec.runtime : nullptr;
    // A cluster has no lattice sums that would find the wrapped half of a molecule.
    std::optional<cpu::internal::OpenPositions> open;
    if (boundary_ == DftbBoundary::cluster)
        open.emplace(f);
    occupations_.clear();
    entropy_ = internal_energy_ = 0;
    mutable_outer_status().reset();
    for (auto& component : workspace_->force)
        component.assign(static_cast<std::size_t>(f.nlocal()), 0.0);
    const double extent = checked_extent(f);

    const bool any_u = has_hubbard_u();
    const bool multi_k = !k_points_.is_gamma_only();
    if (onsite_ && want_stress)
        throw std::invalid_argument("DFTB2: on-site correction does not support stress");
    if (any_u && want_stress && !provides_system_stress())
        throw std::runtime_error("DFTB2+U: stress needs boundary=lattice at Gamma");

    last_stress_.fill(0.0);
    e_u_ = 0.0;
    const bool lattice_bc = boundary_ == DftbBoundary::lattice;

    // ∂E_U/∂R needs the charge response, so +U takes its forces from
    // differences of the total energy and not from the SCC gradient.
    const bool scc_forces = want_forces && !any_u;

    EnergyTerms terms;

    // ── ASPC charge guess ────────────────────────────────────────────────
    // The state vector is [Δq, m] — the same concatenation ChargeMixer mixes,
    // so the closed-shell case simply carries a zero spin half.
    const int n_at_launch = f.nlocal();
    const auto species = f.span(kAtom_atomic_number);
    const auto& prepared = workspace_->spin_species;
    if (!host || prepared.size() != static_cast<std::size_t>(n_at_launch) ||
        !std::equal(prepared.begin(), prepared.end(), species.data()))
        workspace_->prepare_spin(f);
    const auto& shells = workspace_->shells;
    const auto& spin_w_ev = workspace_->atomic_w;
    auto& w = *workspace_;
    const auto depth = w.weights.size();
    const bool record = (depth > 0) && history_step;
    const bool same_identity = record && (w.recorded > 0) &&
                               w.predictor_species.size() == static_cast<std::size_t>(n_at_launch) &&
                               std::equal(w.predictor_species.begin(), w.predictor_species.end(), species.data());
    const bool warm = same_identity && w.recorded == depth;
    if (warm)
        w.predict();
    const double* guess_dq = warm ? w.prediction.data() : nullptr;
    const double* guess_spin = warm ? guess_dq + w.charge_count() : nullptr;

    const bool molecular_scc = needs_molecular_scc_rows();
    const MolecularRows molecule(molecular_scc || w.solvent, f, mounted);
    const PairList* partners = w.project_molecular_rows(mounted);
    if (w.solvent)
        w.reaction.prepare(f, *w.solvent, molecule.context(), partners);
    if (!mounted)
        partners = molecule.list();
    const auto* neighbors = molecular_scc ? partners : nullptr;
    const PeriodicRows rows(*this, f, extent, mounted);
    if (sk_set_ == DftbSkSet::ThreeOb)
    {
        std::optional<internal::DftbImages> images;
        if (lattice_bc)
            images.emplace(*rows.context(), rows.reach());
        if ((want_forces || want_stress) && !host)
            w.prepare_force_3ob(f);
        set_energy_ev_(workspace_->launch_3ob(f, tol(), max_iter(), mix_beta(), scc_forces, want_stress, last_dq_,
                                              last_stress_, scc_residual_, mutable_scc_iterations_(), terms, host,
                                              images ? &*images : nullptr, guess_dq, neighbors));
    }
    else
    {
        set_energy_ev_(workspace_->launch_mio(
            f, tol(), max_iter(), mix_beta(), scc_forces, want_stress, charge_, multiplicity_, k_points_, lattice_bc,
            ewald_cutoff_, ewald_accuracy_, guess_dq, guess_spin, spin_w_ev, last_dq_, last_spin_, last_stress_,
            scc_residual_, mutable_scc_iterations_(), terms, host, nullptr, neighbors));
    }
    w.add_solvation(f, want_forces, want_stress);
    // Keep the accepted predictor input independent of displaced +U probes.
    if (record)
    {
        w.accept(last_dq_, shells ? w.shell_in : last_spin_);
    }
    e_band_ = terms.band;
    e_scc_ = terms.scc;
    e_rep_ = terms.repulsive;

    // Hubbard U (Dudarev equal-filling on atomic Mulliken n) — post-SCC
    // additive.
    if (any_u)
    {
        e_u_ = w.hubbard_energy(f, last_dq_);
        set_energy_ev_(energy_ev_() + e_u_);
        if (want_forces)
            w.hubbard_forces(f, spin_w_ev, host, neighbors);
    }

    mutable_charges_().resize(last_dq_.size());
    std::ranges::transform(last_dq_, mutable_charges_().begin(), std::negate{});
    if (!lattice_bc)
    {
        w.cm5.resize(last_dq_.size());
        internal::dftb2::cm5_charges(f, w.spin_species, last_charges(), w.cm5);
    }

    if (d3() && d3()->periodic)
        open.reset(); // Mounted image displacements use wrapped owned rows.
    e_disp_ = w.finish_dispersion(f, want_forces, want_stress, rows.context(), partners);
    set_energy_ev_(energy_ev_() + e_disp_);
    internal_energy_ = energy_ev_();
    if (w.periodic_filling)
    {
        entropy_ = w.periodic_filling->entropy();
        set_energy_ev_(internal_energy_ - electronic_temperature_ * units::kB_ev_per_k * entropy_);
        occupations_ = w.periodic_filling->occupations();
    }
    else if (w.filling)
    {
        entropy_ = w.filling->entropy();
        set_energy_ev_(energy_ev_() - w.filling->ts_eh() * units::kHartreeInEv);
        occupations_ = w.filling->occupations();
    }
    else if (!multi_k && multiplicity_ == 1)
    {
        occupations_.assign(w.eps.size(), 0.);
        std::fill_n(occupations_.begin(), w.pairs, 2.);
    }
    w.require_finite(want_forces, want_stress);
    // Record the converged state for the next launch. On a warm step the
    // corrector output is what goes in — recording the raw SCC result would
    // throw away the time-reversibility the corrector buys.
    if (record)
    {
        if (!same_identity)
        {
            reset_predictor();
            w.predictor_species.assign(species.data(), species.data() + n_at_launch);
        }
        w.record(warm);
    }

    accept_units(f);
}

} // namespace ATV::cpu::semiempirical
