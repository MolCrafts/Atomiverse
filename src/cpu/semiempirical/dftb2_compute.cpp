/// @file src/cpu/semiempirical/dftb2_compute.cpp
/// @brief DFTB2 evaluation with molecular and periodic neighbor lists.
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "dftb2_workspace.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"

namespace ATV::cpu::semiempirical
{
using internal::dftb2::EnergyTerms;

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
    workspace_->band_frame.reset();
    Runtime* host = mounted ? mounted->runtime.exec.runtime : nullptr;
    // A cluster has no lattice sums that would find the wrapped half of a molecule.
    std::optional<cpu::internal::OpenPositions> open;
    if (boundary_ == DftbBoundary::cluster)
        open.emplace(f);
    occupations_.clear();
    entropy_ = internal_energy_ = 0;
    bool success = false;
    const ATV::detail::ScopeExit on_exit([&] {
        if (!success)
            invalidate_results();
    });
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

    const bool molecular_scc = shell_resolved_scc_ || (sk_set_ == DftbSkSet::ThreeOb && multiplicity_ > 1);
    const MolecularRows molecule(molecular_scc || w.solvent, f, mounted);
    if (w.solvent)
        w.reaction.prepare(f, *w.solvent, molecule.context());
    const auto* neighbors = molecular_scc ? molecule.list() : nullptr;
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

    if (d3() && d3()->periodic)
        open.reset(); // Mounted image displacements use wrapped owned rows.
    e_disp_ = w.finish_dispersion(f, want_forces, want_stress, d4() ? molecule.context() : rows.context());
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
    else if (!w.spin_occupations.empty())
    {
        entropy_ = w.spin_entropy;
        occupations_ = w.spin_occupations;
        set_energy_ev_(internal_energy_ - electronic_temperature_ * units::kB_ev_per_k * entropy_);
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

    mutable_charges_().resize(last_dq_.size());
    std::ranges::transform(last_dq_, mutable_charges_().begin(), std::negate{});
    accept_units(f);
    // At 0 K the filling fixes N_alpha - N_beta = multiplicity - 1 even
    // when no individual occupations are retained for the converged state.
    if (electronic_temperature_ == 0)
        w.electron_count = 2. * w.pairs - (multiplicity_ - 1);
    else if (w.periodic_filling)
        w.electron_count = w.periodic_filling->electron_count();
    else
        w.electron_count = std::accumulate(occupations_.begin(), occupations_.end(), 0.);
    success = true;
}

} // namespace ATV::cpu::semiempirical
