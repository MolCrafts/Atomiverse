/// @file src/cpu/semiempirical/dftb2_compute.cpp
/// @brief DFTB2 evaluation with molecular and periodic neighbor lists.
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "dftb2_periodic_rows.h"
#include "dftb2_predictor_step.h"
#include "dftb2_validation.h"
#include "dftb2_workspace.h"

#include <cstddef>
#include <optional>

#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "dftb_molecular_rows.h"

namespace ATV::cpu::semiempirical
{
using internal::dftb2::EnergyTerms;

const PairList* DFTB2::Workspace::molecular_neighbors(const LaunchContext* mounted, const PairList* standalone)
{
    if (owner->boundary_ == DftbBoundary::lattice)
        return nullptr;
    if (!mounted)
        return standalone;

    // Missing coverage is a parameter error for molecular mio and a runtime
    // error for the solvent and 3ob evaluators.
    if (owner->sk_set_ == DftbSkSet::MioSketch && !solvent)
    {
        internal::MolecularRows::resolve<std::invalid_argument>(*mounted, molecular_pairs);
    }
    else
    {
        internal::MolecularRows::resolve(*mounted, molecular_pairs);
    }
    return &molecular_pairs;
}

void DFTB2::compute(Frame& f, bool want_forces, bool want_stress, bool history_step, const LaunchContext* mounted)
{
    workspace_->band_frame.reset();
    point_charge_forces_.clear();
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
    const double extent = internal::dftb2::checked_extent(f);

    const bool any_u = has_hubbard_u();
    internal::dftb2::require_derivatives(*this, want_forces, want_stress, any_u);
    const bool multi_k = !k_points_.is_gamma_only();

    last_stress_.fill(0.0);
    e_u_ = 0.0;
    const bool lattice_bc = boundary_ == DftbBoundary::lattice;

    // ∂E_U/∂R needs the charge response, so +U takes its forces from
    // differences of the total energy and not from the SCC gradient.
    const bool scc_forces = want_forces && !any_u;

    EnergyTerms terms;
    const internal::dftb2::ScfOutput output{
        last_dq_, last_spin_, last_stress_, scc_residual_, mutable_scc_iterations_(), terms};

    auto& w = *workspace_;
    const PredictorStep predictor(w, f, mounted, history_step);
    const double* guess = predictor.guess();

    if (lattice_bc && onsite_ &&
        (f.box.periodic() != std::array{true, true, true} || !(f.box.volume() > 0.) || !std::isfinite(f.box.volume())))
        throw std::invalid_argument("DFTB2: on-site correction needs a fully periodic cell of finite positive volume");
    const internal::dftb2::PeriodicRows rows(*this, f, extent, mounted);
    const internal::MolecularRows molecule(!lattice_bc && mounted == nullptr, f, nullptr);
    const PairList* neighbors = w.molecular_neighbors(mounted, molecule.list());
    if (w.solvent)
        w.reaction.prepare(f, *w.solvent, neighbors);
    if ((want_forces || want_stress) && !host)
        w.prepare_force(f);
    std::optional<internal::DftbImages> images;
    if (lattice_bc && (sk_set_ == DftbSkSet::ThreeOb || onsite_))
        images.emplace(*rows.context(), rows.reach());
    if (sk_set_ != DftbSkSet::MioSketch)
    {
        set_energy_ev_(
            w.launch_3ob(f, scc_forces, want_stress, guess, output, host, images ? &*images : nullptr, neighbors));
    }
    else
    {
        set_energy_ev_(w.launch_mio(f, scc_forces, want_stress, guess, output, host, neighbors, nullptr,
                                    images ? &*images : nullptr));
    }
    w.add_solvation(f, want_forces, want_stress);
    predictor.accept();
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
            w.hubbard_forces(f, host, neighbors);
    }

    finish_charges(f, neighbors);

    if (d3() && d3()->periodic)
        open.reset(); // Mounted image displacements use wrapped owned rows.
    e_disp_ = w.finish_dispersion(f, want_forces, want_stress, rows.context(), neighbors);
    set_energy_ev_(energy_ev_() + e_disp_);
    finish_filling(multi_k);
    w.require_finite(want_forces, want_stress);
    predictor.record();

    accept_units(f);
}

} // namespace ATV::cpu::semiempirical
