/// @file src/cpu/semiempirical/gfn2_results.cpp
/// @brief GFN2-xTB publication of converged results to the method and Frame.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "gfn2_evaluation.h"
#include <numeric>
#include <optional>
#include <stdexcept>

namespace ATV::cpu::semiempirical
{
double GFN2::last_electron_count() const { return std::accumulate(occupations_.begin(), occupations_.end(), 0.); }

void GFN2::clear_results_()
{
    Semiempirical::clear_results_();
    mutable_scc_iterations_() = 0;
    occupations_.clear();
    entropy_ = 0.;
    scc_residual_ = 0.;
}

void GFN2::launch(const LaunchContext& ctx)
{
    clear_results_();
    std::optional<cpu::internal::OpenPositions> open;
    if (!provides_system_stress())
        open.emplace(ctx.frame);

    auto& f = ctx.frame;
    if (f.nlocal() < 1)
        throw std::invalid_argument("GFN2: empty frame");

    if (!evaluation_)
        throw std::logic_error("GFN2: build before launch");
    const auto out = evaluation_->run(ctx);
    occupations_ = evaluation_->occupations;
    entropy_ = evaluation_->entropy;
    internal_energy_ = out.energy_eh * units::kHartreeInEv;
    set_energy_ev_((out.energy_eh - evaluation_->width_eh * entropy_) * units::kHartreeInEv);
    scc_residual_ = out.residual;
    mutable_scc_iterations_() = out.iterations;
    mutable_charges_() = output_.q;
    accept_results_(f);
    f.meta.get(kEnergy) += last_energy();
    f.meta.get(kEnergyElectronic) += last_energy();
    StorageReal* qcol = f.span(kAtom_charge);
    const int n = f.nlocal();
    for (int a = 0; a < n; ++a)
        qcol[a] = static_cast<StorageReal>(last_charges()[static_cast<std::size_t>(a)] * evaluation_->charge_scale);
    if (ctx.stress_requested && provides_system_stress())
    {
        auto& virial = f.meta.get(kStress);
        for (int k = 0; k < 6; ++k)
            virial[k] -= in_frame_units_(out.strain[k] * units::kHartreeInEv);
    }
    if (ctx.forces_requested)
    {
        AccReal* fx = f.span(kAtom_fx);
        AccReal* fy = f.span(kAtom_fy);
        AccReal* fz = f.span(kAtom_fz);
        const double fac = units::kHartreePerBohrInEvPerAngstrom * evaluation_->force_scale;
        for (int a = 0; a < n; ++a)
        {
            fx[a] += static_cast<AccReal>(-out.grad[static_cast<std::size_t>(a)][0] * fac);
            fy[a] += static_cast<AccReal>(-out.grad[static_cast<std::size_t>(a)][1] * fac);
            fz[a] += static_cast<AccReal>(-out.grad[static_cast<std::size_t>(a)][2] * fac);
        }
    }
}
} // namespace ATV::cpu::semiempirical
