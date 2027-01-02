/// @file src/cpu/semiempirical/dftb2_results.cpp
/// @brief DFTB2 result validation, unit conversion and publication to the Frame.
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "dftb2_workspace.h"
#include "result_units.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <span>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"

namespace ATV::cpu::semiempirical
{
double DFTB2::last_electron_count() const { return workspace_ ? workspace_->electron_count : 0.; }

std::array<double, 6> DFTB2::last_stress() const
{
    auto stress = last_stress_;
    for (double& value : stress)
        value *= stress_scale_;
    return stress;
}

std::span<const double> DFTB2::last_cm5_charges() const { return workspace_->cm5; }

void DFTB2::invalidate_results() noexcept
{
    workspace_->band_frame.reset();
    Semiempirical::clear_results_();
    e_exchange_ = 0.;
    gap_.reset();
    workspace_->electron_count = 0.;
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

void DFTB2::publish(Frame& frame, bool forces, bool stress, bool accumulate)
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

    // At 0 K the filling fixes N_alpha - N_beta = multiplicity - 1 even
    // when individual occupations are omitted from the converged result.
    if (electronic_temperature_ == 0)
    {
        workspace_->electron_count = 2. * workspace_->pairs - (multiplicity_ - 1);
    }
    else if (workspace_->periodic_filling)
    {
        workspace_->electron_count = workspace_->periodic_filling->electron_count();
    }
    else
    {
        workspace_->electron_count = std::accumulate(occupations_.begin(), occupations_.end(), 0.);
    }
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

} // namespace ATV::cpu::semiempirical
