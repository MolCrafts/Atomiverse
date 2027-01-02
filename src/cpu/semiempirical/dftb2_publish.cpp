/// @file src/cpu/semiempirical/dftb2_publish.cpp
/// @brief Publication of DFTB2 results to the Frame and electron counting.
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "dftb2_workspace.h"

#include <array>
#include <cstddef>
#include <numeric>

#include "atomiverse/core/frame_schema.h"

namespace ATV::cpu::semiempirical
{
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

} // namespace ATV::cpu::semiempirical
