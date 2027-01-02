/// @file src/cpu/semiempirical/dftb2_populations.cpp
/// @brief Convert converged DFTB2 populations to net charges, occupations and free energy.
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "dftb2_cm5.h"
#include "dftb2_workspace.h"

#include <algorithm>
#include <functional>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"

namespace ATV::cpu::semiempirical
{
void DFTB2::finish_charges(const Frame& f, const PairList* neighbors)
{
    auto& w = *workspace_;
    mutable_charges_().resize(last_dq_.size());
    std::ranges::transform(last_dq_, mutable_charges_().begin(), std::negate{});
    if (neighbors)
    {
        // Save the continuous geometry in Å before restoring the caller's images and units.
        // Charge derivatives and electrostatic potential samples share this snapshot.
        if (!w.molecular_frame.has_value())
            throw std::logic_error("DFTB2: molecular geometry storage was not prepared");
        auto& snapshot = *w.molecular_frame;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            std::copy_n(f.span(key).data(), f.nlocal(), snapshot.span(key).data());
        std::copy_n(f.span(kAtom_atomic_number).data(), f.nlocal(), snapshot.span(kAtom_atomic_number).data());
        w.cm5.resize(last_dq_.size());
        internal::dftb2::cm5_charges(f, w.spin_species, last_charges(), w.cm5, *neighbors);
    }
}

void DFTB2::finish_filling(bool multi_k)
{
    const auto& w = *workspace_;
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
}

} // namespace ATV::cpu::semiempirical
