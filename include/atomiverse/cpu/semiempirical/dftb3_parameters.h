/// @file cpu/semiempirical/dftb3_parameters.h
/// @brief Construction and parameter access for DFTB3.
#pragma once

#include "atomiverse/cpu/semiempirical/dftb3_method.h"

namespace ATV::cpu::semiempirical
{

inline DFTB3::DFTB3(DftbSkSet sk_set)
    : DFTB3(sk_set, sk_set == DftbSkSet::MioSketch ? DftbBoundary::lattice : DftbBoundary::cluster)
{
}

inline DFTB3::DFTB3(DftbSkSet sk_set, DftbBoundary boundary)
    : SccControls("DFTB3", 50, sk_set == DftbSkSet::ThreeOb ? 0.65 : 0.3), sk_set_(sk_set), boundary_(boundary)
{
    if (sk_set == DftbSkSet::ThreeOb)
        hydrogen_damping_ = 4.0;
    if ((boundary != DftbBoundary::cluster && boundary != DftbBoundary::lattice) ||
        (sk_set == DftbSkSet::MioSketch && boundary != DftbBoundary::lattice))
        throw std::invalid_argument("DFTB3: unsupported boundary for SK set");
}

inline DftbSkSet DFTB3::sk_set() const { return sk_set_; }

inline DftbBoundary DFTB3::boundary() const { return boundary_; }

inline std::optional<double> DFTB3::hydrogen_damping() const { return hydrogen_damping_; }

inline const std::optional<std::array<double, 96>>& DFTB3::hubbard_du_ha() const { return hubbard_du_ha_; }

} // namespace ATV::cpu::semiempirical
