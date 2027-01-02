/// @brief Pairwise distance directed Gaussian contribution to NDDO core repulsion.
#pragma once
#include "atomiverse/semiempirical/am1_parameters.h"
#include <cmath>

namespace ATV::cpu::semiempirical::internal
{
// Repasky, Chandrasekhar and Jorgensen (2002): two distances per
// element give four Gaussians per pair. The amplitudes are weighted by
// valence populations. The width is 10 A^-2 and the result is in eV.
template <class Scalar>
Scalar pddg_repulsion_ev(const ATV::semiempirical::AM1Parameter& a, const ATV::semiempirical::AM1Parameter& b,
                         Scalar distance)
{
    using std::exp;
    Scalar sum = 0.;
    for (int i = 0; i < 2; ++i)
    {
        for (int j = 0; j < 2; ++j)
        {
            const Scalar dr = distance - (a.pddg_distance[i] + b.pddg_distance[j]);
            const double weight = a.core_charge * a.pddg_amplitude[i] + b.core_charge * b.pddg_amplitude[j];
            sum += weight * exp(-10. * dr * dr);
        }
    }
    return sum / (a.core_charge + b.core_charge);
}
} // namespace ATV::cpu::semiempirical::internal
