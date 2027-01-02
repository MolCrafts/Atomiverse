/// @file cpu/semiempirical/gfn1_alpb.cpp
/// @brief GFN1 charge transfer for ALPB and GBSA, Marenich et al., JCTC 8, 527 (2012).
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/semiempirical/basis_data/gfn1_tables.h"
#include "atomiverse/cpu/semiempirical/basis_data/stda_xtb_tables.h"
#include "gfn_born.h"
#include <cmath>

namespace ATV::cpu::semiempirical::internal
{
double GfnBorn::cm5_transfer(int a, int b, double r)
{
    constexpr double atomic[] = {.0056, -.0446, -.1072, -.0802, -.0756, -.0565};
    const double coefficient = a < 4 && b < 4 ? basis_data::kStdaCm5[a][b] : atomic[a] - atomic[b];
    const auto& elements = basis_data::kGfn1Elements;
    return coefficient * std::exp(-cm5_decay * (r - units::kAngstromInBohr * (elements[a].rad + elements[b].rad)));
}

std::span<const double> GfnBorn::potential(std::span<const double> excess)
{
    for (std::size_t i = 0; i < sites_.size(); ++i)
        sites_[i].charge = sites_[i].cm5 - excess[i];
    contract();
    return potential_;
}

double GfnBorn::energy(std::span<const double> excess)
{
    potential(excess);
    return free_energy();
}
} // namespace ATV::cpu::semiempirical::internal
