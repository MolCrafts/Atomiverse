#pragma once
#include "atomiverse/cpu/semiempirical/basis_data/gfn1_tables.h"
#include "xtb_basis.h"
#include <algorithm>

namespace ATV::cpu::semiempirical::internal::basis
{
using namespace basis_data;
inline const Gfn1Element& element_row(int z)
{
    for (const auto& kGfn1Element : kGfn1Elements)
    {
        if (kGfn1Element.z == z)
            return kGfn1Element;
    }
    throw std::runtime_error("GFN1: unsupported element Z=" + std::to_string(z) +
                             " (tables cover H/B/C/N/O/F/Si/P/S/Cl/Br/I only; add a row to "
                             "basis_data/gfn1_tables.h)");
}

inline double kshell(int la, int lb)
{
    if ((la == 0 && lb == 1) || (la == 1 && lb == 0))
        return kGfn1Ksp;
    constexpr double factors[] = {kGfn1Ks, kGfn1Kp, kGfn1Kd};
    if (la < 0 || la > 2 || lb < 0 || lb > 2)
        throw std::invalid_argument("GFN1: expected s, p or d shells");
    return 0.5 * (factors[la] + factors[lb]);
}

inline double hscale_pair(const Gfn1Element& ea, int ish, const Gfn1Element& eb, int jsh)
{
    const bool va = ea.valence[ish];
    const bool vb = eb.valence[jsh];
    const int la = ea.ang[ish];
    const int lb = eb.ang[jsh];
    if (va && vb)
    {
        const double den = (ea.en - eb.en) * (ea.en - eb.en);
        double kpair = 1.0;
        const auto [first, second] = std::minmax(ea.z, eb.z);
        for (const auto& pair : kGfn1Pairs)
        {
            if (first == pair.first && second == pair.second)
            {
                kpair = pair.scale;
                break;
            }
        }
        const double km = kpair * kshell(la, lb);
        return km * (1.0 + kGfn1KEn * den);
    }
    if (va && !vb)
        return 0.5 * (kshell(la, la) + kGfn1Kdiff);
    if (!va && vb)
        return 0.5 * (kshell(lb, lb) + kGfn1Kdiff);
    return kGfn1Kdiff;
}

} // namespace ATV::cpu::semiempirical::internal::basis
