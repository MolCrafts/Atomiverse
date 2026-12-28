#pragma once
#include "atomiverse/cpu/semiempirical/basis_data/gfn1_tables.h"
#include "xtb_basis.h"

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
                             " (static organic tables cover H/C/N/O only; add a row to "
                             "basis_data/gfn1_tables.h)");
}

inline double kshell(int la, int lb)
{
    if ((la == 0 && lb == 1) || (la == 1 && lb == 0))
        return kGfn1Ksp;
    const double ka = (la == 0) ? kGfn1Ks : kGfn1Kp;
    const double kb = (lb == 0) ? kGfn1Ks : kGfn1Kp;
    return 0.5 * (ka + kb);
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
        if (ea.z == 1 && eb.z == 1)
        {
            kpair = kGfn1KHH;
        }
        else if ((ea.z == 1 && eb.z == 7) || (ea.z == 7 && eb.z == 1))
        {
            kpair = kGfn1KNH;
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
