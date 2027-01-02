#pragma once
#include "atomiverse/cpu/semiempirical/basis_data/ipea_tables.h"
#include <array>
#include <stdexcept>
#include <string>

namespace ATV::cpu::semiempirical::internal::ipea_basis
{
using namespace basis_data;
inline const IpeaElement& element_row(int z)
{
    for (const auto& kIpeaElement : kIpeaElements)
    {
        if (kIpeaElement.z == z)
            return kIpeaElement;
    }
    throw std::runtime_error("IPEA: unsupported element Z=" + std::to_string(z) +
                             ". Use H/B/C/N/O/F/Si/P/S/Cl/Br/I or extend basis_data/ipea_tables.h.");
}

inline double kshell(int la, int lb)
{
    if ((la == 0 && lb == 1) || (la == 1 && lb == 0))
        return kIpeaKsp;
    constexpr std::array factors{kIpeaKs, kIpeaKp, kIpeaKd};
    return 0.5 * (factors.at(la) + factors.at(lb));
}

inline double hscale_pair(const IpeaElement& ea, int ish, const IpeaElement& eb, int jsh)
{
    const bool va = ea.valence[ish];
    const bool vb = eb.valence[jsh];
    const int la = ea.ang[ish];
    const int lb = eb.ang[jsh];
    if (va && vb)
    {
        const double den = (ea.en - eb.en) * (ea.en - eb.en);
        return kshell(la, lb) * (1.0 + kIpeaKEn * den);
    }
    if (va && !vb)
        return 0.5 * (kshell(la, la) + kIpeaKdiff);
    if (!va && vb)
        return 0.5 * (kshell(lb, lb) + kIpeaKdiff);
    return kIpeaKdiff;
}

} // namespace ATV::cpu::semiempirical::internal::ipea_basis
