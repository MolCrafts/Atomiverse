/// @file cpu/planewave/internal/kpoint.cpp
/// @brief Monkhorst-Pack k-point mesh implementation.

#include "atomiverse/cpu/planewave/internal/kpoint.h"

namespace ATV::cpu::pw::internal
{

KPointGrid generate_mp_mesh(int nk1, int nk2, int nk3, AccReal shift1, AccReal shift2, AccReal shift3)
{
    KPointGrid kg;
    int nk = nk1 * nk2 * nk3;
    kg.kpoints.reserve(nk);
    kg.weights.resize(nk, static_cast<AccReal>(1) / static_cast<AccReal>(nk));

    AccReal dn1 = static_cast<AccReal>(1) / static_cast<AccReal>(nk1);
    AccReal dn2 = static_cast<AccReal>(1) / static_cast<AccReal>(nk2);
    AccReal dn3 = static_cast<AccReal>(1) / static_cast<AccReal>(nk3);
    for (int i = 0; i < nk1; ++i)
    {
        for (int j = 0; j < nk2; ++j)
        {
            for (int k = 0; k < nk3; ++k)
            {
                kg.kpoints.emplace_back((static_cast<AccReal>(i) + shift1) * dn1,
                                        (static_cast<AccReal>(j) + shift2) * dn2,
                                        (static_cast<AccReal>(k) + shift3) * dn3);
            }
        }
    }
    return kg;
}

} // namespace ATV::cpu::pw::internal
