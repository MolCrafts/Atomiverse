/// @brief Pack 3ob in the same channel-major layout as mio.
#pragma once
#include "atomiverse/cpu/semiempirical/basis_data/dftb_3ob_tables.h"
#include "dftb_pairs.cuh"

namespace ATV::cuda::semiempirical::internal::sk
{
inline void pack_threeob(std::vector<Table>& index, std::vector<double>& packed)
{
    for (const auto& t : kDftb3obPairs)
    {
        index[t.z_a * 9 + t.z_b] = {
            static_cast<int>(packed.size()), t.n_grid, t.n_rep_int, t.grid, t.rep_cutoff, t.rep_a1, t.rep_a2, t.rep_a3};
        using Point = Dftb3obSkPoint;
        for (auto channel : {&Point::h_ss, &Point::h_sp, &Point::h_pps, &Point::h_ppp, &Point::s_ss, &Point::s_sp,
                             &Point::s_pps, &Point::s_ppp})
        {
            for (int k = 0; k < t.n_grid; ++k)
                packed.push_back(t.sk[k].*channel);
        }
        for (int k = 0; k < t.n_rep_int; ++k)
            packed.push_back(t.rep_int[k * 8]);
        for (int k = 0; k < t.n_rep_int; ++k)
        {
            const auto* c = t.rep_int + 8 * k + 2;
            packed.insert(packed.end(), c, c + (k + 1 == t.n_rep_int ? 6 : 4));
        }
    }
}
} // namespace ATV::cuda::semiempirical::internal::sk
