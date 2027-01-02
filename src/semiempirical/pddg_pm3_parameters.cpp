/// @file src/semiempirical/pddg_pm3_parameters.cpp
/// @brief Repasky, Chandrasekhar and Jorgensen, J. Comput. Chem. 23,
/// 1601-1622 (2002), original PDDG/PM3 fit for H, C, N and O.
#include "pddg_pm3_parameters.h"
#include "nddo_pddg_parameters.h"

namespace ATV::semiempirical::internal
{
const AM1Parameter* pddg_pm3_parameter(int z) noexcept
{
    // One-center two-electron integrals and valence shells are unchanged
    // from PM3. Both Gaussian sets and the isolated-atom energy are refitted.
    static const auto rows = [] {
        std::array<AM1Parameter, 4> table{{
            {.atomic_number = 1,
             .symbol = "H",
             .uss = -12.893272003385,
             .betas = -6.1526542062173,
             .zs = 0.97278550084430,
             .alp = 3.38168610300700,
             .gss = 14.794208,
             .ios = 1,
             .n_orbitals = 1,
             .core_charge = 1,
             .principal_s = 1,
             .eisol = -13.120566198192,
             .guess1 = {1.12224395962630, -1.0697373657305},
             .guess2 = {4.70779030777590, 5.85799464741120},
             .guess3 = {1.54709920873910, 1.56789274832050},
             .pddg_amplitude = {0.05719290135800, -0.0348228612590},
             .pddg_distance = {0.66339504047230, 1.08190071942210}},
            {.atomic_number = 6,
             .symbol = "C",
             .uss = -48.241240946951,
             .upp = -36.461255999939,
             .betas = -11.952818190434,
             .betap = -9.9224112120852,
             .zs = 1.56786358751710,
             .zp = 1.84665852120070,
             .alp = 2.72577212540530,
             .gss = 11.200708,
             .gsp = 10.265027,
             .gpp = 10.796292,
             .gp2 = 9.042566,
             .hsp = 2.290980,
             .ios = 2,
             .iop = 2,
             .n_orbitals = 4,
             .core_charge = 4,
             .principal_s = 2,
             .principal_p = 2,
             .eisol = -113.42824208974,
             .guess1 = {0.04890550330860, 0.04769663311610},
             .guess2 = {5.76533980799120, 5.97372073873460},
             .guess3 = {1.68223169651660, 0.89440631619350},
             .pddg_amplitude = {-0.0007433618099, 0.00098516072940},
             .pddg_distance = {0.83691519687330, 1.58523608520060}},
            {.atomic_number = 7,
             .symbol = "N",
             .uss = -49.454546358059,
             .upp = -47.757406358412,
             .betas = -14.117229602371,
             .betap = -19.938508878969,
             .zs = 2.03580684361910,
             .zp = 2.32432725808280,
             .alp = 2.84912399973850,
             .gss = 11.904787,
             .gsp = 7.348565,
             .gpp = 11.754672,
             .gp2 = 10.807277,
             .hsp = 1.136713,
             .ios = 2,
             .iop = 3,
             .n_orbitals = 4,
             .core_charge = 5,
             .principal_s = 2,
             .principal_p = 2,
             .eisol = -158.41620481951,
             .guess1 = {1.51332030575080, -1.5118916914302},
             .guess2 = {5.90439402634500, 6.03001440913320},
             .guess3 = {1.72837621719040, 1.73410826456840},
             .pddg_amplitude = {-0.0031600751673, 0.01250092178130},
             .pddg_distance = {1.00417177651930, 1.51633618021020}},
            {.atomic_number = 8,
             .symbol = "O",
             .uss = -87.412505208248,
             .upp = -72.183069806393,
             .betas = -44.874553472211,
             .betap = -24.601939339720,
             .zs = 3.81456531095080,
             .zp = 2.31801122165690,
             .alp = 3.22530882036500,
             .gss = 15.755760,
             .gsp = 10.621160,
             .gpp = 13.654016,
             .gp2 = 12.406095,
             .hsp = 0.593883,
             .ios = 2,
             .iop = 4,
             .n_orbitals = 4,
             .core_charge = 6,
             .principal_s = 2,
             .principal_p = 2,
             .eisol = -292.18876564023,
             .guess1 = {-1.1384554300359, 1.14600702743950},
             .guess2 = {6.00004254473730, 5.96349383486760},
             .guess3 = {1.62236167639400, 1.61478803799000},
             .pddg_amplitude = {-0.00099962677420, -0.00152161350520},
             .pddg_distance = {1.36068502987020, 1.36640659538530}},
        }};
        for (auto& p : table)
            pddg_multipoles(p);
        return table;
    }();
    for (const auto& p : rows)
    {
        if (p.atomic_number == z)
            return &p;
    }
    return nullptr;
}
} // namespace ATV::semiempirical::internal
