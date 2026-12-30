/// @file cpu/semiempirical/basis_data/stda_xtb_tables.h
#pragma once
#include <stdexcept>

namespace ATV::cpu::semiempirical::basis_data
{
// Grimme and Bannwarth, doi:10.1063/1.4959605, minimal and extended parameter sets.
// Indexed by H,C,N,O. Hardness is twice the Ghosh–Islam value (doi:10.1002/qua.22202).
struct StdaElement
{
    int valence;
    double radius_bohr, hardness_ha, electronegativity, radius_cm5_ang;
    double minimal_ev[2], minimal_zeta[2], extended_ev[3], extended_zeta[3];
};
inline constexpr StdaElement kStdaElements[] = {
    {1, .80628308, .47259288, 2.327352, .32, {-13.751157}, {1.051071}, {-14.339618, -3.348946}, {1.22, .6}},
    {4,
     1.88972601,
     .42195412,
     2.731126,
     .75,
     {-19.378245, -11.993376},
     {2.021003, 1.497917},
     {-22.009312, -13.020408, -3.914040},
     {1.565095, 1.596905, .8245}},
    {5,
     1.78894056,
     .50438193,
     3.572605,
     .71,
     {-21.576984, -16.125120},
     {2.275442, 2.056788},
     {-25.722, -18.684912, -4.344791},
     {2.064844, 1.801692, .9214}},
    {6,
     1.58736983,
     .58691863,
     3.699670,
     .64,
     {-21.648843, -17.239740},
     {2.110798, 2.329048},
     {-33.859, -22.175911, -4.259392},
     {2.418661, 1.973969, 1.0137}}};
inline constexpr double kStdaCm5[4][4] = {
    {0, .0502, .1747, .1671}, {-.0502, 0, .0556, .0234}, {-.1747, -.0556, 0, -.0346}, {-.1671, -.0234, .0346, 0}};
inline constexpr double kStdaFitEvPerHa = 27.21139570;

inline int stda_index(int z)
{
    if (z == 1)
        return 0;
    if (z >= 6 && z <= 8)
        return z - 5;
    throw std::invalid_argument("StdaXtb requires atomic_number for H, C, N or O");
}
} // namespace ATV::cpu::semiempirical::basis_data
