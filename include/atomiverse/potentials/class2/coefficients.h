/// @file potentials/class2/coefficients.h
/// @brief Class2 bonded coefficient rows (`bond_style class2`,
///        `angle_style class2`, `dihedral_style class2`, `improper_style
///        class2`), keyed by topology type and shared by the CPU and CUDA
///        styles and the per-tuple laws of `potentials/class2/terms.h`.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV
{
/// @brief PCFF bond row keyed by topology type. r0 is a length,
/// and k2, k3, k4 have units of energy / length to the corresponding power.
struct BondClass2Coeff
{
    int type_id;
    double r0, k2, k3, k4;
};

/// @brief Class-II angle row in ordered 1-2-3 convention. theta0 is in radians,
/// and k2 through k6 use run energy / radian to the corresponding power.
/// Lengths use run units. Zero k5 and k6 give the quartic bend.
/// bb_m is energy / length², ba_n1 and ba_n2 are energy / (length radian).
/// Each coupling has its own two equilibrium lengths (1-2, 2-3).
struct AngleClass2Coeff
{
    int type_id = 0;
    double theta0 = 0, k2 = 0, k3 = 0, k4 = 0;
    double bb_m = 0, bb_r1 = 0, bb_r2 = 0;
    double ba_n1 = 0, ba_n2 = 0, ba_r1 = 0, ba_r2 = 0;
    double k5 = 0, k6 = 0;
};
/// @brief PCFF torsion parameters for one ordered 1-2-3-4 source type.
/// Harmonic triples are in n=1,2,3 order. Lengths use run units and angles
/// use radians. k is energy, mbt/ebt amplitudes are energy/length, at
/// amplitudes are energy/radian, aat_m is energy/radian², bb13_n energy/length².
struct DihedralClass2Coeff
{
    int type_id;
    std::array<double, 3> k, phase;
    std::array<double, 3> mbt_a;
    double mbt_r2;
    std::array<double, 3> ebt_b, ebt_c;
    double ebt_r1, ebt_r3;
    std::array<double, 3> at_d, at_e;
    double at_theta1, at_theta2, aat_m, aat_theta1, aat_theta2;
    double bb13_n, bb13_r1, bb13_r3;
};
/// @brief PCFF Wilson inversion and AngleAngle coefficients for ordered A-B-C-D.
/// B is central. k and aa_k1…3 use energy/radian². chi0 and the equilibrium
/// angles ABC, ABD, CBD (aa_theta1…3) are in radians.
struct ImproperClass2Coeff
{
    int type_id;
    double k, chi0, aa_k1, aa_k2, aa_k3, aa_theta1, aa_theta2, aa_theta3;
};
namespace potentials::class2
{

inline bool all_finite(std::initializer_list<double> values)
{
    return std::ranges::all_of(values, [](double x) { return std::isfinite(x); });
}
inline bool finite_row(const BondClass2Coeff& c) { return all_finite({c.r0, c.k2, c.k3, c.k4}); }
inline bool finite_row(const AngleClass2Coeff& c)
{
    return all_finite(
        {c.theta0, c.k2, c.k3, c.k4, c.k5, c.k6, c.bb_m, c.bb_r1, c.bb_r2, c.ba_n1, c.ba_n2, c.ba_r1, c.ba_r2});
}
inline bool finite_row(const DihedralClass2Coeff& c)
{
    for (const auto& triple : {c.k, c.phase, c.mbt_a, c.ebt_b, c.ebt_c, c.at_d, c.at_e})
    {
        if (!all_finite({triple[0], triple[1], triple[2]}))
            return false;
    }
    return all_finite({c.mbt_r2, c.ebt_r1, c.ebt_r3, c.at_theta1, c.at_theta2, c.aat_m, c.aat_theta1, c.aat_theta2,
                       c.bb13_n, c.bb13_r1, c.bb13_r3});
}
inline bool finite_row(const ImproperClass2Coeff& c)
{
    return all_finite({c.k, c.chi0, c.aa_k1, c.aa_k2, c.aa_k3, c.aa_theta1, c.aa_theta2, c.aa_theta3});
}

/// @brief Sort rows by topology type and refuse a negative or repeated type
///        ID and nonfinite coefficients.
/// @param style Style name for the messages.
template <class Row>
std::vector<Row> prepare_rows(std::vector<Row> rows, const std::string& style)
{
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.type_id < b.type_id; });
    int previous = -1;
    for (const auto& row : rows)
    {
        if (row.type_id < 0 || row.type_id == previous)
        {
            throw std::invalid_argument(style + ": provide a unique nonnegative "
                                                "topology type ID for each row");
        }
        if (!finite_row(row))
        {
            throw std::invalid_argument(style +
                                        ": supply finite coefficients for "
                                        "type " +
                                        std::to_string(row.type_id));
        }
        previous = row.type_id;
    }
    return rows;
}

} // namespace potentials::class2
} // namespace ATV
