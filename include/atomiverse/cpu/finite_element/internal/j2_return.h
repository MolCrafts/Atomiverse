/// @file cpu/finite_element/internal/j2_return.h
/// @brief Radial return and discrete tangent at fixed committed history.
#pragma once

#include <array>

#include "atomiverse/core/frame_schema.h"

namespace ATV::cpu::fem::internal
{

// Ordinary tensor shear, in the order xx, yy, zz, xy, yz, xz.
using Tensor = std::array<double, 6>;

inline constexpr std::array<ColKey<AccReal>, 6> kPlastic{{
    {"j2", "plastic_xx", kDynamicFieldId, ColDType::Acc},
    {"j2", "plastic_yy", kDynamicFieldId, ColDType::Acc},
    {"j2", "plastic_zz", kDynamicFieldId, ColDType::Acc},
    {"j2", "plastic_xy", kDynamicFieldId, ColDType::Acc},
    {"j2", "plastic_yz", kDynamicFieldId, ColDType::Acc},
    {"j2", "plastic_xz", kDynamicFieldId, ColDType::Acc},
}};
inline constexpr ColKey<AccReal> kAlpha{"j2", "equivalent_plastic_strain", kDynamicFieldId, ColDType::Acc};
inline constexpr std::array<ColKey<AccReal>, 6> kStress{{
    {"j2", "stress_xx", kDynamicFieldId, ColDType::Acc},
    {"j2", "stress_yy", kDynamicFieldId, ColDType::Acc},
    {"j2", "stress_zz", kDynamicFieldId, ColDType::Acc},
    {"j2", "stress_xy", kDynamicFieldId, ColDType::Acc},
    {"j2", "stress_yz", kDynamicFieldId, ColDType::Acc},
    {"j2", "stress_xz", kDynamicFieldId, ColDType::Acc},
}};

struct J2Tangent
{
    Tensor normal;
    double bulk, transverse, correction;
};

struct J2Trial
{
    Tensor stress, plastic;
    double alpha;
    J2Tangent tangent;
};

inline double contract(const Tensor& a, const Tensor& b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + 2 * (a[3] * b[3] + a[4] * b[4] + a[5] * b[5]);
}

J2Trial radial_return(const Tensor& strain, const Tensor& plastic, double alpha, double bulk, double shear,
                      double yield, double hardening);

Tensor tangent_action(const J2Tangent& tangent, const Tensor& direction);

} // namespace ATV::cpu::fem::internal
