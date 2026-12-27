#pragma once

#include "atomiverse/cpu/scf/slater_determinant.h"
#include <vector>

namespace ATV::cpu::scf::internal {
struct IntegralView;
}

namespace ATV::cpu::internal {

/// Gross AO populations for one spin channel in the working basis.
std::vector<double> mulliken_ao(const scf::internal::IntegralView& pack,
                                const scf::SlaterDeterminant& det,
                                scf::SlaterDeterminant::Spin spin);

/// Owned populations of the latest converged molecular determinant.
struct Mulliken {
    std::vector<double> charges;
    std::vector<double> spins;

    template <typename Method>
    explicit Mulliken(const Method& method);
};

} // namespace ATV::cpu::internal
