/// Port of LAMMPS src/MOLECULE/angle_charmm.cpp and src/angle.cpp
/// (e8c4c278a8). Copyright (2003) Sandia Corporation. GNU GPL.
#pragma once
#include <cmath>
#include <stdexcept>
#include <vector>

namespace ATV::internal {
inline void validate_angle_charmm(const std::vector<double>& K,
                                  const std::vector<double>& theta0,
                                  const std::vector<double>& Kub,
                                  const std::vector<double>& r0) {
    for (const auto* table : {&K, &theta0, &Kub, &r0}) {
        if (table->empty() || table->size() != K.size())
            throw std::invalid_argument(
                "AngleCharmm: supply four nonempty tables of equal length");
        for (double x : *table)
            if (!std::isfinite(x))
                throw std::invalid_argument(
                    "AngleCharmm: coefficients must be finite");
    }
}
} // namespace ATV::internal
