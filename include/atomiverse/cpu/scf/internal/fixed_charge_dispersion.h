#pragma once
#include "atomiverse/cpu/scf/dftd4.h"

namespace ATV::cpu::scf::internal {
enum class D4Reference { EEQ, GFN2 };

// Same units as dftd4_fixed_charges. GFN2 reference systems cover H/C/N/O/F.
D4Result
fixed_charge_dispersion(D4Reference model, const std::vector<int>& Z,
                        const std::vector<std::array<double, 3>>& pos_bohr,
                        const std::vector<double>& q, double s6, double s8,
                        double a1, double a2, double s9,
                        std::vector<double>& dEdq);
} // namespace ATV::cpu::scf::internal
