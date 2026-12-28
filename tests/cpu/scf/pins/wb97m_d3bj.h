// Two-body D3(BJ) of 404 geometries, simple-dftd3 1.7.0: s6 = 1, s8 = 0.3908,
// s9 = 0, a1 = 0.5660, a2 = 3.1280 Bohr, cutoffs 60 (pairs) and 40 Bohr
// (coordination numbers). Positions in Bohr, energies in Hartree, gradients in
// Hartree/Bohr. Conformers of water, CH3Br and CH3I, every pair of 15 elements
// at three distances, chosen coordination environments and cutoff cases.
#pragma once
#include "../../../support/reference.h"
#include <array>
#include <string>
#include <vector>

namespace wb97m_d3bj_pins {

struct Case {
    std::string name;
    std::vector<int> z;
    std::vector<std::array<double, 3>> position;
    double energy;
    std::vector<std::array<double, 3>> gradient;
    void read(atv_test::Reference& in) {
        in(name, z, position, energy, gradient);
    }
};
inline const std::vector<Case>& cases() {
    static const auto all =
        atv_test::Reference::load<std::vector<Case>>("wb97m_d3bj");
    return all;
}

} // namespace wb97m_d3bj_pins
