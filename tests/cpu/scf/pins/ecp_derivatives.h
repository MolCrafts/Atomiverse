// def2-ECP matrix elements, their derivatives and the contracted gradients for
// methyl iodide and an open-shell iodine atom, def2-TZVPPD, PySCF 2.15.1. Atomic units.
#pragma once
#include "../../../support/reference.h"
#include <string>
#include <vector>

namespace ecp_reference {

/// part: 0 whole, 1 local, 2 semi-local. d: -1 value, 0-2 bra derivative,
/// 3 + 3 atom + axis nuclear derivative.
struct Entry {
    int part, d, i, j;
    double value;
    void read(atv_test::Reference& in) { in(part, d, i, j, value); }
};
struct Case {
    int natm, ncart, nsph, center;
    std::vector<int> z;
    std::vector<double> xyz, density_cart, density_sph;
    std::vector<Entry> cart, sph;
    std::vector<double> gradient;
    void read(atv_test::Reference& in) {
        in(natm, ncart, nsph, center, z, xyz, density_cart, density_sph, cart,
           sph, gradient);
    }
};
inline const std::vector<Case>& cases() {
    static const auto all =
        atv_test::Reference::load<std::vector<Case>>("ecp_derivatives");
    return all;
}

} // namespace ecp_reference
