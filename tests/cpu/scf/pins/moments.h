// Dipole and quadrupole integrals of shell pairs and the moments of a given
// density, def2-TZVPPD, PySCF 2.15.1 / libcint 6.2.0. Atomic units.
#pragma once
#include "../../../support/reference.h"
#include <string>
#include <vector>

namespace moment_reference {

struct Block {
    int a, b, na, nb;
    std::vector<double> cart, sph;
    void read(atv_test::Reference& in) { in(a, b, na, nb, cart, sph); }
};
struct Case {
    std::string name;
    int nao, charge, spin;
    std::vector<int> z;
    std::vector<double> xyz, density, mu, q;
    std::vector<Block> blocks;
    void read(atv_test::Reference& in) {
        in(name, nao, charge, spin, z, xyz, density, mu, q, blocks);
    }
};
inline const std::vector<Case>& cases() {
    static const auto all =
        atv_test::Reference::load<std::vector<Case>>("moments");
    return all;
}

} // namespace moment_reference
