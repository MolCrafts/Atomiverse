// Contracted shell quartets of water and methyl iodide, def2-TZVPPD (I with its
// ECP basis), full (omega = 0) and erf(omega r)/r repulsion: int2e_sph of
// PySCF 2.15.1. Bohr, Hartree, C order, m = -l..l (p = x, y, z).
#pragma once
#include "../../../support/reference.h"
#include <string>
#include <vector>

namespace erf_molecular_pins {

struct Shell {
    int l;
    std::vector<double> alpha, coeff;
    double xyz[3];
    void read(atv_test::Reference& in) { in(l, alpha, coeff, xyz); }
};
struct Block {
    std::string name;
    double omega;
    Shell shells[4];
    std::vector<double> values;
    void read(atv_test::Reference& in) { in(name, omega, shells, values); }
};
inline const std::vector<Block>& blocks() {
    static const auto all =
        atv_test::Reference::load<std::vector<Block>>("erf_molecular_eri");
    return all;
}

} // namespace erf_molecular_pins
