// Contracted full and erf-attenuated electron repulsion integrals, def2-TZVPPD,
// PySCF 2.15.1 / libcint 6.2.0. Bohr, Hartree. Cartesian order of libcint;
// spherical functions m = -l..l (p = x, y, z).
#pragma once
#include "../../../support/reference.h"
#include <string>
#include <vector>

namespace range_separated_eri {

struct Shell {
    int l;
    double xyz[3];
    std::vector<double> alpha, coeff;
    void read(atv_test::Reference& in) { in(l, xyz, alpha, coeff); }
};
struct Pin {
    std::string molecule;
    int sh[4];
    double omega;
    bool spherical;
    std::vector<double> values;
    void read(atv_test::Reference& in) {
        in(molecule, sh, omega, spherical, values);
    }
};
struct Table {
    std::vector<Shell> shells;
    std::vector<Pin> pins;
    void read(atv_test::Reference& in) { in(shells, pins); }
};
inline const Table& table() {
    static const auto all =
        atv_test::Reference::load<Table>("range_separated_eri");
    return all;
}

} // namespace range_separated_eri
