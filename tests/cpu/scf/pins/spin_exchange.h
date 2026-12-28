// Coulomb, exchange and erf-attenuated exchange matrices of given spin densities
// of water, def2-TZVPPD, PySCF 2.15.1. C order, Hartree.
#pragma once
#include "../../../support/reference.h"
#include <string>
#include <vector>

namespace spin_exchange {

struct Case {
    std::string name;
    int charge, n;
    double omega;
    std::vector<double> pa, pb, j, ka, kb, la, lb;
    void read(atv_test::Reference& in) {
        in(name, charge, n, omega, pa, pb, j, ka, kb, la, lb);
    }
};
inline const std::vector<Case>& symmetric() {
    static const auto all =
        atv_test::Reference::load<std::vector<Case>>("spin_exchange");
    return all;
}
inline const std::vector<Case>& nonsymmetric() {
    static const auto all = atv_test::Reference::load<std::vector<Case>>(
        "spin_exchange_nonsymmetric");
    return all;
}

} // namespace spin_exchange
