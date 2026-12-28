// Full and erf-attenuated exchange matrices of given spin densities of water,
// def2-TZVPPD, PySCF 2.15.1. Atomic units.
#pragma once
#include "../../../support/reference.h"
#include <vector>

namespace wb97m_exchange {

struct Case {
    std::vector<double> coords_bohr, density, full_k, erf_k;
    void read(atv_test::Reference& in) {
        in(coords_bohr, density, full_k, erf_k);
    }
};
struct Table {
    Case restricted, unrestricted;
    void read(atv_test::Reference& in) { in(restricted, unrestricted); }
};
inline const Case& pin(bool restricted) {
    static const auto all = atv_test::Reference::load<Table>("wb97m_exchange");
    return restricted ? all.restricted : all.unrestricted;
}

} // namespace wb97m_exchange
