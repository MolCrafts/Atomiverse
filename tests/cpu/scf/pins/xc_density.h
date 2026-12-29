// Density, gradient and kinetic-energy density on six grid points for symmetric
// density matrices, PySCF 2.15.1. Atomic units.
#pragma once
#include "../../../support/reference.h"
#include <string>
#include <vector>

namespace xc_density_reference
{

struct Case
{
    std::string name;
    int nao{};
    std::vector<double> ao, dm, rho;
    void read(atv_test::Reference& in) { in(name, nao, ao, dm, rho); }
};
struct Table
{
    std::vector<double> atoms, coords;
    std::vector<Case> cases;
    void read(atv_test::Reference& in) { in(atoms, coords, cases); }
};
inline const Table& table()
{
    static const auto all = atv_test::Reference::load<Table>("xc_density");
    return all;
}

} // namespace xc_density_reference
