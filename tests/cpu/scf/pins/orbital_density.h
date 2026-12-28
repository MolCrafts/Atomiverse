// Density matrices of given orbitals and occupations, column-major, PySCF 2.15.1.
#pragma once
#include "../../../support/reference.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>
namespace gaussian_density_cpu_fixture
{
struct Record
{
    std::string name;
    int n{}, ma{}, mb{};
    std::vector<double> ca, fa, cb, fb, pa, pb, total;
    void read(atv_test::Reference& in) { in(name, n, ma, mb, ca, fa, cb, fb, pa, pb, total); }
};
inline std::vector<Record> load() { return atv_test::Reference::load<std::vector<Record>>("orbital_density"); }
using ATV::cpu::scf::RealMatrix;
using ATV::cpu::scf::RealVector;
using ATV::cpu::scf::SlaterDeterminant;
inline RealMatrix matrix(const std::vector<double>& v, int n, int m)
{
    RealMatrix c = RealMatrix::from_shape({static_cast<std::size_t>(n), static_cast<std::size_t>(m)});
    std::ranges::copy(v, c.data());
    return c;
}
inline SlaterDeterminant determinant(const Record& r)
{
    RealVector fa = RealVector::from_shape({static_cast<std::size_t>(r.ma)});
    RealVector fb = RealVector::from_shape({static_cast<std::size_t>(r.mb)});
    double na = 0;
    double nb = 0;
    for (int i = 0; i < r.ma; ++i)
    {
        fa(i) = r.fa[i];
        na += r.fa[i];
    }
    for (int i = 0; i < r.mb; ++i)
    {
        fb(i) = r.fb[i];
        nb += r.fb[i];
    }
    return SlaterDeterminant(matrix(r.ca, r.n, r.ma), xt::zeros<double>({r.ma}), fa, static_cast<int>(std::lround(na)),
                             matrix(r.cb, r.n, r.mb), xt::zeros<double>({r.mb}), fb, static_cast<int>(std::lround(nb)));
}
} // namespace gaussian_density_cpu_fixture
