// Derivative blocks of full and erf-attenuated electron repulsion integrals and
// their J/K responses, PySCF 2.15.1 / libcint 6.2.0. Bohr, Hartree/Bohr.
// A block is ordered center, axis, ia, ib, ic, id over Cartesian functions.
#pragma once
#include "../../../support/reference.h"
#include "atomiverse/cpu/scf/native_integrals.h"
#include <array>
#include <string>
#include <vector>

namespace eri_derivative_fixture
{

struct Shell
{
    int l{};
    std::array<double, 3> xyz{};
    std::vector<double> alpha, coeff;
    void read(atv_test::Reference& in) { in(l, xyz, alpha, coeff); }
};
struct Block
{
    std::array<int, 4> ids{};
    double omega{};
    std::vector<double> values;
    void read(atv_test::Reference& in) { in(ids, omega, values); }
};
struct Case
{
    std::string name;
    int n{};
    bool spherical{};
    std::vector<Shell> shells;
    std::vector<double> pa, pb, response;
    std::vector<Block> blocks;
    void read(atv_test::Reference& in) { in(name, n, spherical, shells, pa, pb, response, blocks); }
    [[nodiscard]] std::vector<ATV::cpu::scf::native::ShellBlock> descriptors() const
    {
        std::vector<ATV::cpu::scf::native::ShellBlock> out;
        int start = 0;
        for (const auto& s : shells)
        {
            const int nc = (s.l + 1) * (s.l + 2) / 2;
            out.push_back({static_cast<int>(s.alpha.size()),
                           s.alpha.data(),
                           s.coeff.data(),
                           {s.xyz[0], s.xyz[1], s.xyz[2]},
                           s.l,
                           nc,
                           start});
            start += nc;
        }
        return out;
    }
};

/// `eri_derivatives` or `eri_derivatives_water`.
inline std::vector<Case> load(const char* name) { return atv_test::Reference::load<std::vector<Case>>(name); }

} // namespace eri_derivative_fixture
