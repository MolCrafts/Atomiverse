/// @file tests/cpu/semiempirical/internal/test_dftb3_density_ions.cpp
/// @brief 3ob density and forces for charged molecules.

#include <array>
#include <vector>

#include <gtest/gtest.h>

#include "cpu/semiempirical/internal/dftb3_density_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;
using namespace atv_test::semiempirical::dftb3;

// DFTB+ 26.1 results.tag, molecular 3ob-3-1 GenFormat coordinates [Å] below.
// Charge +/-1 e, 0 K, SCC tolerance 1e-10 e, ThirdOrderFull, DampXH exponent 4,
// H(s), C/N/O(sp), HubbardDerivs H -0.1857 C -0.1492 N -0.1535 O -0.1575 Ha.
// mermin_energy, gross_atomic_charges and forces converted with 27.211386245988 eV/Ha
// and 1.8897261245650618 Bohr/Å. Absolute limits include coordinate conversion
// and tabulation errors. The total charge should close to roundoff.
TEST(Dftb3Density, PopulationsAndForcesMatchMolecularIons)
{
    auto check = [](int charge, const std::vector<int>& species, const std::vector<std::array<double, 3>>& xyz,
                    const DensityResult& expected) {
        SCOPED_TRACE(charge);
        cpu::Frame frame(static_cast<int>(species.size()));
        units::annotate(frame, "electronic");
        for (std::size_t a = 0; a < species.size(); ++a)
        {
            frame.span(kAtom_atomic_number)[a] = species[a];
            frame.span(kAtom_x)[a] = xyz[a][0];
            frame.span(kAtom_y)[a] = xyz[a][1];
            frame.span(kAtom_z)[a] = xyz[a][2];
        }
        update_density(frame, electronic::MonkhorstPack{{1, 1, 1}}, expected, true, nullptr, nullptr,
                       DftbBoundary::cluster, charge);
        expected.expect_energy_and_charges(frame, charge);
        expected.expect_forces(frame);
    };
    // Ammonium, eight electrons.
    check(1, {7, 1, 1, 1, 1}, {{0, 0, 0}, {.62, .60, .56}, {-.59, -.61, .63}, {-.62, .54, -.59}, {.55, -.58, -.61}},
          {-98.2152302811509,
           {-.1183860234216, .2830114230474, .2824763342694, .2772955249748, .2756027411299},
           {{-.748217173648, -.592139244897, 1.156508872993},
            {-.165131363948, -.006904259998, -.083680850121},
            {.689431560346, .633615660421, -.588338624089},
            {-.282300313318, .485941626671, -.146038010454},
            {.506217290569, -.520513782197, -.338451388329}}});
    // Acetate, 24 electrons.
    check(-1, {6, 6, 8, 8, 1, 1, 1},
          {{0, 0, 0},
           {1.52, .02, .01},
           {2.16, 1.08, -.04},
           {2.13, -1.1, .07},
           {-.36, .98, .14},
           {-.39, -.62, .83},
           {-.33, -.39, -.96}},
          {-305.7620436830228,
           {-.4077447602082, .8779371043624, -.8171269274599, -.8706737645624, .0749994910112, .0685997465081,
            .0740091103487},
           {{-.514279068201, -.778169405237, .421679414586},
            {1.611709105424, -2.045467124561, .220322960585},
            {.217152948654, 3.391284821514, -.190004680180},
            {-.523947191030, -1.661434269061, .058427677415},
            {-.619259186250, .977598640189, -.010298569277},
            {.114077454957, .168441743275, -.584958223598},
            {-.285454063554, -.052254406118, .084831420470}}});
}
