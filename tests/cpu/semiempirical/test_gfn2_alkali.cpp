/// @file tests/cpu/semiempirical/test_gfn2_alkali.cpp
/// @brief Molecular GFN2-xTB alkali hydrides and hydrated ions.

#include <cstddef>
#include <numeric>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/gfn2.h"

#include "cpu/semiempirical/gfn2_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;
using atv_test::semiempirical::gfn2::Molecule;

namespace
{
// xtb 6.8.0 (103e542) mol.xyz --gfn 2 --grad --chrg Q --uhf 0 --etemp 0 --acc 0.0005
// --iterations 250 --norestart --parallel 1 --json. Q in e, singlets at 0 K.
// Final gradient cycle energy in eV. Z, XYZ [Å], xtbout.json partial charge [e],
// negative gradient [eV/Å] using 27.211386245988 eV/Eh and 1.8897261245650618 Bohr/Å.
void check_alkali(int charge, const Molecule& molecule)
{
    SCOPED_TRACE(molecule.name);
    cpu::Frame frame(static_cast<LocalInt>(molecule.atoms.size()));
    frame.box = cpu::Box::cubic(20.);
    for (std::size_t i = 0; i < molecule.atoms.size(); ++i)
    {
        const auto& atom = molecule.atoms[i];
        frame.span(kAtom_atomic_number)[i] = static_cast<int>(atom[0]);
        frame.span(kAtom_x)[i] = static_cast<StorageReal>(atom[1]);
        frame.span(kAtom_y)[i] = static_cast<StorageReal>(atom[2]);
        frame.span(kAtom_z)[i] = static_cast<StorageReal>(atom[3]);
    }
    GFN2 method{charge};
    method.calc_forces(frame);
    EXPECT_NEAR(method.last_energy(), molecule.energy, 1e-4);
    const auto& charges = method.last_charges();
    ASSERT_EQ(charges.size(), molecule.atoms.size());
    EXPECT_NEAR(std::accumulate(charges.begin(), charges.end(), 0.), charge, 1e-12);
    for (std::size_t i = 0; i < molecule.atoms.size(); ++i)
    {
        SCOPED_TRACE(i);
        const auto& atom = molecule.atoms[i];
        EXPECT_NEAR(charges[i], atom[4], 1e-4);
        EXPECT_NEAR(frame.span(kAtom_fx)[i], atom[5], 1e-3);
        EXPECT_NEAR(frame.span(kAtom_fy)[i], atom[6], 1e-3);
        EXPECT_NEAR(frame.span(kAtom_fz)[i], atom[7], 1e-3);
    }
}

TEST(GFN2, CalcForcesMatchesAlkaliHydrides)
{
    check_alkali(0, {"LiH",
                     -21.082629139844563,
                     {
                         {3, 0, 0, 0, 0.35187737, 1.19127135376, -0.12763621647, 0.17018162197},
                         {1, 1.68, -0.18, 0.24, -0.35187737, -1.19127135376, 0.12763621647, -0.17018162197},
                     }});
    check_alkali(0, {"NaH",
                     -19.48113367038558,
                     {
                         {11, 0, 0, 0, 0.43634745, 1.03148158296, -0.093771053, 0.12502807066},
                         {1, 1.98, -0.18, 0.24, -0.43634745, -1.03148158296, 0.093771053, -0.12502807066},
                     }});
}

TEST(GFN2, CalcForcesMatchesHydratedAlkaliIons)
{
    check_alkali(1, {"Li(H2O)+",
                     -135.2910936303925,
                     {
                         {3, 1.96, 0.17, -0.12, 0.82341879, -0.64300828233, -0.10736637984, 0.03014673669},
                         {8, 0, 0, 0, -0.55179878, 1.34529814248, 0.95778195084, -0.09825955126},
                         {1, -0.59, 0.76, 0.03, 0.36113446, -0.05045315825, 0.34164297402, -0.02783459917},
                         {1, -0.61, -0.71, 0.09, 0.36724553, -0.6518367019, -1.19205854502, 0.09594741374},
                     }});
    check_alkali(1, {"Na(H2O)+",
                     -133.90849869089567,
                     {
                         {11, 2.35, 0.17, -0.12, 0.88690431, -0.28642807028, -0.05267960995, 0.00688424892},
                         {8, 0, 0, 0, -0.57512625, 0.94594314841, 0.90261262728, -0.07214052353},
                         {1, -0.59, 0.76, 0.03, 0.34140816, -0.013168076, 0.27719072614, -0.02832804641},
                         {1, -0.61, -0.71, 0.09, 0.34681378, -0.64634700213, -1.12712374346, 0.09358432102},
                     }});
}
} // namespace
