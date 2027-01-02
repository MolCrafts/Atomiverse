/// @file tests/cpu/semiempirical/test_gfn2_basis.cpp
/// @brief Molecular GFN2-xTB with bromine and iodine.

#include <cstddef>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"
#include "atomiverse/cpu/units/frame.h"

#include "cpu/semiempirical/gfn2_helpers.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(GFN2, CalcForcesMatchesHeavyHalomethanes)
{
    // xtb 6.8.0 (103e542), neutral singlets, mol.xyz --gfn 2 --etemp 300 --grad
    // --json --acc 0.0001 --norestart --parallel 1. SCF energy [Eh] from gradient.
    // Rows are Z, XYZ [Å], xtbout.json partial charge [e] and negative gradient
    // [eV/Å] using 27.211386245988 eV/Eh and 1.8897261245650618 Bohr/Å.
    const qm::gfn2::Molecule cases[] = {
        {"CH3Br",
         -7.74336876262,
         {
             {6, 0, 0, 0, -0.02456353, 0.04682309904, 0.24357708137, -0.29944123675},
             {35, 0.08, -0.06, 1.97, -0.17978325, -0.14860710952, -0.03712220857, -0.72939559953},
             {1, 1.03, 0.06, -0.37, 0.06975808, -0.29967865314, -0.36514606837, 0.16325481063},
             {1, -0.50, 0.91, -0.33, 0.06550960, -0.06733881521, 0.07697645603, 0.38616042931},
             {1, -0.57, -0.84, -0.42, 0.06907910, 0.46880147882, 0.08171473954, 0.47942159634},
         }},
        {"CH3I",
         -7.47162592217,
         {
             {6, 0, 0, 0, -0.04574831, 0.01155415407, 0.25635429460, -0.45478954837},
             {53, 0.08, -0.06, 2.16, -0.13682282, -0.11467022416, -0.04472939453, -0.49516051507},
             {1, 1.03, 0.06, -0.37, 0.06235195, -0.37659061752, -0.36650434028, 0.15279020349},
             {1, -0.50, 0.91, -0.33, 0.05823035, -0.02855443385, 0.01028575063, 0.34605983179},
             {1, -0.57, -0.84, -0.42, 0.06198883, 0.50826112146, 0.14459368958, 0.45110002816},
         }},
        {"CFClBrI",
         -19.28559236698,
         {
             {6, 0, 0, 0, 0.30509241, 0.61900276962, 0.64452731200, -0.13657371825},
             {53, 0.08, -0.06, 2.16, -0.00133041, 0.05134955537, -0.01377753383, 0.07585845826},
             {9, 1.28, 0.07, -0.46, -0.16659546, -0.96015735900, -0.44548577698, 0.18642323538},
             {17, -0.83, 1.48, -0.56, -0.09024424, 0.03889391794, -0.03174094969, 0.03001340879},
             {35, -0.95, -1.54, -0.65, -0.04692230, 0.25091111607, -0.15352305150, -0.15572138418},
         }},
    };
    for (const auto& molecule : cases)
    {
        SCOPED_TRACE(molecule.name);
        cpu::Frame frame(static_cast<LocalInt>(molecule.atoms.size()));
        units::annotate(frame, "electronic");
        frame.box = cpu::Box::cubic(20.);
        for (std::size_t i = 0; i < molecule.atoms.size(); ++i)
        {
            const auto& atom = molecule.atoms[i];
            frame.span(kAtom_atomic_number)[i] = static_cast<int>(atom[0]);
            frame.span(kAtom_x)[i] = static_cast<StorageReal>(atom[1]);
            frame.span(kAtom_y)[i] = static_cast<StorageReal>(atom[2]);
            frame.span(kAtom_z)[i] = static_cast<StorageReal>(atom[3]);
        }
        GFN2 method{0, 1, DftbBoundary::cluster, 0., 300.};
        method.calc_forces(frame);
        EXPECT_NEAR(method.last_energy(), molecule.energy * units::kHartreeInEv, 1e-4);
        ASSERT_EQ(method.last_charges().size(), molecule.atoms.size());
        for (std::size_t i = 0; i < molecule.atoms.size(); ++i)
        {
            SCOPED_TRACE(i);
            const auto& atom = molecule.atoms[i];
            EXPECT_NEAR(method.last_charges()[i], atom[4], 1e-4);
            EXPECT_NEAR(frame.span(kAtom_fx)[i], atom[5], 1e-3);
            EXPECT_NEAR(frame.span(kAtom_fy)[i], atom[6], 1e-3);
            EXPECT_NEAR(frame.span(kAtom_fz)[i], atom[7], 1e-3);
        }
    }
}

TEST(GFN2, CalcEnergyRejectsMissingHeavyHalogenParameters)
{
    for (int z : {35, 53})
    {
        SCOPED_TRACE(z);
        auto frame = qm::make_h2(z == 35 ? 1.42 : 1.61);
        frame.span(kAtom_atomic_number)[0] = z;
        GFN2 polar{0, 1, DftbBoundary::cluster, 1.};
        qm::expect_throw_has<std::invalid_argument>([&] { polar.calc_energy(frame); }, {"no spin constants"});
        GFN2 solution;
        solution.set_solvation(CPCMX{"water"});
        qm::expect_throw_has<std::invalid_argument>([&] { solution.calc_energy(frame); },
                                                    {"missing element parameters"});
    }
}
