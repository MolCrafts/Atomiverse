/// @file tests/cpu/semiempirical/test_gfn2.cpp
/// @brief GFN2 basis, multiplicity and result validation.
/// See the adjacent test_gfn2_*.cpp files for the molecular reference values and individual options.

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"
#include "atomiverse/cpu/units/frame.h"

#include "cpu/semiempirical/gfn2_helpers.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(GFN2, ConstructorStoresChargeAndMultiplicity)
{
    EXPECT_EQ(GFN2{}.multiplicity(), 1);
    const GFN2 method{1, 2};
    EXPECT_EQ(method.charge(), 1);
    EXPECT_EQ(method.multiplicity(), 2);
}

TEST(GFN2, ConstructorRejectsNonpositiveMultiplicity)
{
    EXPECT_THROW((GFN2{0, 0}), std::invalid_argument);
    EXPECT_THROW((GFN2{0, std::numeric_limits<int>::min()}), std::invalid_argument);
}

TEST(GFN2, LaunchRejectsIncompatibleMultiplicityBeforeScc)
{
    cpu::Context ctx;
    auto h2 = qm::make_h2();
    auto reject = [&](int charge, int multiplicity) {
        GFN2 method{charge, multiplicity};
        method.build({ctx, h2});
        EXPECT_THROW(method.launch({ctx, h2, 0, 0}), std::invalid_argument);
    };
    reject(0, 2);  // even count, odd number of singles
    reject(-1, 3); // odd count, even number of singles
    reject(1, 4);  // more singles than electrons
    reject(-1, 4); // three alpha electrons in two orbitals
    reject(0, std::numeric_limits<int>::max());
}

TEST(GFN2, LastMomentsRequireConvergedCluster)
{
    for (auto boundary : {DftbBoundary::cluster, DftbBoundary::lattice})
    {
        const GFN2 method(0, 1, boundary);
        EXPECT_THROW((void)method.last_dipole(), std::logic_error);
        EXPECT_THROW((void)method.last_quadrupole(), std::logic_error);
    }
}

TEST(GFN2, BuildAcceptsHydrogenFluoride)
{
    GFN2 method;
    cpu::Context ctx;
    auto hf = qm::make_h2();
    hf.span(kAtom_atomic_number)[1] = 9;
    EXPECT_NO_THROW(method.build({ctx, hf}));
}

TEST(GFN2, BuildRejectsUnsupportedElement)
{
    GFN2 method;
    cpu::Context ctx;
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = 10;
    try
    {
        method.build({ctx, f});
        FAIL() << "expected throw for unsupported Z";
    }
    catch (const std::runtime_error& e)
    {
        const std::string msg(e.what());
        EXPECT_NE(msg.find("unsupported element Z=10"), std::string::npos);
        EXPECT_NE(msg.find("H/B/C/N/O/F/P/S/Cl"), std::string::npos);
    }
}

TEST(GFN2, LaunchRejectsChangedBasisBeforeScc)
{
    GFN2 method;
    cpu::Context ctx;
    auto water = qm::make_water();
    auto h2 = qm::make_h2();
    method.build({ctx, water});
    EXPECT_THROW(method.launch({ctx, h2, 0, 0}), std::logic_error);
}

// With fixed atom count, 3x9 + 5x1 = 8x4, but 14 and 16 shells differ.
TEST(GFN2, LaunchRejectsChangedShellCountAtFixedOrbitalCount)
{
    GFN2 method;
    cpu::Context ctx;
    cpu::Frame f(8);
    auto numbers = f.span(kAtom_atomic_number);
    for (int i = 0; i < 8; ++i)
        numbers[i] = i == 0 ? 15 : (i < 3 ? 16 : 1);
    method.build({ctx, f});
    for (int i = 0; i < 8; ++i)
        numbers[i] = 6;
    EXPECT_THROW(method.launch({ctx, f, 0, 0}), std::logic_error);
    EXPECT_NO_THROW(method.build({ctx, f}));
}

TEST(GFN2, LatticeRejectsMolecularElementsAtBuildAndAfterSpeciesChange)
{
    cpu::Context context;
    cpu::PairList full;
    full.cutoff = 27.;
    full.inum = 2;
    context.md.full_pair_list = &full;
    for (int z : {5, 17})
    {
        GFN2 method(0, 1, DftbBoundary::lattice);
        auto frame = qm::make_h2();
        frame.box = cpu::Box::cubic(30.);
        auto numbers = frame.span(kAtom_atomic_number);
        numbers[0] = z;
        EXPECT_THROW(method.build({context, frame}), std::invalid_argument);
        // Keep the same shell and orbital counts so a size check cannot mask the error.
        numbers[0] = z == 5 ? 7 : 15;
        method.build({context, frame});
        numbers[0] = z;
        EXPECT_THROW(method.launch({context, frame, 0, 0}), std::invalid_argument);
    }
}

namespace
{
// xtb 6.8.0 (103e542) mol.xyz --gfn 2 --grad --json --etemp 0 --acc 0.0001
// --norestart --chrg 0 --uhf 0 --parallel 1. Rows give Z, XYZ [Å], xtbout.json
// partial charge [e] and negative gradient [eV/Å]. Convert the final gradient
// cycle's SCF energy with 27.211386245988 eV/Eh and use 1.8897261245650618 Bohr/Å.
const qm::gfn2::Molecule molecules[] = {
    {"BH3",
     -74.5287580407239,
     {
         {5, 0, 0, 0, 0.24497462, 0.260443369643, -0.126162680090, 0.043422919971},
         {1, 1.20, 0.04, -0.03, -0.08349949, -0.819952724345, -0.020856060619, 0.005874716414},
         {1, -0.62, 1.01, 0.07, -0.08003784, 0.268221225488, -0.503249884789, -0.048356360315},
         {1, -0.55, -1.06, -0.02, -0.08143729, 0.291288129215, 0.650268625498, -0.000941276070},
     }},
    {"CH3Cl",
     -223.3765785764099,
     {
         {6, 0, 0, 0, -0.02532164, 0.287908578563, 0.504271034782, 0.054913912379},
         {17, 0.07, -0.08, 1.81, -0.19844865, -0.181950231273, 0.011704264351, -0.839079994538},
         {1, 1.03, 0.04, -0.36, 0.07453899, -0.141072393892, 0.050605327238, 0.122323625443},
         {1, -0.54, 0.90, -0.33, 0.07349837, 0.205863042933, -0.297333363302, 0.405623869105},
         {1, -0.48, -0.87, -0.42, 0.07573293, -0.170748996332, -0.269247263069, 0.256218587611},
     }},
    {"BF2Cl",
     -418.0547227918001,
     {
         {5, 0.03, -0.02, 0.06, 0.59888032, -0.534874563358, 0.003730452746, -0.488970155884},
         {17, 1.76, 0.17, -0.11, -0.14238208, -1.026390682338, -0.223566865737, 0.192234841414},
         {9, -0.74, 1.09, 0.19, -0.2278355, 0.789555603032, -1.678091948396, -0.061340400727},
         {9, -0.58, -1.23, -0.09, -0.22866274, 0.771709642664, 1.897928361387, 0.358075715197},
     }},
};

class GFN2Molecule : public testing::TestWithParam<qm::gfn2::Molecule>
{
};

TEST_P(GFN2Molecule, CalcForcesMatchesBoronAndChlorineReferences)
{
    const auto& molecule = GetParam();
    SCOPED_TRACE(molecule.name);
    cpu::Frame frame(static_cast<LocalInt>(molecule.atoms.size()));
    units::annotate(frame, "electronic");
    frame.box = cpu::Box::cubic(60.);
    for (std::size_t i = 0; i < molecule.atoms.size(); ++i)
    {
        const auto& atom = molecule.atoms[i];
        frame.span(kAtom_atomic_number)[i] = static_cast<int>(atom[0]);
        frame.span(kAtom_x)[i] = static_cast<StorageReal>(atom[1]);
        frame.span(kAtom_y)[i] = static_cast<StorageReal>(atom[2]);
        frame.span(kAtom_z)[i] = static_cast<StorageReal>(atom[3]);
    }
    GFN2 method;
    method.set_convergence(2e-9);
    method.set_max_iter(250);
    method.calc_forces(frame);
    EXPECT_LT(method.last_scc_residual(), 2e-9);
    EXPECT_NEAR(method.last_energy(), molecule.energy, 1e-4);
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
    if (molecule.name == "BF2Cl")
    {
        // The Cl force probes both directions transverse to the principal x displacement.
        EXPECT_GT(std::abs(molecule.atoms[1][6]), 0.1);
        EXPECT_GT(std::abs(molecule.atoms[1][7]), 0.1);
    }
}

INSTANTIATE_TEST_SUITE_P(MolecularElements, GFN2Molecule, testing::ValuesIn(molecules),
                         [](const auto& info) { return info.param.name; });
} // namespace
