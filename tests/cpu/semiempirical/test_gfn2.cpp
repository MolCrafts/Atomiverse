/// @file tests/cpu/semiempirical/test_gfn2.cpp
/// @brief GFN2 basis, multiplicity and result validation.
/// See the adjacent test_gfn2_*.cpp files for the molecular reference values and individual options.

#include <limits>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"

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
    auto frame = qm::make_h2();
    frame.box = cpu::Box::cubic(30.);
    auto numbers = frame.span(kAtom_atomic_number);
    for (int z : {1, 6, 7, 8, 9, 15, 16})
    {
        GFN2 method(0, 1, DftbBoundary::lattice);
        numbers[0] = z;
        EXPECT_NO_THROW(method.build({context, frame}));
    }
    for (int z : {5, 17})
    {
        GFN2 method(0, 1, DftbBoundary::lattice);
        numbers[0] = z;
        EXPECT_THROW(method.build({context, frame}), std::invalid_argument);
        // Keep the same shell and orbital counts so a size check cannot mask the error.
        numbers[0] = z == 5 ? 7 : 15;
        method.build({context, frame});
        numbers[0] = z;
        EXPECT_THROW(method.launch({context, frame, 0, 0}), std::invalid_argument);
    }
}
