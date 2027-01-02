/// @file tests/cpu/semiempirical/test_gfn2.cpp
/// @brief GFN2 basis, multiplicity and result validation.
/// See the adjacent test_gfn2_*.cpp files for the molecular reference values and individual options.

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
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

TEST(GFN2, BuildRequiresFullMolecularRows)
{
    auto frame = qm::make_water();
    GFN2 method;
    cpu::Context context;
    EXPECT_THROW(method.build({context, frame}), std::invalid_argument);
    cpu::FramePairs half(frame, 2., cpu::NeighborListMode::Half);
    EXPECT_THROW(method.build({half.context().runtime, frame}), std::invalid_argument);
    cpu::Evaluate driver;
    driver.on(evaluate::Phase::evaluate).add_ref(method);
    EXPECT_THROW(driver.build(), std::runtime_error);
}

TEST(GFN2, LaunchChecksCurrentMolecularRowsBeforeScc)
{
    auto frame = qm::make_water();
    frame.box = cpu::Box{};
    cpu::FramePairs pairs(frame, 2., cpu::NeighborListMode::Full);
    auto& context = pairs.context().runtime;
    auto rows = *context.md.full_pair_list;
    context.md.full_pair_list = &rows;
    GFN2 method;
    method.build({context, frame});
    const auto reject = [&] {
        EXPECT_THROW(method.launch({context, frame}), std::runtime_error);
        EXPECT_EQ(method.last_scc_iterations(), 0);
        EXPECT_TRUE(method.last_charges().empty());
        EXPECT_TRUE(std::isnan(method.last_energy()));
        EXPECT_EQ(frame.meta.get(kEnergy), 0.);
    };
    context.md.full_pair_list = nullptr;
    reject();
    context.md.full_pair_list = &rows;
    const int first = rows.ilist[0];
    rows.ilist[0] = rows.ilist[1];
    reject();
    rows.ilist[0] = first;
    rows.cutoff = std::numeric_limits<double>::infinity();
    reject();
    rows.cutoff = 2.;
    rows.numneigh[0] = 1;
    reject();
    rows.firstneigh[0] = rows.total_pairs;
    reject();
}

TEST(GFN2, LaunchRejectsMissingBond)
{
    auto frame = qm::make_water();
    cpu::Evaluate driver;
    driver.set_units("metal");
    driver.set_neighbor(cpu::NeighborList<>(.90, 0.));
    driver.on(evaluate::Phase::evaluate).add(GFN2{});
    EXPECT_THROW(driver.run(frame), std::runtime_error);
}

TEST(GFN2, LaunchRejectsIncompatibleMultiplicityBeforeScc)
{
    auto h2 = qm::make_h2();
    cpu::FramePairs pairs(h2, 2., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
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
    auto hf = qm::make_h2();
    hf.span(kAtom_atomic_number)[1] = 9;
    cpu::FramePairs pairs(hf, 2., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
    EXPECT_NO_THROW(method.build({ctx, hf}));
}

TEST(GFN2, BuildRejectsUnsupportedElement)
{
    GFN2 method;
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = 10;
    cpu::FramePairs pairs(f, 2., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
    try
    {
        method.build({ctx, f});
        FAIL() << "expected throw for unsupported Z";
    }
    catch (const std::runtime_error& e)
    {
        const std::string msg(e.what());
        EXPECT_NE(msg.find("unsupported element Z=10"), std::string::npos);
        EXPECT_NE(msg.find("H/Li/B/C/N/O/F/Na/P/S/Cl/Br/I"), std::string::npos);
    }
}

TEST(GFN2, LaunchRejectsChangedBasisBeforeScc)
{
    GFN2 method;
    auto water = qm::make_water();
    auto h2 = qm::make_h2();
    cpu::FramePairs pairs(water, 2., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
    method.build({ctx, water});
    EXPECT_THROW(method.launch({ctx, h2, 0, 0}), std::logic_error);
}

// With fixed atom count, 3x9 + 5x1 = 8x4, but 14 and 16 shells differ.
TEST(GFN2, LaunchRejectsChangedShellCountAtFixedOrbitalCount)
{
    GFN2 method;
    cpu::Frame f(8);
    auto numbers = f.span(kAtom_atomic_number);
    for (int i = 0; i < 8; ++i)
        numbers[i] = i == 0 ? 15 : (i < 3 ? 16 : 1);
    cpu::FramePairs pairs(f, 2., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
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
    for (int z : {3, 5, 11, 17, 35, 53})
    {
        GFN2 method(0, 1, DftbBoundary::lattice);
        numbers[0] = z;
        qm::expect_throw_has<std::invalid_argument>([&] { method.build({context, frame}); },
                                                    {"requires the cluster boundary"});
        // Keep the same shell and orbital counts so a size check cannot mask the error.
        numbers[0] = z >= 17 ? 15 : 7;
        method.build({context, frame});
        numbers[0] = z;
        qm::expect_throw_has<std::invalid_argument>([&] { method.launch({context, frame, 0, 0}); },
                                                    {"requires the cluster boundary"});
    }
}
