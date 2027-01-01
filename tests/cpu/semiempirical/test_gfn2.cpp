/// @file tests/cpu/semiempirical/test_gfn2.cpp
/// @brief GFN2 basis and launch validation before self-consistency.

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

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

namespace
{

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

TEST(GFN2, ElectricFieldDefaultsToZero)
{
    const GFN2 method;
    EXPECT_EQ(method.electric_field(), (std::array<double, 3>{}));
}

TEST(GFN2, SetElectricFieldReplacesAllComponents)
{
    GFN2 method;
    const std::array<double, 3> field{0.001, -0.002, 0.003};
    method.set_electric_field(field);
    EXPECT_EQ(method.electric_field(), field);
    method.set_electric_field({});
    EXPECT_EQ(method.electric_field(), (std::array<double, 3>{}));
}

TEST(GFN2, SetElectricFieldRejectsNonzeroLatticeField)
{
    GFN2 method(0, 1, DftbBoundary::lattice);
    EXPECT_THROW(method.set_electric_field({0, 0.001, 0}), std::invalid_argument);
    EXPECT_EQ(method.electric_field(), (std::array<double, 3>{}));
    EXPECT_NO_THROW(method.set_electric_field({}));
}

TEST(GFN2, SetElectricFieldRejectsNonfiniteComponentsWithoutMutation)
{
    GFN2 method;
    const std::array<double, 3> field{0.001, 0, 0};
    method.set_electric_field(field);
    for (double value : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
    {
        EXPECT_THROW(method.set_electric_field({0, 0, value}), std::invalid_argument);
        EXPECT_EQ(method.electric_field(), field);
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
        EXPECT_NE(msg.find("H/C/N/O/F/P/S"), std::string::npos);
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

TEST(GFN2, ConstructorRejectsOpenShellLattice)
{
    EXPECT_THROW((GFN2{0, 3, DftbBoundary::lattice}), std::invalid_argument);
}

TEST(GFN2, ConstructorRejectsChargedLattice)
{
    EXPECT_THROW((GFN2{1, 1, DftbBoundary::lattice}), std::invalid_argument);
}

TEST(GFN2, BuildRejectsSlabForLattice)
{
    GFN2 method(0, 1, DftbBoundary::lattice);
    auto frame = qm::make_water();
    frame.box = cpu::Box(Mat3::diagonal(6., 6., 6.), {true, true, false});
    cpu::Context context;
    cpu::PairList full;
    full.cutoff = 27.;
    context.md.full_pair_list = &full;
    EXPECT_THROW(method.build({context, frame}), std::invalid_argument);
}

TEST(GFN2, BuildRequiresNeighborProviderForLattice)
{
    GFN2 method(0, 1, DftbBoundary::lattice);
    auto frame = qm::make_water();
    frame.box = cpu::Box::cubic(6.);
    cpu::Context context;
    EXPECT_THROW(method.build({context, frame}), std::invalid_argument);
}

TEST(GFN2, ConstructorRejectsInvalidSpinCoupling)
{
    EXPECT_THROW((GFN2{0, 1, DftbBoundary::cluster, std::numeric_limits<double>::infinity()}), std::invalid_argument);
    EXPECT_THROW((GFN2{0, 1, DftbBoundary::lattice, 1.}), std::invalid_argument);
}

TEST(GFN2, SetSpinPolarizationProtectsPreparedOrbitalChannels)
{
    auto h2 = qm::make_h2();
    GFN2 method{0, 3};
    cpu::FramePairs pairs(h2, 2., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
    method.build({ctx, h2});
    EXPECT_THROW(method.set_spin_polarization(1.), std::logic_error);
    EXPECT_EQ(method.spin_scale(), 0.);
    method.destroy({ctx, h2});
    method.set_spin_polarization(1.);
    method.build({ctx, h2});
    method.set_spin_polarization(0.5);
    EXPECT_THROW(method.set_spin_polarization(0.), std::logic_error);
    EXPECT_EQ(method.spin_scale(), 0.5);
    method.destroy({ctx, h2});
}

} // namespace
