/// @file tests/cpu/semiempirical/test_gfn2.cpp
/// @brief GFN2 basis, launch validation and molecular reference values.

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/evaluate/single_point.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"
#include "atomiverse/cpu/units/frame.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "support/reference.h"
#include "support/wrapped_molecule.h"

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

// xtb 6.8.0 (103e542), h2o_gfn2, same neutral singlet gradient settings as below.
TEST(GFN2, LaunchRejectsSkinOnlyCoverageAfterStretch)
{
    // Both H atoms stay in the stored list. Only the interaction cutoff is exceeded.
    auto frame = qm::make_water();
    frame.box = cpu::Box{};
    cpu::NeighborList<> neighbor(1.55, .30);
    cpu::FramePairs pairs(frame, neighbor);
    auto& context = pairs.context().runtime;
    ASSERT_EQ(context.md.full_pair_list->total_pairs, 6);
    GFN2 method;
    method.build({context, frame});
    method.launch({context, frame, 0, 0, false});
    EXPECT_NEAR(method.last_energy(), -137.9721528920, 1e-4);
    frame.span(kAtom_x)[1] = 1.10;
    EXPECT_THROW(method.launch({context, frame}), std::runtime_error);
    EXPECT_TRUE(method.last_charges().empty());
    EXPECT_TRUE(std::isnan(method.last_energy()));
    EXPECT_EQ(method.last_scc_iterations(), 0);
    EXPECT_NEAR(frame.meta.get(kEnergy), -137.9721528920, 1e-4);
}

TEST(GFN2, LaunchChecksUnwrappedCutoffInRunUnits)
{
    for (double origin : {0., 70., 100.})
    {
        SCOPED_TRACE(origin);
        auto frame = qm::make_h2(1.);
        frame.box = cpu::Box{};
        frame.span(kAtom_x)[0] += origin;
        frame.span(kAtom_x)[1] += origin;
        cpu::NeighborList<> neighbor(0.999999999999999, .3);
        cpu::FramePairs pairs(frame, neighbor);
        const auto ctx = pairs.context();
        auto rows = *ctx.runtime.md.full_pair_list;
        ctx.runtime.md.full_pair_list = &rows;
        GFN2 method;
        method.build({ctx.runtime, frame});
        EXPECT_THROW(method.launch({ctx.runtime, frame}), std::runtime_error);
        EXPECT_EQ(method.last_scc_iterations(), 0);
        rows.cutoff = 1.000000000000001;
        EXPECT_NO_THROW(method.launch({ctx.runtime, frame}));
    }
}

TEST(GFN2, LaunchChecksExactCutoffAfterRotation)
{
    // Each stored triple has exactly the stated length in binary, even
    // when squaring its components requires more than 53 bits.
    for (auto [x, y, z, cutoff] : {std::array{21 / 16., 0., 0., 21 / 16.},
                                   {19 / 16., 8 / 16., 4 / 16., 21 / 16.},
                                   {15 / 16., 0., 0., 15 / 16.},
                                   {11 / 16., 10 / 16., 2 / 16., 15 / 16.},
                                   {1.572, 0., 0., 1.572},
                                   {1.048, 1.048, .524, 1.572},
                                   {1.50945, 0., 0., 1.50945},
                                   {1.10693, 1.0063, .20126, 1.50945}})
    {
        SCOPED_TRACE(x);
        auto frame = qm::make_h2(x);
        frame.box = cpu::Box{};
        frame.span(kAtom_y)[1] = y;
        frame.span(kAtom_z)[1] = z;
        cpu::NeighborList<> neighbor(cutoff, .3);
        cpu::FramePairs pairs(frame, neighbor);
        const auto ctx = pairs.context();
        auto rows = *ctx.runtime.md.full_pair_list;
        ctx.runtime.md.full_pair_list = &rows;
        GFN2 method;
        method.build({ctx.runtime, frame});
        EXPECT_NO_THROW(method.launch({ctx.runtime, frame}));
        rows.cutoff = std::nextafter(cutoff, 0.);
        EXPECT_THROW(method.launch({ctx.runtime, frame}), std::runtime_error);
        EXPECT_EQ(method.last_scc_iterations(), 0);
    }
}

TEST(GFN2, LaunchChecksInputDistanceAcrossPeriodicFace)
{
    for (double origin : {0., -0.25 - 0x1p-49, -0.25 + 0x1p-49})
    {
        SCOPED_TRACE(origin);
        for (double cutoff : {0.999999999999999, 1., 1.000000000000001})
        {
            SCOPED_TRACE(cutoff);
            auto frame = qm::make_h2(1.);
            frame.span(kAtom_x)[0] = origin;
            frame.span(kAtom_x)[1] = origin + 1.;
            ASSERT_EQ(frame.span(kAtom_x)[1] - frame.span(kAtom_x)[0], 1.);
            GFN2 method;
            cpu::Evaluate driver;
            driver.set_units("metal");
            driver.set_neighbor(cpu::NeighborList<>(cutoff, .3));
            driver.on(evaluate::Phase::evaluate).add_ref(method);
            // A second pass must see the same separation even when the
            // first wrapped a coordinate that loses bits in the cell.
            for (int pass = 0; pass < 2; ++pass)
            {
                SCOPED_TRACE(pass);
                if (cutoff < 1.)
                {
                    EXPECT_THROW(driver.run(frame), std::runtime_error);
                    EXPECT_EQ(method.last_scc_iterations(), 0);
                }
                else
                {
                    EXPECT_NO_THROW(driver.run(frame));
                    EXPECT_TRUE(std::isfinite(method.last_energy()));
                }
            }
        }
    }
}

TEST(GFN2, LaunchRequiresListedPartnerAtCutoff)
{
    auto frame = qm::make_h2(1.);
    GFN2 method;
    cpu::Evaluate driver;
    driver.set_units("metal");
    driver.set_neighbor(cpu::NeighborList<>(1., 0.));
    driver.on(evaluate::Phase::evaluate).add_ref(method);
    // The provider enumerates strictly inside cutoff + skin.
    EXPECT_THROW(driver.run(frame), std::runtime_error);
    EXPECT_EQ(method.last_scc_iterations(), 0);
    cpu::Evaluate padded;
    padded.set_units("metal");
    padded.set_neighbor(cpu::NeighborList<>(1.01, 0.));
    padded.on(evaluate::Phase::evaluate).add_ref(method);
    EXPECT_NO_THROW(padded.run(frame));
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

namespace
{
// xtb 6.8.0 (103e542), neutral singlets with XYZ coordinates in Å in gfn2_ps.npy.
// --gfn 2 --grad --chrg 0 --uhf 0 --etemp 0 --acc 0.0005 --iterations 250 --norestart --parallel 1 --json
// gradient SCF energy and negative derivatives (27.211386245988 eV/Eh,
// 1.8897261245650618 Bohr/Å), xtbout.json partial charges.
struct Molecule
{
    std::string name;
    double energy{};
    std::vector<std::array<double, 8>> atoms; // Z, x, y, z, q, Fx, Fy, Fz

    void read(atv_test::Reference& in) { in(name, energy, atoms); }
};

// xtb 6.8.0 (103e542), mol.xyz --gfn 2 --chrg 0 --uhf 0 --acc 0.01 --grad --norestart --json.
// TOTAL ENERGY, partial charges and signed forces from the gradient block,
// converted as above. Archived xtb.jsonl at b8e7e3a61c7e, rows 1-4.
const std::array<Molecule, 4> molecules{
    {{"h2o_gfn2",
      -137.9721528920,
      {{8, 0, 0, 0, -0.56298958, 0.1600932871, 0.2341292885, 0},
       {1, 0.960000000028, 0, 0, 0.28150656, 0.0275682562, -0.1922635623, 0},
       {1, -0.240000000007, 0.930000000027, 0, 0.28148303, -0.1876615433, -0.0418657262, 0}}},
     {"h2o_gfn2_offeq_grad",
      -137.6522003956,
      {{8, 0, 0, 0, -0.54856706, 3.8691512422, 0.0999025788, 0},
       {1, 1.10000000003, 0, 0, 0.27120137, -3.8829284519, -0.008330978, 0},
       {1, -0.240000000007, 0.930000000027, 0, 0.27736569, 0.0137772097, -0.0915716008, 0}}},
     {"h2o_gfn2_rotated_grad",
      -137.6522003956,
      {{8, 1.25000000004, -0.500000000015, 0.750000000022, -0.54856706, 1.3563187999, 2.6127350211, -2.5128324423},
       {1, 1.61666666671, 0.23333333334, 0.016666666667, 0.27120137, -1.2998634693, -2.5913959606, 2.5830649827},
       {1, 1.79000000005, -0.35000000001, 1.53000000005, 0.27736569, -0.0564553306, -0.0213390605, -0.0702325404}}},
     {"formamide_gfn2_grad",
      -289.5114420048,
      {{6, 0.030000000001, -0.01, 0.020000000001, 0.25394772, 2.0461249258, 0.3671895136, 0.2859441853},
       {8, 1.24000000004, 0.070000000002, -0.040000000001, -0.41600484, 0.0548993246, -0.5785525431, -0.1400543046},
       {7, -0.68000000002, 1.12000000003, 0.090000000003, -0.25235832, -1.195857642, -0.5953017682, -0.0957921123},
       {1, -0.450000000013, -0.990000000029, 0.120000000004, 0.02109207, -0.5391888015, 0.2249847908, -0.0786088561},
       {1, -0.190000000006, 1.98000000006, -0.080000000002, 0.21171198, -0.0486140371, 0.0871017791, -0.0054077381},
       {1, -1.67000000005, 1.03000000003, -0.030000000001, 0.18161138, -0.3173637698, 0.4945782279, 0.0339188257}}}}};

TEST(GFN2, SinglePointPublishesMolecularForcesInFrameUnits)
{
    GFN2 method;
    auto water = qm::make_water();
    water.span(kAtom_fx)[0] = 42.;
    cpu::single_point(water, method);
    EXPECT_NEAR(method.last_energy(), molecules[0].energy, 1e-4);
    EXPECT_NEAR(water.span(kAtom_fx)[0], molecules[0].atoms[0][5], 1e-3);

    auto nano = units::convert(water, "nano");
    cpu::single_point(nano, method);
    EXPECT_DOUBLE_EQ(method.last_energy(), nano.meta.get(kEnergy));
    const auto result = units::convert(nano, "metal");
    EXPECT_NEAR(result.meta.get(kEnergy), molecules[0].energy, 1e-4);
    EXPECT_NEAR(result.span(kAtom_fx)[1], molecules[0].atoms[1][5], 1e-3);

    water.span(kAtom_x)[0] = std::numeric_limits<StorageReal>::quiet_NaN();
    EXPECT_THROW(cpu::single_point(water, method), std::invalid_argument);
    EXPECT_TRUE(std::isnan(method.last_energy()));
    EXPECT_TRUE(method.last_charges().empty());
}

TEST(GFN2, SinglePointBorrowsMolecularComponent)
{
    auto concrete = qm::make_water();
    auto borrowed = concrete;
    GFN2 method;
    cpu::single_point(concrete, method);
    cpu::Component& component = method;
    cpu::single_point(borrowed, component);
    EXPECT_EQ(borrowed.meta.get(kEnergy), concrete.meta.get(kEnergy));
    EXPECT_EQ(method.last_energy(), concrete.meta.get(kEnergy));
    for (int i = 0; i < concrete.nlocal(); ++i)
    {
        EXPECT_EQ(borrowed.span(kAtom_charge)[i], concrete.span(kAtom_charge)[i]);
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            EXPECT_EQ(borrowed.span(key)[i], concrete.span(key)[i]);
    }
}

TEST(GFN2, LaunchMatchesTaggedMoleculesAcrossPeriodicFaces)
{
    for (const auto& molecule : molecules)
    {
        SCOPED_TRACE(molecule.name);
        const int n = static_cast<int>(molecule.atoms.size());
        cpu::Frame frame(n);
        // Several images lie in each row, including copies of the centre.
        frame.box = cpu::Box::cubic(4.);
        for (int i = 0; i < n; ++i)
        {
            const auto& atom = molecule.atoms[n - 1 - i];
            frame.span(kAtom_tag)[i] = 10 + n - 1 - i;
            frame.span(kAtom_atomic_number)[i] = static_cast<int>(atom[0]);
            frame.span(kAtom_x)[i] = atom[1];
            frame.span(kAtom_y)[i] = atom[2];
            frame.span(kAtom_z)[i] = atom[3];
        }
        units::annotate(frame, "metal");
        auto run = units::convert(frame, "nano");
        cpu::Evaluate driver;
        driver.set_units("nano");
        driver.set_neighbor(cpu::NeighborList<>(.5, .03));
        driver.set_evaluator(GFN2{});
        driver.run(run);
        const auto result = units::convert(run, "metal");
        EXPECT_NEAR(result.meta.get(kEnergy), molecule.energy, 1e-4);
        for (int i = 0; i < n; ++i)
        {
            const auto& atom = molecule.atoms.at(result.span(kAtom_tag)[i] - 10);
            EXPECT_EQ(result.span(kAtom_atomic_number)[i], atom[0]);
            EXPECT_NEAR(result.span(kAtom_charge)[i], atom[4], 1e-5);
            EXPECT_NEAR(result.span(kAtom_fx)[i], atom[5], 1e-3);
            EXPECT_NEAR(result.span(kAtom_fy)[i], atom[6], 1e-3);
            EXPECT_NEAR(result.span(kAtom_fz)[i], atom[7], 1e-3);
        }
    }
}

TEST(GFN2, LaunchRefreshesMolecularRowsAndSpecies)
{
    auto frame = qm::make_water();
    frame.box = cpu::Box{};
    cpu::NeighborList<> neighbor(1.7, .3);
    cpu::FramePairs pairs(frame, neighbor);
    auto& context = pairs.context().runtime;
    GFN2 method;
    method.build({context, frame});
    method.launch({context, frame, 0, 0, false});
    EXPECT_NEAR(method.last_energy(), molecules[0].energy, 1e-4);
    frame.meta.get(kEnergy) = 0.;
    std::swap(frame.span(kAtom_atomic_number)[0], frame.span(kAtom_atomic_number)[1]);
    std::swap(frame.span(kAtom_tag)[0], frame.span(kAtom_tag)[1]);
    frame.span(kAtom_x)[0] = 1.10;
    frame.span(kAtom_x)[1] = 0.;
    std::copy_n(frame.span(kAtom_x).data(), 3, pairs.context().frame.span(kAtom_x).data());
    neighbor.launch(pairs.context());
    method.launch({context, frame});
    EXPECT_NEAR(method.last_energy(), molecules[1].energy, 1e-4);
    for (int i = 0; i < 3; ++i)
    {
        const auto& atom = molecules[1].atoms.at(frame.span(kAtom_tag)[i] - 1);
        EXPECT_NEAR(method.last_charges()[i], atom[4], 1e-5);
        EXPECT_NEAR(frame.span(kAtom_fx)[i], atom[5], 1e-3);
        EXPECT_NEAR(frame.span(kAtom_fy)[i], atom[6], 1e-3);
        EXPECT_NEAR(frame.span(kAtom_fz)[i], atom[7], 1e-3);
    }
}

TEST(GFN2, EvaluateUsesPrivateRowsAsMoleculeExpands)
{
    auto parent = qm::make_h2();
    cpu::FramePairs pairs(parent, 1., cpu::NeighborListMode::Half);
    auto& runtime = pairs.context().runtime;
    auto frame = qm::make_water();
    GFN2 method;
    method.prepare({runtime, frame});
    // Only evaluate() may refresh the private list. A driver launch
    // must never use the physical input as the normalized snapshot.
    EXPECT_THROW(method.launch({runtime, frame}), std::logic_error);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[1], static_cast<StorageReal>(.96));
    method.evaluate({runtime, frame, 0, 0, false});
    EXPECT_NEAR(frame.meta.get(kEnergy), molecules[0].energy, 1e-4);
    frame.meta.get(kEnergy) = 0.;
    frame.span(kAtom_x)[1] = 1.10;
    method.evaluate({runtime, frame});
    EXPECT_NEAR(frame.meta.get(kEnergy), molecules[1].energy, 1e-4);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], molecules[1].atoms[0][5], 1e-3);
    EXPECT_NEAR(frame.span(kAtom_fx)[1], molecules[1].atoms[1][5], 1e-3);
}

TEST(GFN2, CalcEnergyPreservesWrappedConstFrame)
{
    auto frame = qm::make_stretched_water();
    GFN2 method;
    EXPECT_TRUE(method.calc_energy(std::as_const(frame)).converged);
    EXPECT_NEAR(method.last_energy(), molecules[1].energy, 1e-4);
    EXPECT_EQ(frame.meta.get(kEnergy), 0.);
    atv_test::expect_wrap_changes_nothing(frame, [&](cpu::Frame& f) { method.calc_forces(f); }, 1e-8);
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

TEST(GFN2, CalcForcesMatchesSpinPolarizedMolecules)
{
    // tblite 0.8.0, GFN2-xTB, neutral, uhf=M-1, spin-polarization 0 and 1,
    // 0 K, accuracy 1e-4, max-iter 500. Energy and relaxed shift in eV.
    // Z, xyz [Å], charges [e], negative gradient [eV/Å]. 27.211386245988 eV/Eh,
    // 1.8897261245650618 Bohr/Å. Omitting the interaction matches scale zero.
    const auto check = [](int multiplicity, double shared, double shift, const Molecule& molecule) {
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
        GFN2 common{0, multiplicity};
        GFN2 method{0, multiplicity};
        method.set_spin_polarization(1.);
        cpu::Frame shared_frame = frame;
        const auto evaluate = [](GFN2& model, cpu::Frame& geometry) {
            model.set_max_iter(500);
            model.set_convergence(2e-9);
            model.calc_forces(geometry);
            EXPECT_LT(model.last_scc_residual(), model.tol());
        };
        evaluate(common, shared_frame);
        evaluate(method, frame);
        EXPECT_NEAR(common.last_energy(), shared, 1e-4);
        EXPECT_NEAR(method.last_energy(), molecule.energy, 1e-4);
        EXPECT_NEAR(method.last_energy() - common.last_energy(), shift, 1e-4);
        ASSERT_EQ(method.last_charges().size(), molecule.atoms.size());
        for (std::size_t i = 0; i < molecule.atoms.size(); ++i)
        {
            const auto& atom = molecule.atoms[i];
            EXPECT_NEAR(method.last_charges()[i], atom[4], 1e-4);
            EXPECT_NEAR(frame.span(kAtom_fx)[i], atom[5], 1e-3);
            EXPECT_NEAR(frame.span(kAtom_fy)[i], atom[6], 1e-3);
            EXPECT_NEAR(frame.span(kAtom_fz)[i], atom[7], 1e-3);
        }
        // Check stability against a tighter final exact SCC solve (1e-10 Eh).
        const double energy = method.last_energy();
        method.set_convergence(2e-10);
        method.calc_forces(frame);
        EXPECT_NEAR(energy, method.last_energy(), 1e-10 * 27.211386245988);

        // At zero scale the same orbitals must give identical results, even after a split solve.
        method.set_spin_polarization(0.);
        EXPECT_TRUE(std::isnan(method.last_energy()));
        EXPECT_TRUE(method.last_charges().empty());
        EXPECT_EQ(method.last_scc_iterations(), 0);
        EXPECT_EQ(method.last_scc_residual(), 0.);
        evaluate(method, frame);
        EXPECT_DOUBLE_EQ(method.last_energy(), common.last_energy());
        EXPECT_TRUE(std::ranges::equal(method.last_charges(), common.last_charges()));
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            for (std::size_t i = 0; i < molecule.atoms.size(); ++i)
                EXPECT_DOUBLE_EQ(frame.span(key)[i], shared_frame.span(key)[i]);
        }
    };
    check(2, -96.92236607057697, -0.385492362061413,
          {"CH3",
           -97.30785843263833,
           {
               {6, 0, 0, 0, -0.14606381045315553, 0.0658392581888323, 0.17536060273851317, 0.03319807182520776},
               {1, 1.09, 0.03, 0.02, 0.04759173020560237, -0.7181583284607443, -0.021258898226496924,
                -0.020319088033318885},
               {1, -0.56, 0.94, -0.04, 0.04866215895512083, 0.39107507678837633, -0.7970383668571929,
                0.02728891475756709},
               {1, -0.51, -0.96, 0.05, 0.04980992129243256, 0.26124399348353505, 0.6429366623451755,
                -0.04016789854945592},
           }});
    check(
        3, -79.81693124178963, -1.3516582974999096,
        {"CH2",
         -81.16858953928956,
         {
             {6, 0, 0, 0, -0.1287187221725976, -0.18200091268551297, 2.318797311829091, 0.23581034131603454},
             {1, 1.08, 0.08, -0.02, 0.0682012917645538, -0.4779755147441804, -0.5138611145281763, -0.03883251328448836},
             {1, -0.63, 0.94, 0.11, 0.060517430408047135, 0.6599764274296922, -1.804936197300915, -0.1969778280315462},
         }});
    check(
        3, -214.63331455515802, -0.757878447503515,
        {"O2",
         -215.3911930026614,
         {
             {8, 0, 0, 0, 4.884981308350689e-15, 6.428917998284721, 0.932438488300837, 0.6870599387479878},
             {8, 1.31, 0.19, 0.14, -6.217248937900877e-15, -6.428917998284721, -0.932438488300837, -0.6870599387479878},
         }});
    check(2, -94.5446230093965, -0.22865320745397355,
          {"PH2",
           -94.77327621685066,
           {
               {15, 0, 0, 0, -0.12335292947524451, 0.08266380671882839, 0.6713205010409726, 0.02541649260047306},
               {1, 1.4, 0.05, -0.03, 0.0670464416266634, -0.12353400587615367, -0.0009715919372505952,
                0.002787103174295188},
               {1, -0.08, 1.43, 0.06, 0.05630648784857817, 0.0408701991573249, -0.6703489091037222,
                -0.028203595774768258},
           }});
    check(2, -10.707211470600663, -0.974507769934446,
          {"H",
           -11.68171924053511,
           {
               {1, 0, 0, 0, -2.220446049250313e-16, 0, 0, 0},
           }});
}

enum class Operation
{
    energy,
    forces,
    reordered,
    rotated
};

class GFN2Reference : public testing::TestWithParam<std::tuple<int, Operation>>
{
};

TEST_P(GFN2Reference, LaunchMatchesThirdPeriodMolecules)
{
    const auto [index, operation] = GetParam();
    auto molecule = atv_test::Reference::load<std::vector<Molecule>>("gfn2_ps").at(index);
    SCOPED_TRACE(molecule.name);
    if (operation == Operation::reordered)
        std::ranges::reverse(molecule.atoms);
    if (operation == Operation::rotated)
    {
        const Vec3 rotation[] = {{0.36, -0.8, 0.48}, {0.48, 0.6, 0.64}, {-0.8, 0, 0.6}};
        constexpr double shift[] = {2.2, -0.42, 1.81};
        for (auto& atom : molecule.atoms)
        {
            const auto original = atom;
            for (int k = 0; k < 3; ++k)
            {
                const auto& r = rotation[k];
                atom[1 + k] = r.dot({original[1], original[2], original[3]}) + shift[k];
                atom[5 + k] = r.dot({original[5], original[6], original[7]});
            }
        }
    }
    cpu::Frame frame(static_cast<LocalInt>(molecule.atoms.size()));
    frame.box = cpu::Box::cubic(60.);
    for (std::size_t i = 0; i < molecule.atoms.size(); ++i)
    {
        const auto& atom = molecule.atoms[i];
        frame.span(kAtom_atomic_number)[i] = static_cast<int>(atom[0]);
        frame.span(kAtom_x)[i] = static_cast<StorageReal>(atom[1]);
        frame.span(kAtom_y)[i] = static_cast<StorageReal>(atom[2]);
        frame.span(kAtom_z)[i] = static_cast<StorageReal>(atom[3]);
        frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] = frame.span(kAtom_fz)[i] = 0;
    }
    frame.meta.get(kEnergy) = 0;
    GFN2 method;
    method.set_max_iter(250);
    if (operation == Operation::energy)
    {
        method.calc_energy(frame);
    }
    else
    {
        method.calc_forces(frame);
    }
    EXPECT_LT(method.last_scc_residual(), 1e-8);
    EXPECT_NEAR(method.last_energy(), molecule.energy, 1e-4);
    EXPECT_EQ(frame.meta.get(kEnergy), method.last_energy());
    ASSERT_EQ(method.last_charges().size(), molecule.atoms.size());
    double total = 0;
    for (std::size_t i = 0; i < molecule.atoms.size(); ++i)
    {
        const auto& atom = molecule.atoms[i];
        EXPECT_NEAR(method.last_charges()[i], atom[4], 1e-5);
        EXPECT_EQ(frame.span(kAtom_charge)[i], static_cast<StorageReal>(method.last_charges()[i]));
        total += method.last_charges()[i];
        if (operation != Operation::energy)
        {
            EXPECT_NEAR(frame.span(kAtom_fx)[i], atom[5], 1e-3);
            EXPECT_NEAR(frame.span(kAtom_fy)[i], atom[6], 1e-3);
            EXPECT_NEAR(frame.span(kAtom_fz)[i], atom[7], 1e-3);
        }
    }
    EXPECT_LT(std::abs(total), 1e-12);
}

INSTANTIATE_TEST_SUITE_P(PhosphorusSulfur, GFN2Reference,
                         testing::Combine(testing::Range(0, 6),
                                          testing::Values(Operation::energy, Operation::forces, Operation::reordered,
                                                          Operation::rotated)));
} // namespace

// xtb 6.8.0 (103e542) mol.xyz --gfn 2 --chrg 0 --uhf 1 --etemp 0 --grad --acc 0.0001 --iterations 500 --norestart --json
// Z, x, y, z in Å, charge in e, negative gradient in eV/Å. Energy in eV.
TEST(GFN2, LaunchMatchesPhosphinoDoublet)
{
    const std::array<std::array<double, 8>, 3> atoms{{
        {15, 0, 0, 0, -0.12320132, 0.10576638909, 0.699068728279, 0.026016615637},
        {1, 1.40, 0.05, -0.03, 0.06697957, -0.14484678592, -0.004920853923, 0.003114120535},
        {1, -0.08, 1.43, 0.06, 0.05622176, 0.03908039683, -0.694147874356, -0.029130736172},
    }};
    cpu::Frame frame(3);
    frame.box = cpu::Box::cubic(60.);
    for (std::size_t i = 0; i < atoms.size(); ++i)
    {
        frame.span(kAtom_atomic_number)[i] = static_cast<int>(atoms[i][0]);
        frame.span(kAtom_x)[i] = static_cast<StorageReal>(atoms[i][1]);
        frame.span(kAtom_y)[i] = static_cast<StorageReal>(atoms[i][2]);
        frame.span(kAtom_z)[i] = static_cast<StorageReal>(atoms[i][3]);
        frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] = frame.span(kAtom_fz)[i] = 0;
    }
    GFN2 method{0, 2};
    method.set_max_iter(250);
    method.calc_forces(frame);
    EXPECT_NEAR(method.last_energy(), -94.54462298359586, 1e-4);
    ASSERT_EQ(method.last_charges().size(), atoms.size());
    for (std::size_t i = 0; i < atoms.size(); ++i)
    {
        EXPECT_NEAR(method.last_charges()[i], atoms[i][4], 1e-5);
        EXPECT_NEAR(frame.span(kAtom_fx)[i], atoms[i][5], 1e-3);
        EXPECT_NEAR(frame.span(kAtom_fy)[i], atoms[i][6], 1e-3);
        EXPECT_NEAR(frame.span(kAtom_fz)[i], atoms[i][7], 1e-3);
    }
}
