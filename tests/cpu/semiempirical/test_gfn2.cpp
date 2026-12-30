/// @file tests/cpu/semiempirical/test_gfn2.cpp
/// @brief GFN2 basis, launch validation and molecular reference values.

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "support/reference.h"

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
        EXPECT_NE(msg.find("H/C/N/O/F/P/S"), std::string::npos);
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
    cpu::Context context;
    method.build({context, frame});
    method.launch({context, frame, 0, 0, operation != Operation::energy});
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
    cpu::Context context;
    method.build({context, frame});
    method.launch({context, frame, 0, 0, true});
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
