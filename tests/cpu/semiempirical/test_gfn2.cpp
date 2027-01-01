/// @file tests/cpu/semiempirical/test_gfn2.cpp
/// @brief GFN2 basis, launch validation and molecular reference values.

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/unit_constants.h"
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

TEST(GFN2, LastMomentsRequireConvergedCluster)
{
    for (auto boundary : {DftbBoundary::cluster, DftbBoundary::lattice})
    {
        const GFN2 method(0, 1, boundary);
        EXPECT_THROW((void)method.last_dipole(), std::logic_error);
        EXPECT_THROW((void)method.last_quadrupole(), std::logic_error);
    }
}

TEST(GFN2, LastOrbitalEnergiesMatchNeutralWaterAndItsCation)
{
    // xtb 6.8.0 water.xyz --gfn 2 --chrg Q --uhf Q --etemp T --acc 0.0005
    // --iterations 250 --norestart --parallel 1 --json. Coordinates below in Angstrom.
    // xtbout.json reports levels and gap in eV and occupations in e to eight
    // decimals. Use the 1e-4 eV and 1e-5 e acceptance limits at 1e-8 e SCC.
    auto frame = qm::make_water();
    frame.span(kAtom_x)[1] = 0.9572;
    frame.span(kAtom_x)[2] = -0.239;
    frame.span(kAtom_y)[2] = 0.927;
    const auto check = [&](int charge, double temperature, const std::array<double, 6>& levels,
                           const std::array<double, 6>& occupations, double gap) {
        GFN2 method{charge, charge + 1, DftbBoundary::cluster, 0., temperature};
        method.set_convergence(1e-8);
        method.set_max_iter(250);
        cpu::Context ctx;
        method.build({ctx, frame});
        method.launch({ctx, frame, 0, 0, false});
        ASSERT_EQ(method.last_orbital_energies().size(), levels.size());
        ASSERT_EQ(method.last_occupations().size(), occupations.size());
        for (std::size_t i = 0; i < levels.size(); ++i)
        {
            EXPECT_NEAR(method.last_orbital_energies()[i], levels[i], 1e-4);
            EXPECT_NEAR(method.last_occupations()[i], occupations[i], 1e-5);
        }
        EXPECT_NEAR(method.last_homo_lumo_gap(), gap, 1e-4);
    };
    check(0, 10000., {-18.55221423, -15.41585016, -14.00788352, -12.17891769, 2.47655738, 6.70992630},
          {1.99999977, 1.99999111, 1.99995443, 1.99961951, 0.00043201, 0.00000318}, 14.65547506);
    check(1, 0., {-29.95438820, -27.03877538, -25.91634928, -24.51467449, -7.11406421, -2.59952346},
          {2., 2., 2., 1., 0., 0.}, 17.40061027);
}

TEST(GFN2, LastHomoLumoGapRequiresBothFrontierLevels)
{
    auto frame = qm::make_h2();
    for (int charge : {2, -2})
    {
        GFN2 method{charge};
        cpu::Context ctx;
        method.build({ctx, frame});
        method.launch({ctx, frame, 0, 0, false});
        EXPECT_EQ(method.last_orbital_energies().size(), 2U);
        EXPECT_TRUE(std::isnan(method.last_homo_lumo_gap()));
    }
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

TEST(GFN2, LastBondOrdersMatchesFullMolecularMatrices)
{
    // tblite 0.8.0 GFN2-xTB singlepoint, neutral singlets, 0 K, accuracy 1e-4,
    // max-iter 500. Benzene, formaldehyde and distorted formaldehyde.
    // gfn2_wiberg.npy stores energy [eV], (Z, xyz [Å], q [e]) and bond-orders
    // in row order. 1.8897261245650618 Bohr/Å, 27.211386245988 eV/Eh.
    // xtb 6.8.0 --gfn 2 --wbo --acc 0.0001 --etemp 0 agrees on printed
    // entries. Its 2e-9 e wavefunction threshold sets the SCC tolerance.
    struct Reference
    {
        double energy{};
        std::vector<std::array<double, 5>> atoms;
        std::vector<double> orders;

        void read(atv_test::Reference& in) { in(energy, atoms, orders); }
    };
    GFN2 method;
    method.set_convergence(2e-9);
    method.set_max_iter(500);
    const auto cases = atv_test::Reference::load<std::vector<Reference>>("gfn2_wiberg");
    ASSERT_EQ(cases.size(), 3U);
    for (const auto& ref : cases)
    {
        SCOPED_TRACE(ref.energy);
        const auto n = ref.atoms.size();
        cpu::Frame frame(static_cast<LocalInt>(n));
        frame.box = cpu::Box::cubic(20.);
        for (std::size_t i = 0; i < n; ++i)
        {
            const auto& atom = ref.atoms[i];
            frame.span(kAtom_atomic_number)[i] = static_cast<int>(atom[0]);
            frame.span(kAtom_x)[i] = static_cast<StorageReal>(atom[1]);
            frame.span(kAtom_y)[i] = static_cast<StorageReal>(atom[2]);
            frame.span(kAtom_z)[i] = static_cast<StorageReal>(atom[3]);
        }
        method.calc_energy(frame);
        const auto orders = method.last_bond_orders();
        ASSERT_EQ(orders.size(), n * n);
        ASSERT_EQ(ref.orders.size(), orders.size());
        ASSERT_EQ(method.last_charges().size(), n);
        EXPECT_NEAR(method.last_energy(), ref.energy, 1e-4);
        for (std::size_t i = 0; i < n; ++i)
        {
            EXPECT_NEAR(method.last_charges()[i], ref.atoms[i][4], 1e-4);
            EXPECT_EQ(orders[i * n + i], 0.);
            for (std::size_t j = 0; j < n; ++j)
            {
                EXPECT_EQ(orders[i * n + j], orders[j * n + i]);
                EXPECT_NEAR(orders[i * n + j], ref.orders[i * n + j], 1e-5) << i << ", " << j;
            }
        }
    }
}

TEST(GFN2, LastBondOrdersIncludesSpinDensity)
{
    // xtb 6.8.0 --gfn 2 --wbo --uhf 2 --etemp 0 --acc 0.0001,
    // neutral O2 at 1.21 Å. The wbo file reports 2.0000000000000013.
    auto frame = qm::make_h2(1.21);
    frame.span(kAtom_atomic_number)[0] = frame.span(kAtom_atomic_number)[1] = 8;
    GFN2 method{0, 3};
    method.set_convergence(2e-9);
    method.calc_forces(frame);
    EXPECT_NEAR(method.last_bond_orders().at(1), 2., 1e-5);
}

TEST(GFN2, LastBondOrdersClearsOnInputChangeOrFailure)
{
    GFN2 method;
    auto frame = qm::make_water();
    EXPECT_TRUE(method.last_bond_orders().empty());
    method.calc_energy(frame);
    ASSERT_EQ(method.last_bond_orders().size(), 9U);
    method.set_electric_field({0.001, 0., 0.});
    EXPECT_TRUE(method.last_bond_orders().empty());
    method.calc_energy(frame);
    ASSERT_EQ(method.last_bond_orders().size(), 9U);
    method.set_convergence(2e-9);
    EXPECT_TRUE(method.last_bond_orders().empty());
    method.calc_energy(frame);
    ASSERT_EQ(method.last_bond_orders().size(), 9U);
    frame.span(kAtom_atomic_number)[0] = 2;
    EXPECT_THROW(method.calc_energy(frame), std::runtime_error);
    EXPECT_TRUE(method.last_bond_orders().empty());
}

TEST(GFN2, ConstructorRejectsInvalidSpinCoupling)
{
    EXPECT_THROW((GFN2{0, 1, DftbBoundary::cluster, std::numeric_limits<double>::infinity()}), std::invalid_argument);
    EXPECT_THROW((GFN2{0, 1, DftbBoundary::lattice, 1.}), std::invalid_argument);
}

TEST(GFN2, SetSpinPolarizationProtectsPreparedOrbitalChannels)
{
    cpu::Context ctx;
    auto h2 = qm::make_h2();
    GFN2 method{0, 3};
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
        if (molecule.name == "CH3")
        {
            // First C-H entry of the total bond-orders matrix, tblite 0.8.0
            // with the same settings and coordinates as the energy below.
            EXPECT_NEAR(common.last_bond_orders().at(1), 0.9950602218506386, 1e-5);
            EXPECT_NEAR(method.last_bond_orders().at(1), 0.9886862726671877, 1e-5);
        }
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
        EXPECT_TRUE(method.last_bond_orders().empty());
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
    if (molecule.name == "ph3s")
        method.set_convergence(2e-9);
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
    if (molecule.name == "ph3s")
    {
        // xtb 6.8.0 (103e542), ph3s from gfn2_ps.npy before and after the rigid motion above.
        // --gfn 2 --etemp 0 --acc 0.0001 --iterations 500 --norestart --json --parallel 1
        // Both "full" rows in atomic units before Fortran output rounding (2e-9 e SCC).
        const bool moved = operation == Operation::rotated;
        const auto dipole = moved ? std::array{-1.031368604747257, -1.279317378935511, -1.119837085892446}
                                  : std::array{-0.089495370884091, 0.057504456436513, -1.985722304332927};
        const auto quad = moved ? std::array{-4.720001223874460,  -11.206527120544655, 9.096254606502829,
                                             -16.218443770580844, -10.198814938186063, -4.376253382628368}
                                : std::array{4.446954214169057,  0.006786075385957, 4.565305167182277,
                                             -0.427360603368463, 0.298691088805529, -9.012259381351337};
        for (std::size_t k = 0; k < dipole.size(); ++k)
            EXPECT_NEAR(method.last_dipole()[k], dipole[k], 1e-4);
        for (std::size_t k = 0; k < quad.size(); ++k)
            EXPECT_NEAR(method.last_quadrupole()[k], quad[k], 1e-4);
    }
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

TEST(GFN2, ConstructorChecksElectronicTemperature)
{
    EXPECT_EQ(GFN2{}.electronic_temperature(), 0.);
    for (double kelvin : {-1., std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
        EXPECT_THROW((GFN2{0, 1, DftbBoundary::cluster, 0., kelvin}), std::invalid_argument);
    EXPECT_THROW((GFN2{0, 1, DftbBoundary::lattice, 0., 300.}), std::invalid_argument);
    EXPECT_THROW((GFN2{0, 1, DftbBoundary::cluster, 1., 300.}), std::invalid_argument);
    EXPECT_NO_THROW((GFN2{0, 3, DftbBoundary::cluster, 0., 300.}));
}

TEST(GFN2, CalcForcesUsesThermalDensityAndFreeEnergyOnNarrowGapChain)
{
    // xtb 6.8.0 (103e542), neutral H4 singlet, XYZ [Å] below, gap 0.359 eV at 0 K.
    // --gfn 2 --grad --etemp T --acc 0.0005 --iterations 250 --norestart --parallel 1 --json
    // SCC thresholds 1e-8 e and 5e-10 Eh. Total energy [Eh] from stdout, gradient [Eh/Bohr],
    // partial charges and fractional occupation [e] from xtbout.json. Its eight decimal
    // places give S/kB to within 1e-5 from -2 sum[p ln p + (1-p) ln(1-p)], p = f/2.
    // Bond orders (1,0) (2,0) (2,1) (3,0) (3,1) (3,2) from tblite 0.8.0 at accuracy 1e-4.
    constexpr double xyz[][3] = {{0, 0, 0}, {2.15, 0, 0}, {2.90, 0.03, 0}, {5., 0.04, 0.02}};
    struct Reference
    {
        double kelvin, free_energy, entropy;
        double occupations[4], charges[4], gradient[4][3], orders[6];
    };
    constexpr Reference cases[] = {
        {0.,
         -1.788365430881,
         0.,
         {2., 2., 0., 0.},
         {-0.04112046, 0.04010698, 0.03984656, -0.03883308},
         {{-0.01304518949, 0.00003955534, 0.00000087847},
          {0.05016744655, 0.00122529367, 0.00002828597},
          {-0.05026956875, -0.00128936622, -0.00016569219},
          {0.01314731168, 0.00002451721, 0.00013652775}},
         {0.128573125356, 0.010156634080, 0.859580636794, 0.859579345642, 0.010237667945, 0.128674981239}},
        {300.,
         -1.788369122260,
         0.0308050494,
         {2., 1.99805952, 0.00194048, 0.},
         {-0.04109820, 0.04008544, 0.03982281, -0.03881005},
         {{-0.01302619542, 0.00003953296, 0.00000087653},
          {0.05013272647, 0.00122479761, 0.00002827461},
          {-0.05023540610, -0.00128877657, -0.00016549657},
          {0.01312887506, 0.00002444600, 0.00013634543}},
         {0.128346948664, 0.010140231794, 0.859670974247, 0.856075594541, 0.010223565496, 0.128471492538}},
        {10000.,
         -1.865175500660,
         2.9962880254,
         {1.94556803, 1.13813240, 0.91629955, 0.00000002},
         {-0.04639683, 0.04613207, 0.04547351, -0.04520875},
         {{-0.00302634952, 0.00002936776, 0.00000012972},
          {0.03541379158, 0.00109650991, 0.00002301038},
          {-0.03565564860, -0.00111092897, -0.00006266301},
          {0.00326820655, -0.00001494870, 0.00003952290}},
         {0.035673347304, 0.001409231627, 0.870955702846, 0.005109592345, 0.001710166957, 0.041038289869}}};
    cpu::Frame frame(4);
    frame.box = cpu::Box::cubic(20.);
    for (int i = 0; i < 4; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = static_cast<StorageReal>(xyz[i][0]);
        frame.span(kAtom_y)[i] = static_cast<StorageReal>(xyz[i][1]);
        frame.span(kAtom_z)[i] = static_cast<StorageReal>(xyz[i][2]);
    }
    for (const auto& ref : cases)
    {
        SCOPED_TRACE(ref.kelvin);
        GFN2 method{0, 1, DftbBoundary::cluster, 0., ref.kelvin};
        method.set_max_iter(250);
        method.calc_forces(frame);
        ASSERT_EQ(method.last_occupations().size(), 4u);
        EXPECT_NEAR(method.last_electron_count(), 4., 1e-12);
        EXPECT_NEAR(method.last_entropy(), ref.entropy, 1e-5);
        EXPECT_NEAR(method.last_energy(), ref.free_energy * units::kHartreeInEv, 1e-4);
        const double ts = ref.kelvin * 3.166808578545117e-6 * ref.entropy * units::kHartreeInEv;
        EXPECT_NEAR(method.last_internal_energy() - method.last_energy(), ts, 1e-4);
        const auto orders = method.last_bond_orders();
        ASSERT_EQ(orders.size(), 16U);
        for (int i = 0, pair = 0; i < 4; ++i)
        {
            for (int j = 0; j < i; ++j)
                EXPECT_NEAR(orders[4 * i + j], ref.orders[pair++], 1e-5) << i << ", " << j;
        }
        for (int i = 0; i < 4; ++i)
        {
            EXPECT_NEAR(method.last_occupations()[i], ref.occupations[i], 1e-5);
            EXPECT_NEAR(method.last_charges()[i], ref.charges[i], 1e-4);
            int axis = 0;
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            {
                const double force = -ref.gradient[i][axis++] * units::kHartreePerBohrInEvPerAngstrom;
                EXPECT_NEAR(frame.span(key)[i], force, 1e-3);
            }
        }
    }
}

TEST(GFN2, CalcForcesConservesThermalSpinPopulations)
{
    // xtb 6.8.0 (103e542), neutral H3 doublet and H4 triplet, first n positions [Å].
    // --gfn 2 --uhf n-2 --etemp T --grad --acc 0.0005 --iterations 250 --norestart --parallel 1 --json
    // SCC targets 1e-8 e and 5e-10 Eh. TOTAL ENERGY [Eh], gradient [Eh/Bohr], JSON charges [e].
    // Bisect each chemical potential on the JSON spectrum [eV] for n-1 alpha and one beta.
    // Their sum matches JSON fractional occupation. Eight decimal places in the levels
    // suffice for 1e-5 e and 1e-5 k_B in -sum[f ln f + (1-f) ln(1-f)] over both spins.
    constexpr double xyz[][3] = {{0, 0, 0}, {2.45, .18, 0}, {4.93, -.03, .1}, {7.38, .09, -.14}};
    struct Reference
    {
        int n;
        double kelvin, energy, entropy;
        double alpha[4], beta[4], charges[4], gradient[4][3];
    };
    constexpr Reference cases[] = {{3,
                                    300.,
                                    -1.223440946271,
                                    0.00051348848,
                                    {1., .99999771866, .00000228134},
                                    {.99998106655, .00001893345, 0.},
                                    {-.00679444, .01562560, -.00883116},
                                    {{-.02019335239, -.00151299815, .00000749735},
                                     {.00185109272, .00309522258, -.00075451125},
                                     {.01834225967, -.00158222443, .00074701390}}},
                                   {3,
                                    10000.,
                                    -1.305612592221,
                                    3.59362172454,
                                    {.81373861933, .68680817280, .49945320787},
                                    {.49189807663, .32702762825, .18107429512},
                                    {-.00211353, .00499456, -.00288103},
                                    {{-.00398046002, -.00029397342, .00000039047},
                                     {.00041807000, .00059714034, -.00014442098},
                                     {.00356239003, -.00030316693, .00014403051}}},
                                   {4,
                                    300.,
                                    -1.622450677270,
                                    .01395015418,
                                    {1., 1., .99992372314, .00007627686},
                                    {.99924592396, .00075407604, 0., 0.},
                                    {-.00859636, .00907511, .00846378, -.00894253},
                                    {{-.01186699963, -.00088859737, .00000361300},
                                     {-.00740554598, .00254997857, -.00079841014},
                                     {.00799570731, -.00222677213, .00191374884},
                                     {.01127683830, .00056539093, -.00111895170}}},
                                   {4,
                                    10000.,
                                    -1.720983934001,
                                    4.21332919461,
                                    {.88329347249, .82684909902, .70953333477, .58032409372},
                                    {.40632559390, .30159533123, .18093099638, .11114807848},
                                    {-.00227997, .00242430, .00225716, -.00240150},
                                    {{-.00270620308, -.00019935330, .00000004982},
                                     {.00015263501, .00041647799, -.00010354947},
                                     {-.00007126234, -.00034606369, .00036111578},
                                     {.00262483040, .00012893900, -.00025761614}}}};
    for (const auto& ref : cases)
    {
        SCOPED_TRACE(ref.n);
        SCOPED_TRACE(ref.kelvin);
        cpu::Frame frame(ref.n);
        frame.box = cpu::Box::cubic(20.);
        for (int i = 0; i < ref.n; ++i)
        {
            frame.span(kAtom_atomic_number)[i] = 1;
            frame.span(kAtom_x)[i] = static_cast<StorageReal>(xyz[i][0]);
            frame.span(kAtom_y)[i] = static_cast<StorageReal>(xyz[i][1]);
            frame.span(kAtom_z)[i] = static_cast<StorageReal>(xyz[i][2]);
        }
        GFN2 method{0, ref.n - 1, DftbBoundary::cluster, 0., ref.kelvin};
        method.set_convergence(1e-8);
        method.set_max_iter(250);
        method.calc_forces(frame);
        const auto alpha = method.last_alpha_occupations();
        const auto beta = method.last_beta_occupations();
        ASSERT_EQ(alpha.size(), static_cast<std::size_t>(ref.n));
        ASSERT_EQ(beta.size(), alpha.size());
        EXPECT_NEAR(std::accumulate(alpha.begin(), alpha.end(), 0.), ref.n - 1., 1e-12);
        EXPECT_NEAR(std::accumulate(beta.begin(), beta.end(), 0.), 1., 1e-12);
        EXPECT_NEAR(method.last_entropy(), ref.entropy, 1e-5);
        EXPECT_NEAR(method.last_energy(), ref.energy * units::kHartreeInEv, 1e-4);
        const double ts = ref.kelvin * 3.166808578545117e-6 * ref.entropy * units::kHartreeInEv;
        EXPECT_NEAR(method.last_internal_energy() - method.last_energy(), ts, 1e-4);
        for (int i = 0; i < ref.n; ++i)
        {
            EXPECT_NEAR(alpha[i], ref.alpha[i], 1e-5);
            EXPECT_NEAR(beta[i], ref.beta[i], 1e-5);
            EXPECT_EQ(method.last_occupations()[i], alpha[i] + beta[i]);
            EXPECT_NEAR(method.last_charges()[i], ref.charges[i], 1e-4);
            int axis = 0;
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                EXPECT_NEAR(frame.span(key)[i], -ref.gradient[i][axis++] * units::kHartreePerBohrInEvPerAngstrom, 1e-3);
        }
    }
}

TEST(GFN2, LastBondOrdersWeightsPartiallyOccupiedOrbitals)
{
    // H2+ has only alpha electrons. The even and odd orbitals contribute
    // opposite signs to (P S)_12 = (f_even - f_odd)/2 by symmetry.
    auto frame = qm::make_h2(2.5);
    GFN2 ion{1, 2, DftbBoundary::cluster, 0., 10000.};
    ion.calc_energy(frame);
    const auto alpha = ion.last_alpha_occupations();
    EXPECT_GT(alpha[1], 0.);
    EXPECT_EQ(ion.last_beta_occupations()[0], 0.);
    EXPECT_EQ(ion.last_beta_occupations()[1], 0.);
    EXPECT_NEAR(ion.last_bond_orders()[1], .5 * std::pow(alpha[0] - alpha[1], 2), 1e-12);
}

TEST(GFN2, CalcEnergyRespectsChargeAndInvalidatesThermalResults)
{
    auto frame = qm::make_h2();
    GFN2 ion{-2, 1, DftbBoundary::cluster, 0., 10000.};
    ion.calc_energy(frame);
    EXPECT_EQ(ion.last_electron_count(), 4.);
    EXPECT_EQ(ion.last_entropy(), 0.);
    ion.set_electric_field({0., 0., 0.001});
    EXPECT_TRUE(ion.last_occupations().empty());
    EXPECT_TRUE(std::isnan(ion.last_internal_energy()));
}

// xtb 6.8.0 (103e542) --gfn 2 --alpb <solvent> --grad --acc 0.01 --etemp 0
// --chrg <charge>. Singlets in the 1 M gas/solution reference state.
// Input in Angstrom. Total energy and Gsolv in Eh, charges in e, gradient in Eh/Bohr.
// The absolute limits cover 2e-7 e SCC convergence, 8 charge decimals and
// propagation of the density error through the analytic force.
namespace
{
template <std::size_t N>
void check_alpb(const std::array<int, N>& numbers, const std::array<std::array<double, 3>, N>& xyz, int charge,
                std::string_view solvent, double total, double gsolv, const std::array<double, N>& charges,
                const std::array<std::array<double, 3>, N>& gradient)
{
    SCOPED_TRACE(solvent);
    cpu::Frame frame(N);
    frame.box = cpu::Box::cubic(20.);
    for (std::size_t i = 0; i < N; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = numbers[i];
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
    GFN2 method{charge};
    method.set_convergence(2e-7);
    method.set_solvation(ALPB{solvent});
    method.calc_forces(frame);
    EXPECT_NEAR(method.last_energy(), total * units::kHartreeInEv, 1e-4);
    EXPECT_NEAR(method.last_solvation_energy(), gsolv * units::kHartreeInEv, 1e-4);
    ASSERT_EQ(method.last_charges().size(), N);
    for (std::size_t i = 0; i < N; ++i)
    {
        EXPECT_NEAR(method.last_charges()[i], charges[i], 1e-4);
        std::size_t axis = 0;
        for (const auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            EXPECT_NEAR(frame.span(key)[i], -gradient[i][axis] * units::kHartreePerBohrInEvPerAngstrom, 1e-3);
            ++axis;
        }
    }
}
} // namespace

TEST(GFN2, CalcForcesIncludesAlpbOnFormamide)
{
    constexpr std::array<int, 6> z{6, 8, 1, 7, 1, 1};
    constexpr std::array<std::array<double, 3>, 6> xyz{{{0, 0, 0},
                                                        {1.22, .04, -.03},
                                                        {-.51, -.976, .08},
                                                        {-.736, 1.12, .02},
                                                        {-.205, 1.98, -.12},
                                                        {-1.732, 1.04, .06}}};
    check_alpb<6>(z, xyz, 0, "water", -10.655454024463, -0.019795531769,
                  {0.26101652, -0.51964880, 0.02023535, -0.28918540, 0.26499177, 0.26259055},
                  {{{-3.4389633269309E-03, -1.2295315759671E-02, -6.4678474860981E-03},
                    {-5.9156303283292E-03, 5.2821951175357E-03, 3.3510099119789E-03},
                    {4.5797414361495E-03, -6.2385899458206E-03, 1.1091816876919E-03},
                    {-1.0034575950977E-02, 1.4456218831871E-02, 3.9680174520245E-03},
                    {1.0323566158748E-02, 5.4023863057263E-03, -3.0656690222210E-03},
                    {4.4858620113397E-03, -6.6068945496422E-03, 1.1053074566237E-03}}});
    check_alpb<6>(z, xyz, 0, "acetone", -10.653865559393, -0.014533344135,
                  {0.25411708, -0.46925641, 0.01438523, -0.27648433, 0.24406787, 0.23317056},
                  {{{-1.8738552621764E-02, -7.0675021237703E-03, -6.0386397210164E-03},
                    {3.7106277512659E-03, 4.7632577415032E-03, 3.1838845964976E-03},
                    {6.2515353472381E-03, -5.7288100239455E-03, 1.0380581988105E-03},
                    {-6.5284569636170E-03, 1.0230613789113E-02, 3.6339349708239E-03},
                    {1.1116200909538E-02, 5.4990162430787E-03, -3.0427718794090E-03},
                    {4.1886455773387E-03, -7.6965756259789E-03, 1.2255338342934E-03}}});
}

TEST(GFN2, CalcForcesIncludesAlpbOnHydronium)
{
    constexpr std::array<int, 4> z{8, 1, 1, 1};
    constexpr std::array<std::array<double, 3>, 4> xyz{
        {{0, 0, .12}, {.98, .04, -.18}, {-.55, .822, -.16}, {-.50, -.806, -.22}}};
    check_alpb<4>(z, xyz, 1, "water", -5.246421404138, -0.165729770705,
                  {-0.47642658, 0.49764308, 0.49213766, 0.48664584},
                  {{{4.1063814533140E-03, -9.4643994521008E-03, 2.0630929686166E-02},
                    {3.0304224617955E-02, 1.1802420371438E-03, -6.3382590950532E-03},
                    {-2.0308107769548E-02, 2.1710185822682E-02, -8.0469450795661E-03},
                    {-1.4102498301721E-02, -1.3426028407725E-02, -6.2457255115468E-03}}});
    check_alpb<4>(z, xyz, 1, "acetone", -5.215006065898, -0.131890977100,
                  {-0.42148306, 0.47940632, 0.47330553, 0.46877122},
                  {{{4.2940208979781E-03, -9.5651347808555E-03, 2.0484593033102E-02},
                    {2.8457578418049E-02, 1.1140446507221E-03, -6.2473885783497E-03},
                    {-1.9453871266402E-02, 1.9852226412668E-02, -8.1227658761873E-03},
                    {-1.3297728049626E-02, -1.1401136282535E-02, -6.1144385785650E-03}}});
}

TEST(GFN2, BuildRejectsAlpbWithoutFullList)
{
    cpu::Context context;
    auto frame = qm::make_h2();
    GFN2 method;
    method.set_solvation(ALPB{"water"});
    EXPECT_THROW(method.build({context, frame}), std::invalid_argument);
}

TEST(GFN2, SetSolvationRestoresVacuumAfterSolventChange)
{
    GFN2 method;
    auto frame = qm::make_stretched_water();
    method.calc_forces(frame);
    const auto vacuum = frame;
    for (const auto* solvent : {"water", "acetone"})
    {
        method.set_solvation(ALPB{solvent});
        EXPECT_TRUE(method.last_charges().empty());
        EXPECT_EQ(method.last_scc_iterations(), 0);
        EXPECT_TRUE(std::isnan(method.last_solvation_energy()));
        method.calc_forces(frame);
        EXPECT_NE(method.last_charges()[0], vacuum.span(kAtom_charge)[0]);
    }
    method.set_solvation(std::nullopt);
    method.calc_forces(frame);
    EXPECT_EQ(method.last_solvation_energy(), 0.);
    EXPECT_EQ(frame.meta.get(kEnergy), vacuum.meta.get(kEnergy));
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        EXPECT_EQ(frame.span(kAtom_charge)[i], vacuum.span(kAtom_charge)[i]);
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            EXPECT_EQ(frame.span(key)[i], vacuum.span(key)[i]);
    }
}

// xtb 6.8.0 with CPCM-X 1.1.0, coordinates below in Angstrom.
// --gfn 2 --etemp 0 --acc 0.01 --norestart --chrg Q, with and without --cpcmx water.
// Gas TOTAL ENERGY, conductor SUMMARY total energy, final TOTAL ENERGY [Eh]
// and final charges file [e]. SCC limits 1e-8 Eh and 2e-7 e. Absolute
// comparison limits 1e-4 eV and 1e-4 e include surface and SCC convergence.
TEST(GFN2, CalcEnergyCpcmxWater)
{
    auto frame = qm::make_water();
    frame.span(kAtom_x)[1] = 0.9572;
    frame.span(kAtom_x)[2] = -0.2399872;
    frame.span(kAtom_y)[2] = 0.927297;
    GFN2 method;
    method.set_solvation(CPCMX{"water"});
    method.calc_energy(frame);
    EXPECT_NEAR(method.last_gas_energy(), -5.070371682489 * units::kHartreeInEv, 1e-4);
    EXPECT_NEAR(method.last_screened_energy(), -5.079980851290 * units::kHartreeInEv, 1e-4);
    EXPECT_NEAR(method.last_energy(), -5.078300138342 * units::kHartreeInEv, 1e-4);
    ASSERT_EQ(method.last_charges().size(), 3u);
    EXPECT_NEAR(method.last_charges()[0], -0.56356745, 1e-4);
    EXPECT_NEAR(method.last_charges()[1], 0.28180010, 1e-4);
    EXPECT_NEAR(method.last_charges()[2], 0.28176735, 1e-4);
}

TEST(GFN2, CalcEnergyCpcmxAmmonium)
{
    auto frame = qm::make_ch4();
    frame.span(kAtom_atomic_number)[0] = 7;
    for (int i = 1; i < 5; ++i)
    {
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            frame.span(key)[i] = std::copysign(0.59, frame.span(key)[i]);
    }
    GFN2 method(1);
    method.set_solvation(CPCMX{"water"});
    method.calc_energy(frame);
    EXPECT_NEAR(method.last_gas_energy(), -4.494698241030 * units::kHartreeInEv, 1e-4);
    EXPECT_NEAR(method.last_screened_energy(), -4.626901356604 * units::kHartreeInEv, 1e-4);
    EXPECT_NEAR(method.last_energy(), -4.627023351236 * units::kHartreeInEv, 1e-4);
    ASSERT_EQ(method.last_charges().size(), 5u);
    EXPECT_NEAR(method.last_charges()[0], -0.22389387, 1e-4);
    for (std::size_t i = 1; i < 5; ++i)
        EXPECT_NEAR(method.last_charges()[i], 0.30597347, 1e-4);
}

TEST(GFN2, SetSolvationRejectsUnavailableInputs)
{
    EXPECT_THROW((CPCMX{"unknown"}), std::invalid_argument);
    GFN2 periodic(0, 1, DftbBoundary::lattice);
    EXPECT_THROW(periodic.set_solvation(CPCMX{"water"}), std::invalid_argument);
    GFN2 method;
    method.set_solvation(CPCMX{"water"});
    cpu::Context ctx;
    auto frame = qm::make_water();
    EXPECT_THROW(method.build({ctx, frame}), std::invalid_argument);
    EXPECT_THROW(method.calc_forces(frame), std::invalid_argument);
}

TEST(GFN2, CalcEnergyCpcmxOrganicSolutes)
{
    // xtb 6.8.0, same CPCM-X 1.1.0 settings as water. Input rows are
    // Z, x, y, z [Angstrom]. Methanol, HCOO- and benzene test the
    // C-H tension, negative charge and effective ring atom count.
    auto check = [](int charge, const std::vector<std::array<double, 4>>& atoms, double gas, double screened,
                    double solution) {
        cpu::Frame frame(static_cast<LocalInt>(atoms.size()));
        frame.box = cpu::Box::cubic(25.);
        for (std::size_t i = 0; i < atoms.size(); ++i)
        {
            frame.span(kAtom_atomic_number)[i] = static_cast<int>(atoms[i][0]);
            frame.span(kAtom_tag)[i] = static_cast<TagInt>(i + 1);
            frame.span(kAtom_mass)[i] = 1.;
            frame.span(kAtom_x)[i] = static_cast<StorageReal>(atoms[i][1]);
            frame.span(kAtom_y)[i] = static_cast<StorageReal>(atoms[i][2]);
            frame.span(kAtom_z)[i] = static_cast<StorageReal>(atoms[i][3]);
        }
        GFN2 method(charge);
        method.set_solvation(CPCMX{"water"});
        method.calc_energy(frame);
        EXPECT_NEAR(method.last_gas_energy(), gas * units::kHartreeInEv, 1e-4);
        EXPECT_NEAR(method.last_screened_energy(), screened * units::kHartreeInEv, 1e-4);
        EXPECT_NEAR(method.last_energy(), solution * units::kHartreeInEv, 1e-4);
    };
    check(0,
          {{6, 0., 0., 0.},
           {8, 1.43, 0., 0.},
           {1, -.38, 1.02, 0.},
           {1, -.38, -.51, .88},
           {1, -.38, -.51, -.88},
           {1, 1.74, .90, 0.}},
          -8.223049483418, -8.231084252689, -8.227668957194);
    check(-1, {{6, 0., 0., 0.}, {8, .62, 1.09, 0.}, {8, .62, -1.09, 0.}, {1, -1.10, 0., 0.}}, -10.991156802350,
          -11.107776079734, -11.114127150325);
    std::vector<std::array<double, 4>> benzene;
    for (const double radius : {1.4, 2.47})
    {
        for (int i = 0; i < 6; ++i)
        {
            const double angle = std::numbers::pi * i / 3.;
            benzene.push_back({radius == 1.4 ? 6. : 1., radius * std::cos(angle), radius * std::sin(angle), 0.});
        }
    }
    check(0, benzene, -15.877943162791, -15.882809901725, -15.880115871439);
}

TEST(GFN2, CalcEnergyCpcmxTranslatedAnthracene)
{
    // xtb 6.8.0 with CPCM-X 1.1.0, --gfn 2 --etemp 0 --acc 0.0005 --iterations 250
    // --norestart --parallel 1 --chrg Q --uhf |Q|, with and without --cpcmx water.
    // Gas TOTAL ENERGY, screened SUMMARY total energy and final TOTAL ENERGY [Eh].
    // At 1e-8 e SCC convergence, allow 1e-4 eV including surface convergence.
    // Planar anthracene in Angstrom. Ten CH sites and four fused carbons
    // give 18 effective ring atoms on either side of a box face.
    constexpr double h = .7 * std::numbers::sqrt3;
    constexpr double end = 1.24 * std::numbers::sqrt3;
    constexpr double xy[][2] = {{.7, h},
                                {-.7, h},
                                {-1.4, 0},
                                {-.7, -h},
                                {.7, -h},
                                {1.4, 2 * h},
                                {.7, 3 * h},
                                {-.7, 3 * h},
                                {-1.4, 2 * h},
                                {1.4, 4 * h},
                                {.7, 5 * h},
                                {-.7, 5 * h},
                                {-1.4, 4 * h},
                                {1.4, 0},
                                {2.48, 0},
                                {-2.48, 0},
                                {-1.24, -end},
                                {1.24, -end},
                                {2.48, 2 * h},
                                {-2.48, 2 * h},
                                {2.48, 4 * h},
                                {1.24, 4 * h + end},
                                {-1.24, 4 * h + end},
                                {-2.48, 4 * h}};
    auto check = [&](int charge, double gas, double screened, double solution) {
        SCOPED_TRACE(charge);
        GFN2 method(charge, 1 + std::abs(charge));
        method.set_max_iter(250);
        method.set_solvation(CPCMX{"water"});
        for (double shift : {0., 11.})
        {
            SCOPED_TRACE(shift);
            cpu::Frame frame(std::size(xy));
            frame.box = cpu::Box::cubic(32.);
            for (int i = 0; i < frame.nlocal(); ++i)
            {
                frame.span(kAtom_atomic_number)[i] = i < 14 ? 6 : 1;
                frame.span(kAtom_tag)[i] = i + 1;
                frame.span(kAtom_mass)[i] = i < 14 ? 12.011 : 1.008;
                frame.span(kAtom_x)[i] = static_cast<StorageReal>(xy[i][0] + shift);
                frame.span(kAtom_y)[i] = static_cast<StorageReal>(xy[i][1] + shift);
                frame.span(kAtom_z)[i] = 0.;
            }
            method.calc_energy(frame);
            EXPECT_NEAR(method.last_gas_energy(), gas * units::kHartreeInEv, 1e-4);
            EXPECT_NEAR(method.last_screened_energy(), screened * units::kHartreeInEv, 1e-4);
            EXPECT_NEAR(method.last_energy(), solution * units::kHartreeInEv, 1e-4);
        }
    };
    check(0, -35.056897930370, -35.063601098043, -35.063346396903);
    check(-1, -35.255495962471, -35.327790293369, -35.340936685752);
    check(1, -34.614640271340, -34.686428395137, -34.668102715709);
}

namespace
{
// tblite 0.8.0 Calculator("GFN2-xTB"), neutral singlet, all axes periodic,
// 0 K, accuracy 5e-5, max-iter 250, mixer-damping 0.4. Each cell has its
// own Gamma calculation. Rows store Z, Cartesian xyz [Å], charge [e] and
// -gradient [eV/Å]. Energy [eV], 27.211386245988 eV/Eh, 1.8897261245650618 Bohr/Å.
struct Crystal
{
    Mat3 cell;
    Molecule motif;

    void read(atv_test::Reference& in)
    {
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
                in(cell(i, j));
        }
        in(motif);
    }
};

class GFN2Periodic : public testing::TestWithParam<int>
{
};

TEST_P(GFN2Periodic, CalcForcesMatchesIceAndUreaAcrossCellFaces)
{
    const auto crystal = atv_test::Reference::load<std::vector<Crystal>>("gfn2_periodic").at(GetParam());
    const auto& [name, energy, atoms] = crystal.motif;
    SCOPED_TRACE(name);
    cpu::Frame frame(static_cast<LocalInt>(atoms.size()));
    frame.box = cpu::Box(crystal.cell);
    for (std::size_t i = 0; i < atoms.size(); ++i)
    {
        frame.span(kAtom_tag)[i] = static_cast<TagInt>(i + 1);
        frame.span(kAtom_atomic_number)[i] = static_cast<int>(atoms[i][0]);
        frame.span(kAtom_x)[i] = static_cast<StorageReal>(atoms[i][1]);
        frame.span(kAtom_y)[i] = static_cast<StorageReal>(atoms[i][2]);
        frame.span(kAtom_z)[i] = static_cast<StorageReal>(atoms[i][3]);
    }
    GFN2 method{0, 1, DftbBoundary::lattice};
    method.set_max_iter(250);
    method.set_convergence(1e-9);
    const auto check = [&](cpu::Frame& cell) {
        method.calc_forces(cell);
        EXPECT_NEAR(cell.meta.get(kEnergy), energy, 1e-4);
        for (std::size_t i = 0; i < atoms.size(); ++i)
        {
            SCOPED_TRACE(i);
            EXPECT_NEAR(cell.span(kAtom_charge)[i], atoms[i][4], 1e-4);
            EXPECT_NEAR(cell.span(kAtom_fx)[i], atoms[i][5], 1e-3);
            EXPECT_NEAR(cell.span(kAtom_fy)[i], atoms[i][6], 1e-3);
            EXPECT_NEAR(cell.span(kAtom_fz)[i], atoms[i][7], 1e-3);
        }
    };
    check(frame);
    cpu::Frame shifted = frame;
    const auto move = [&](std::size_t i, const Vec3& image) {
        const auto shift = crystal.cell * image;
        shifted.span(kAtom_x)[i] += static_cast<StorageReal>(shift[0]);
        shifted.span(kAtom_y)[i] += static_cast<StorageReal>(shift[1]);
        shifted.span(kAtom_z)[i] += static_cast<StorageReal>(shift[2]);
    };
    move(1, {2, -1, 1});
    move(atoms.size() - 1, {-1, 0, 0});
    check(shifted);
    // Identical Gamma problem, so compare at SCC precision (1e-9 e).
    EXPECT_NEAR(shifted.meta.get(kEnergy), frame.meta.get(kEnergy), 1e-8);
    for (std::size_t i = 0; i < atoms.size(); ++i)
    {
        EXPECT_NEAR(shifted.span(kAtom_charge)[i], frame.span(kAtom_charge)[i], 1e-8);
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            EXPECT_NEAR(shifted.span(key)[i], frame.span(key)[i], 1e-7);
    }
}

INSTANTIATE_TEST_SUITE_P(Gamma, GFN2Periodic, testing::Range(0, 4));

TEST(GFN2, CalcForcesMatchesPolarIceLayerAcrossFace)
{
    // tblite 0.8.0 Calculator("GFN2-xTB"), same settings and units as Crystal.
    // Repeat distorted ice Ic 1 x 2 x 2 and extend x to 22 Å, keeping all
    // three axes periodic. The finite charge sum depends on the layer's
    // position in the cell, even though it spans less than half the x period.
    const auto ice = atv_test::Reference::load<std::vector<Crystal>>("gfn2_periodic").front();
    const auto& atoms = ice.motif.atoms;
    ASSERT_EQ(atoms.size(), 24U);
    const double y = ice.cell(1, 1);
    const double z = ice.cell(2, 2);
    GFN2 method{0, 1, DftbBoundary::lattice};
    method.set_max_iter(250);
    method.set_convergence(1e-9);
    const auto check = [&](double dx, bool wrap, double energy) {
        SCOPED_TRACE(dx);
        SCOPED_TRACE(wrap);
        cpu::Frame frame(96);
        frame.box = cpu::Box(Mat3::diagonal(22., 2 * y, 2 * z));
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            const auto& atom = atoms[i % 24];
            const double x = atom[1] + dx;
            const int layer = i / 48;
            frame.span(kAtom_tag)[i] = i + 1;
            frame.span(kAtom_atomic_number)[i] = static_cast<int>(atom[0]);
            frame.span(kAtom_x)[i] = static_cast<StorageReal>(wrap && x < 0 ? x + 22. : x);
            frame.span(kAtom_y)[i] = static_cast<StorageReal>(atom[2] + layer * y);
            frame.span(kAtom_z)[i] = static_cast<StorageReal>(atom[3] + (i / 24 % 2) * z);
        }
        method.calc_forces(frame);
        EXPECT_NEAR(frame.meta.get(kEnergy), energy, 1e-4);
    };
    check(6., false, -4412.997576625679);
    check(-1.32, false, -4412.9973204652015);
    check(-1.32, true, -4412.9973204652015);
}
} // namespace
