/// @file tests/cpu/semiempirical/test_gfn2.cpp
/// @brief GFN2 basis, launch validation and molecular reference values.

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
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

TEST(GFN2, ConstructorRejectsInvalidSpinCoupling)
{
    EXPECT_THROW((GFN2{0, 1, DftbBoundary::cluster, std::numeric_limits<double>::infinity()}), std::invalid_argument);
    EXPECT_THROW((GFN2{0, 1, DftbBoundary::lattice, 1.}), std::invalid_argument);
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
        GFN2 method{0, multiplicity, DftbBoundary::cluster, 1.};
        for (auto* model : {&common, &method})
        {
            model->set_max_iter(500);
            model->set_convergence(2e-9);
            model->calc_forces(frame);
            EXPECT_LT(model->last_scc_residual(), model->tol());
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
