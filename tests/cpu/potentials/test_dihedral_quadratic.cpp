#include "atomiverse/cpu/potentials/dihedral_quadratic.h"

#include "support/reference.h"

#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <string>
#include <vector>

namespace
{
using namespace ATV;
constexpr double pi = std::numbers::pi;

struct DihedralQuadratic : testing::Test
{
    cpu::Frame frame{4};
    cpu::Context ctx;
    cpu::DihedralQuadratic term{{1.5, 0}, {-pi / 2, 0}};

    void SetUp() override
    {
        frame.box = cpu::Box::cubic(16);
        frame.rebuild_tag_index(0, 4);
        frame.add_dihedral(0, 1, 2, 3, 0);
        for (int i = 0; i < 4; ++i)
        {
            frame.span(kAtom_x)[i] = i > 0 ? 4 : 3;
            frame.span(kAtom_y)[i] = i > 1 ? 5 : 4;
            frame.span(kAtom_z)[i] = i > 2 ? 5 : 4;
            frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] = frame.span(kAtom_fz)[i] = 0;
        }
        term.build({ctx, frame});
    }
    void TearDown() override { term.destroy({ctx, frame}); }
};

TEST_F(DihedralQuadratic, KReturnsStiffnessesInTypeOrder)
{
    const auto& torsion = term;
    EXPECT_EQ(torsion.K(), (std::vector<double>{1.5, 0}));
}

TEST_F(DihedralQuadratic, Phi0PreservesUnwrappedTargetsForDisabledTypes)
{
    const std::vector<double> targets{-pi / 2, 4 * pi, pi};
    const cpu::DihedralQuadratic torsion({1.5, 0, 2}, targets);
    EXPECT_EQ(torsion.phi0(), targets);
}

TEST_F(DihedralQuadratic, ConstructorRejectsInvalidCoefficients)
{
    const auto inf = std::numeric_limits<double>::infinity();
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(cpu::DihedralQuadratic({}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::DihedralQuadratic({1}, {0, 1}), std::invalid_argument);
    EXPECT_THROW(cpu::DihedralQuadratic({-1}, {0}), std::invalid_argument);
    for (double bad : {inf, nan})
    {
        EXPECT_THROW(cpu::DihedralQuadratic({bad}, {0}), std::invalid_argument);
        EXPECT_THROW(cpu::DihedralQuadratic({0}, {bad}), std::invalid_argument);
    }
}

TEST_F(DihedralQuadratic, LaunchAccumulatesSignedTorsionsAcrossOverlappingBatches)
{
    // LAMMPS 22 Jul 2025 Update 4, periodic lj box 10 x 11 x 12, unit mass,
    // pair_style zero 2.5, neighbor 0.3 bin, dihedral_style quadratic.
    // Each record gives xyz and (K, degrees) for consecutive quadruplets,
    // then run 0, thermo_modify norm no: pe = edihed, f by ID, and volume
    // times pressure NULL dihedral (xx yy zz xy xz yz).
    struct Deck
    {
        std::string name;
        std::vector<std::array<double, 3>> xyz;
        std::vector<std::array<double, 2>> coefficients;
        double energy{};
        std::vector<std::array<double, 3>> forces;
        std::array<double, 6> stress{};
        void read(atv_test::Reference& in) { in(name, xyz, coefficients, energy, forces, stress); }
    };
    const auto decks = atv_test::Reference::load<std::vector<Deck>>("dihedral_quadratic");
    ASSERT_EQ(decks.size(), 8U);
    for (const auto& deck : decks)
    {
        SCOPED_TRACE(deck.name);
        const int n = static_cast<int>(deck.xyz.size());
        ASSERT_EQ(deck.xyz.size(), deck.forces.size());
        ASSERT_EQ(deck.coefficients.size() + 3, deck.xyz.size());
        std::vector<double> stiffness;
        std::vector<double> targets;
        for (const auto& [k, degrees] : deck.coefficients)
        {
            stiffness.push_back(k);
            targets.push_back(degrees * pi / 180);
        }
        // Repetition shares endpoint rows across lanes and leaves a scalar tail.
        for (int copies : {1, 9})
        {
            SCOPED_TRACE(copies);
            cpu::Frame atoms(n);
            atoms.box = cpu::Box::orthorhombic(10, 11, 12);
            atoms.rebuild_tag_index(0, n);
            for (int i = 0; i < n; ++i)
            {
                atoms.span(kAtom_x)[i] = deck.xyz[i][0];
                atoms.span(kAtom_y)[i] = deck.xyz[i][1];
                atoms.span(kAtom_z)[i] = deck.xyz[i][2];
                atoms.span(kAtom_fx)[i] = atoms.span(kAtom_fy)[i] = atoms.span(kAtom_fz)[i] = 0;
            }
            for (int copy = 0; copy < copies; ++copy)
            {
                for (int i = 0; i < n - 3; ++i)
                    atoms.add_dihedral(i, i + 1, i + 2, i + 3, i);
            }
            cpu::DihedralQuadratic torsion(stiffness, targets);
            torsion.build({ctx, atoms});
            torsion.launch({ctx, atoms, 0, 0, true, true});
            torsion.destroy({ctx, atoms});

            const auto check = [copies](double value, double pin) {
                EXPECT_NEAR(value, copies * pin, 1e-8 * std::abs(copies * pin));
            };
            check(atoms.meta.get(kEnergy), deck.energy);
            check(atoms.meta.get(kEnergyDihedral), deck.energy);
            for (int i = 0; i < n; ++i)
            {
                SCOPED_TRACE(i);
                check(atoms.span(kAtom_fx)[i], deck.forces[i][0]);
                check(atoms.span(kAtom_fy)[i], deck.forces[i][1]);
                check(atoms.span(kAtom_fz)[i], deck.forces[i][2]);
            }
            for (int j = 0; j < 6; ++j)
            {
                // In the cut decks b is parallel to x. Fx and Wxx are exactly
                // zero. Only Wxy and Wxz involve cancellation of moments.
                if (deck.name.starts_with("cut") && (j == 3 || j == 4))
                {
                    EXPECT_NEAR(atoms.meta.get(kStress)[j], 0, 2e-15);
                }
                else
                {
                    check(atoms.meta.get(kStress)[j], deck.stress[j]);
                }
            }
        }
    }
}

TEST_F(DihedralQuadratic, LaunchHonorsRequestsAtPositivePiTie)
{
    // LAMMPS 22 Jul 2025 Update 4, lj, quadratic 1.5 -90 on the fixture,
    // run 0, unnormalized edihed, atom 1 fz and volume * dihedral pressure xz.
    constexpr double energy = 14.804406601634037;
    constexpr double force = 9.42477796076938;
    term.launch({ctx, frame, 0, 0, false, false});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), energy);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyDihedral), energy);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 0);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[4], 0);
    term.launch({ctx, frame, 0, 1, false, true});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 0);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[4], -force);
    term.launch({ctx, frame, 0, 2, true, false});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], force);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[4], -force);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyDihedral), 3 * energy);
}

TEST_F(DihedralQuadratic, LaunchResolvesPermutedTagsAfterFailedRebuild)
{
    term.launch({ctx, frame, 0, 0, false, false});
    cpu::Frame other = frame;
    other.span(kAtom_dihedral_type)(1, 0) = 2;
    EXPECT_THROW(term.launch({ctx, other, 0, 0}), std::runtime_error);
    term.launch({ctx, frame, 0, 1, false, false});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 3 * pi * pi);
    const TagInt tags[] = {2, 3, 1, 0};
    ASSERT_TRUE(frame.restore_import_order(tags, 4));
    term.launch({ctx, frame, 0, 2});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[3], 3 * pi);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[1], -3 * pi);
}

TEST_F(DihedralQuadratic, LaunchChecksInactiveTopology)
{
    frame.span(kAtom_dihedral_type)(1, 0) = -1;
    EXPECT_THROW(term.launch({ctx, frame, 0, 0}), std::runtime_error);
    frame.span(kAtom_dihedral_type)(1, 0) = 1;
    frame.span(kAtom_dihedral_atom)(1, 2) = 77;
    EXPECT_THROW(term.launch({ctx, frame, 0, 0}), std::runtime_error);
}

TEST_F(DihedralQuadratic, LaunchUsesPositiveTransAndCorrectsOnlyOnce)
{
    frame.span(kAtom_x)[3] = 5;
    frame.span(kAtom_z)[3] = 4;
    cpu::DihedralQuadratic trans({2}, {-4 * pi});
    trans.build({ctx, frame});
    trans.launch({ctx, frame, 0, 0});
    // +pi - (-4pi) - 2pi = 3pi. The sine guard gives zero force at trans.
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 18 * pi * pi);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 0);
    trans.destroy({ctx, frame});
}

TEST_F(DihedralQuadratic, LaunchRejectsCoincidentAtoms)
{
    frame.span(kAtom_x)[0] = 4;
    EXPECT_THROW(term.launch({ctx, frame, 0, 0}), std::runtime_error);
}

TEST_F(DihedralQuadratic, LaunchFloorsAdjacentSine)
{
    // LAMMPS 22 Jul 2025 Update 4, lj, quadratic 1.5 37, positions
    // (3,4.0004,4), (4,4,4), (5,4,4), (5,5,5). run 0, norm no.
    frame.span(kAtom_y)[0] = 4.0004;
    frame.span(kAtom_x)[2] = frame.span(kAtom_x)[3] = 5;
    frame.span(kAtom_y)[2] = 4;
    cpu::DihedralQuadratic guarded({1.5}, {37 * pi / 180});
    guarded.build({ctx, frame});
    guarded.launch({ctx, frame, 0, 0});
    EXPECT_NEAR(frame.meta.get(kEnergyDihedral), 0.611079011743715, 6e-9);
    EXPECT_NEAR(frame.span(kAtom_fy)[0], 1185.7541656010194, 1e-5);
    EXPECT_NEAR(frame.span(kAtom_fx)[1], -0.4743016662541777, 4e-9);
    EXPECT_NEAR(frame.meta.get(kStress)[5], 0.282322411777042, 2e-9);
    guarded.destroy({ctx, frame});
}

TEST_F(DihedralQuadratic, LaunchUsesPositiveFloorForNegativeSine)
{
    // LAMMPS 22 Jul 2025 Update 4, same deck, fixture with l=(3,5,3.999996).
    frame.span(kAtom_x)[3] = 3;
    frame.span(kAtom_z)[3] = 3.999996;
    cpu::DihedralQuadratic guarded({1.5}, {37 * pi / 180});
    guarded.build({ctx, frame});
    guarded.launch({ctx, frame, 0, 0});
    EXPECT_NEAR(frame.meta.get(kEnergyDihedral), 0.625539620839714, 6e-9);
    EXPECT_NEAR(frame.span(kAtom_fz)[0], 0.7749309879150875, 7e-9);
    constexpr double fx = 3.09973256662488e-6;
    EXPECT_NEAR(frame.span(kAtom_fx)[2], -fx, 1e-8 * fx);
    EXPECT_NEAR(frame.span(kAtom_fx)[3], fx, 1e-8 * fx);
    EXPECT_NEAR(frame.meta.get(kStress)[0], -fx, 1e-8 * fx);
    // F4 is analytically orthogonal to b3. Subtraction of two terms of
    // magnitude 1.94e5 in the cosine projection costs about 9e-12 here.
    const double dz = frame.span(kAtom_z)[3] - frame.span(kAtom_z)[2];
    EXPECT_NEAR(-frame.span(kAtom_fx)[3] + dz * frame.span(kAtom_fz)[3], 0, 1e-11);
    guarded.destroy({ctx, frame});
}

TEST_F(DihedralQuadratic, LaunchProjectsSmallForcesOnBothSidesOfCis)
{
    // LAMMPS 22 Jul 2025 Update 4, periodic lj box 10 x 11 x 12, quadratic 1.5 37.
    // Fixture with l=(3,5,z). run 0 gives fx[4] = -fx[3] = -volume * dihedral pressure xx.
    constexpr std::array<double, 2> pins[] = {
        {3.999995, 4.843313945457339e-6},
        {4.000005, 4.843255737796426e-6},
        {4.000004, 3.099703462794423e-6},
    };
    frame.box = cpu::Box::orthorhombic(10, 11, 12);
    frame.span(kAtom_x)[3] = 3;
    cpu::DihedralQuadratic guarded({1.5}, {37 * pi / 180});
    for (const auto& [z, fx] : pins)
    {
        SCOPED_TRACE(z);
        cpu::Frame atoms = frame;
        atoms.span(kAtom_z)[3] = z;
        guarded.build({ctx, atoms});
        guarded.launch({ctx, atoms, 0, 0, true, true});
        EXPECT_NEAR(atoms.span(kAtom_fx)[2], -fx, 1e-8 * fx);
        EXPECT_NEAR(atoms.span(kAtom_fx)[3], fx, 1e-8 * fx);
        EXPECT_NEAR(atoms.meta.get(kStress)[0], -fx, 1e-8 * fx);
        guarded.destroy({ctx, atoms});
    }
}

TEST_F(DihedralQuadratic, LaunchPreservesForceSignAndMomentsAcrossSineFloor)
{
    // LAMMPS 22 Jul 2025 Update 4, lj, quadratic 1.5 37, fixture with l=(x,5,z).
    // run 0, norm no: edihed, fz[1], fx[4], fz[4], volume * dihedral pressure.
    // The first negative angle rounds just outside the positive sine floor.
    // The other two probe cis inside the floor and trans outside it.
    struct Pin
    {
        double x, z, energy, first_z, last_x, last_z, xx, zz, xz;
    };
    constexpr Pin pins[] = {
        {3.2, 3.999992, 0.6255512448375048, -1.9373453894421258, -0.000024216744350269437, 2.4216817365604904,
         0.000019373366376385087, -0.000019373453891965577, 1.9373391779708982e-10},
        {2.8, 4.000005, 0.6255237994357334, -0.8072095706929157, 0.0000028028152883052826, 0.6726746422324179,
         -0.0000033633783459663396, 0.00000336337321103476, 1.4014012172935963e-11},
        {5, 3.99998, 9.34383217568362, 7.487522180278315, 0.0001497504417784512, 7.487522177283306,
         0.0001497504417784512, -0.00014975044354664715, -2.995009573680818e-9},
    };
    for (const auto& pin : pins)
    {
        SCOPED_TRACE(pin.x);
        cpu::Frame atoms = frame;
        atoms.box = cpu::Box::orthorhombic(10, 11, 12);
        atoms.span(kAtom_x)[3] = pin.x;
        atoms.span(kAtom_z)[3] = pin.z;
        // Force the batch decision and leave a scalar tail on each CPU width.
        constexpr int copies = 9;
        for (int i = 1; i < copies; ++i)
            atoms.add_dihedral(0, 1, 2, 3, 0);
        cpu::DihedralQuadratic torsion({1.5}, {37 * pi / 180});
        torsion.build({ctx, atoms});
        torsion.launch({ctx, atoms, 0, 0, true, true});
        torsion.destroy({ctx, atoms});
        const auto check = [](double value, double expected, double relative = 1e-8) {
            EXPECT_NEAR(value, copies * expected, relative * std::abs(copies * expected));
        };
        check(atoms.meta.get(kEnergyDihedral), pin.energy);
        check(atoms.span(kAtom_fz)[0], pin.first_z);
        check(atoms.span(kAtom_fx)[3], pin.last_x);
        check(atoms.span(kAtom_fz)[3], pin.last_z);
        check(atoms.meta.get(kStress)[0], pin.xx);
        check(atoms.meta.get(kStress)[2], pin.zz);
        // What is left of terms 1e11 times larger: whether the compiler fuses multiply and add decides its sixth digit.
        check(atoms.meta.get(kStress)[4], pin.xz, 1e-5);
    }
}
} // namespace
