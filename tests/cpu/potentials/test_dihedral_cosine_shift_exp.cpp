#include "atomiverse/cpu/potentials/dihedral_cosine_shift_exp.h"

#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "support/reference.h"

#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <map>
#include <numbers>
#include <utility>

namespace
{
using namespace ATV;
using Term = cpu::DihedralCosineShiftExp;

struct DihedralCosineShiftExp : testing::Test
{
    cpu::Frame frame{4};
    cpu::Context ctx;
    Term term{{2}, {0}, {0}};

    void SetUp() override
    {
        frame.box = cpu::Box::cubic(16);
        frame.rebuild_tag_index(0, 4);
        frame.add_dihedral(0, 1, 2, 3, 0);
        for (int i = 0; i < 4; ++i)
        {
            frame.span(kAtom_x)[i] = i >= 2 ? 1 : 0;
            frame.span(kAtom_y)[i] = i == 0 ? 1 : 0;
            frame.span(kAtom_z)[i] = i == 3 ? 1 : 0;
            frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] = frame.span(kAtom_fz)[i] = 0;
        }
        term.build({ctx, frame});
    }
    void TearDown() override { term.destroy({ctx, frame}); }
};

// LAMMPS 22 Jul 2025 Update 4, units lj, periodic 12 x 13 x 14, pair_style zero 4,
// dihedral_style cosine/shift/exp (2,37,a) and (0.7,-61,-1.75) in degrees.
// Mixed rows add the second torsion and a harmonic bond (2,0.5) between atoms 2 and 3.
// run 0 with thermo_modify norm no gives pe, edihed, volume * compute pressure NULL
// virial (xx yy zz xy xz yz) and gather_atoms f. Four-atom rows pad the fifth with zeros.
struct TorsionPin
{
    int phi;
    double a;
    bool mixed, planar;
    std::array<std::array<double, 3>, 5> xyz;
    double energy, dihedral;
    std::array<double, 6> virial;
    std::array<std::array<double, 3>, 5> forces;

    void read(atv_test::Reference& in) { in(phi, a, mixed, planar, xyz, energy, dihedral, virial, forces); }
};

TEST_F(DihedralCosineShiftExp, LaunchMatchesPeriodicEnergiesForcesAndVirials)
{
    constexpr double degree = std::numbers::pi / 180;
    const auto pins = atv_test::Reference::load<std::array<TorsionPin, 13>>("dihedral_cosine_shift_exp");
    std::map<std::pair<double, int>, std::pair<double, double>> wells;
    for (const auto& pin : pins)
    {
        SCOPED_TRACE(testing::Message() << "phi=" << pin.phi << " a=" << pin.a << " mixed=" << pin.mixed);
        const int n = pin.mixed ? 5 : 4;
        cpu::Frame atoms(n);
        atoms.box = cpu::Box::orthorhombic(12, 13, 14);
        for (int i = 0; i < n; ++i)
        {
            atoms.span(kAtom_tag)[i] = 7 + 3 * i;
            atoms.span(kAtom_x)[i] = pin.xyz[i][0];
            atoms.span(kAtom_y)[i] = pin.xyz[i][1];
            atoms.span(kAtom_z)[i] = pin.xyz[i][2];
            atoms.span(kAtom_fx)[i] = atoms.span(kAtom_fy)[i] = atoms.span(kAtom_fz)[i] = 0;
        }
        atoms.clear_tag_index();
        atoms.rebuild_tag_index(0, n);
        atoms.add_dihedral(7, 10, 13, 16, 0);
        if (pin.mixed)
        {
            atoms.add_dihedral(10, 13, 16, 19, 1);
            atoms.add_bond(10, 13, 0);
            cpu::BondHarmonic bond({2}, {0.5});
            bond.build({ctx, atoms});
            bond.launch({ctx, atoms, 0, 0, true, true});
            bond.destroy({ctx, atoms});
        }
        Term shifted({2, 0.7}, {37 * degree, -61 * degree}, {pin.a, -1.75});
        shifted.build({ctx, atoms});
        shifted.launch({ctx, atoms, 0, 0, true, true});
        shifted.destroy({ctx, atoms});

        const double energy = atoms.meta.get(kEnergyDihedral);
        EXPECT_NEAR(atoms.meta.get(kEnergy), pin.energy, 1e-8 * std::abs(pin.energy));
        EXPECT_NEAR(energy, pin.dihedral, 1e-8 * std::abs(pin.dihedral));
        for (int i = 0; i < 6; ++i)
            EXPECT_NEAR(atoms.meta.get(kStress)[i], pin.virial[i], 1e-8 * std::abs(pin.virial[i])) << i;
        for (int i = 0; i < n; ++i)
        {
            int axis = 0;
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            {
                const double expected = pin.forces[i][axis++];
                EXPECT_NEAR(atoms.span(key)[i], expected, 1e-8 * std::abs(expected)) << i << " " << key.key;
            }
        }

        if (!pin.mixed && !pin.planar)
        {
            // The last bond lies in one image. Project its moment onto the central bond.
            const auto& [x, y, z] = pin.xyz[3];
            const Vec3 arm{x - pin.xyz[2][0], y - pin.xyz[2][1], z - pin.xyz[2][2]};
            const Vec3 force{atoms.span(kAtom_fx)[3], atoms.span(kAtom_fy)[3], atoms.span(kAtom_fz)[3]};
            wells[{pin.a, pin.phi - 37}] = {energy, Vec3{2, 3, 6}.dot(arm.cross(force)) / 7};
        }
    }

    for (double a : {2.5, -1.75})
    {
        for (int offset : {11, 23})
        {
            SCOPED_TRACE(testing::Message() << "a=" << a << " offset=" << offset);
            const auto [left, torque] = wells.at({a, -offset});
            const auto [right, opposite] = wells.at({a, offset});
            EXPECT_GT(torque, 0);
            EXPECT_NEAR(left, right, 1e-12 * std::abs(right));
            EXPECT_NEAR(torque, -opposite, 1e-12 * std::abs(opposite));
            // For depth 2, U''(phi0) = a/(1-exp(-a)). At phi0-d the restoring
            // torque is U''(phi0) sin(d) exp(-a sin²(d/2)).
            const double d = offset * degree;
            const double curvature = a / -std::expm1(-a);
            const double expected = curvature * std::sin(d) * std::exp(-a * std::pow(std::sin(d / 2), 2));
            EXPECT_NEAR(torque, expected, 1e-12 * std::abs(expected));
        }
    }
}

TEST_F(DihedralCosineShiftExp, LaunchAddsCosineLimitAndHonorsRequests)
{
    // Unit bonds at phi=pi/2 give E=-1 and dE/dphi=1. Fi and Fl point along z and y.
    frame.meta.get(kEnergy) = 5;
    frame.meta.get(kEnergyDihedral) = 1;
    frame.span(kAtom_fz)[0] = 2;
    frame.meta.get(kStress)[5] = 4;
    term.launch({ctx, frame, 0, 0, false, false});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 4);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyDihedral), 0);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[5], 4);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 2);
    term.launch({ctx, frame, 0, 1, false, true});
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[5], 5);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 2);
    term.launch({ctx, frame, 0, 2, true, false});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 3);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[5], 5);
}

TEST_F(DihedralCosineShiftExp, ConstructorRejectsInvalidTables)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(Term({}, {}, {}), std::invalid_argument);
    EXPECT_THROW(Term({1}, {}, {0}), std::invalid_argument);
    EXPECT_THROW(Term({1}, {0}, {0, 1}), std::invalid_argument);
    EXPECT_THROW(Term({nan}, {0}, {1}), std::invalid_argument);
    EXPECT_THROW(Term({1}, {nan}, {1}), std::invalid_argument);
    EXPECT_THROW(Term({1}, {0}, {std::numeric_limits<double>::infinity()}), std::invalid_argument);
}

TEST_F(DihedralCosineShiftExp, LaunchPreservesPlanarExtremaForSharpWells)
{
    // Both normals exist at cis and trans. The normalized depth is exactly 2 at cis.
    frame.span(kAtom_z)[3] = 0;
    for (double a : {-1000., 0., 1000.})
    {
        Term sharp({2}, {0}, {a});
        sharp.build({ctx, frame});
        for (int sign : {-1, 1})
        {
            frame.span(kAtom_y)[3] = sign;
            frame.meta.get(kEnergyDihedral) = 0;
            sharp.launch({ctx, frame});
            EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyDihedral), sign == 1 ? -2 : 0);
            EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 0);
        }
        sharp.destroy({ctx, frame});
    }
}

TEST_F(DihedralCosineShiftExp, LaunchDifferentiatesSmallAndLargeNonzeroShapes)
{
    // At phi=pi/2, h=1/2. Factor exp(a)-1 as a difference of squares:
    // E=-2/(1+exp(a/2)), dE/dphi=a/(2 sinh(a/2)).
    for (double a : {-1000., -0.0005, 0.0005, 1000.})
    {
        Term well({2}, {0}, {a});
        well.build({ctx, frame});
        frame.meta.get(kEnergyDihedral) = 0;
        frame.span(kAtom_fz)[0] = 0;
        well.launch({ctx, frame});
        EXPECT_NEAR(frame.meta.get(kEnergyDihedral) * (1 + std::exp(a / 2)), -2, 1e-13);
        EXPECT_NEAR(frame.span(kAtom_fz)[0] * 2 * std::sinh(a / 2) / a, 1, 1e-13);
        well.destroy({ctx, frame});
    }
}

TEST_F(DihedralCosineShiftExp, LaunchProjectsTorqueAtTrans)
{
    // A pi/2 shift at trans gives a positive unit derivative in the cosine limit.
    frame.span(kAtom_y)[3] = -1;
    frame.span(kAtom_z)[3] = 0;
    Term shifted({2}, {std::numbers::pi / 2}, {0});
    shifted.build({ctx, frame});
    shifted.launch({ctx, frame});
    EXPECT_NEAR(frame.meta.get(kEnergyDihedral), -1, 2 * std::numeric_limits<double>::epsilon());
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 1);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[3], 1);
    shifted.destroy({ctx, frame});
}

TEST_F(DihedralCosineShiftExp, LaunchRejectsUndefinedPlanes)
{
    frame.span(kAtom_y)[0] = 0;
    EXPECT_THROW(term.launch({ctx, frame}), std::runtime_error);
}

TEST_F(DihedralCosineShiftExp, LaunchRejectsInvalidTopology)
{
    frame.span(kAtom_num_dihedral)[1] = -1;
    EXPECT_THROW(term.launch({ctx, frame}), std::runtime_error);
    frame.span(kAtom_num_dihedral)[1] = 1;
    frame.span(kAtom_dihedral_type)(1, 0) = 1;
    EXPECT_THROW(term.launch({ctx, frame}), std::runtime_error);
}

TEST_F(DihedralCosineShiftExp, LaunchRebindsAfterFailedFrameChange)
{
    term.launch({ctx, frame});
    cpu::Frame other(frame);
    other.span(kAtom_dihedral_atom)(1, 0) = 9;
    EXPECT_THROW(term.launch({ctx, other}), std::runtime_error);
    term.launch({ctx, frame});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), -2);
    frame.add_dihedral(3, 2, 1, 0, 0);
    term.launch({ctx, frame});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), -4);
}
} // namespace
