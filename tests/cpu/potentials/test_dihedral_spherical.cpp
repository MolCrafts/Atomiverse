#include "atomiverse/cpu/potentials/dihedral_spherical.h"

#include "atomiverse/core/vec3.h"
#include "support/reference.h"

#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>

namespace
{
using namespace ATV;
using Term = cpu::DihedralSpherical;

struct DihedralSpherical : testing::Test
{
    cpu::Frame frame{4};
    cpu::Context ctx;
    // E = -2 cos(phi). A zero first factor still has slope 2 at pi/2.
    Term term{{{}, {{2, -1, 0, 0, 0, 1, 2, 0, 2, 2}}}};

    void SetUp() override
    {
        frame.box = cpu::Box::cubic(16);
        frame.rebuild_tag_index(0, 4);
        frame.add_dihedral(0, 1, 2, 3, 1);
        for (int i = 0; i < 4; ++i)
        {
            frame.span(kAtom_x)[i] = static_cast<double>(i > 0);
            frame.span(kAtom_y)[i] = static_cast<double>(i > 1);
            frame.span(kAtom_z)[i] = static_cast<double>(i > 2);
            frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] = frame.span(kAtom_fz)[i] = 0;
        }
        term.build({ctx, frame});
    }
    void TearDown() override { term.destroy({ctx, frame}); }
};

TEST_F(DihedralSpherical, ConstructorRejectsInvalidCoefficients)
{
    EXPECT_THROW(Term(std::vector<std::vector<cpu::SphericalTerm>>{}), std::invalid_argument);
    EXPECT_THROW(Term(std::vector<std::vector<cpu::SphericalTerm>>(2)), std::invalid_argument);
    using T = cpu::SphericalTerm;
    for (const auto field : {&T::C, &T::K, &T::a, &T::u, &T::L, &T::b, &T::v, &T::M, &T::c, &T::w})
    {
        for (const double bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
        {
            auto rows = term.terms();
            rows[1][0].*field = bad;
            EXPECT_THROW((void)Term(rows), std::invalid_argument);
        }
    }
}

TEST_F(DihedralSpherical, LaunchMatchesSphericalProducts)
{
    // LAMMPS 22 Jul 2025 Update 4, units lj, periodic 12^3, pair_style zero 4,
    // dihedral_style spherical, consecutive quadruplets, dihedral_coeff type N
    // followed by the products below (shifts in degrees), thermo_modify norm no, run 0.
    // pe, edihed, gather_atoms f (tag order, padded to five atoms), then the six
    // sums of xu*fx ... yu*fz. The raw pressure tally reverses the first arm,
    // adding 2 (j-i) outer F_i per quadruplet to the physical virial.
    const auto pins = atv_test::Reference::load<std::array<std::array<double, 23>, 8>>("dihedral_spherical");
    const auto check = [](double value, double pin) {
        EXPECT_NEAR(value, pin, pin == 0 ? 1e-12 : 1e-8 * std::abs(pin));
    };
    constexpr double deg = std::numbers::pi / 180;
    constexpr cpu::SphericalTerm a{1.7, 2, 31 * deg, 0.8, 1, 73 * deg, 1.2, 3, -19 * deg, -0.4};
    constexpr cpu::SphericalTerm b{-0.63, 1.25, -41 * deg, 1.3, 2.5, 14 * deg, -0.2, 1, 83 * deg, 0.7};
    constexpr cpu::SphericalTerm c{0.45, 0, 0, 2, 1, 42 * deg, 0.6, 0, 0, 2};
    const std::vector<Vec3> chain{
        {11.15, 0.35, 11.80}, {12.35, -0.45, 12.45}, {13.40, -0.87, 13.81}, {13.85, 0.48, 13.53}};
    const auto verify = [&](std::size_t row, const std::vector<Vec3>& xyz,
                            const std::vector<std::vector<cpu::SphericalTerm>>& rows) {
        SCOPED_TRACE(row);
        const auto& pin = pins[row];
        const auto n = static_cast<int>(xyz.size());
        cpu::Frame f(n);
        f.box = cpu::Box::cubic(12);
        for (int i = 0; i < n; ++i)
        {
            f.span(kAtom_x)[i] = f.box.wrap_axis(xyz[i].x(), 0);
            f.span(kAtom_y)[i] = f.box.wrap_axis(xyz[i].y(), 1);
            f.span(kAtom_z)[i] = f.box.wrap_axis(xyz[i].z(), 2);
            f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
            f.span(kAtom_tag)[i] = 7 + 3 * i;
        }
        f.rebuild_tag_index(0, n);
        for (int i = 0; i < n - 3; ++i)
        {
            const auto tags = f.span(kAtom_tag);
            f.add_dihedral(tags[i], tags[i + 1], tags[i + 2], tags[i + 3], i);
        }
        Term style(rows);
        style.build({ctx, f});
        style.launch({ctx, f});
        style.destroy({ctx, f});
        check(f.meta.get(kEnergy), pin[0]);
        check(f.meta.get(kEnergyDihedral), pin[1]);
        const auto& stress = f.meta.get(kStress);
        for (int d = 0; d < 6; ++d)
            check(stress[d], pin[17 + d]);
        EXPECT_LT(std::abs(stress[0] + stress[1] + stress[2]), 1e-12);
        Vec3 net{};
        Vec3 torque{};
        std::array<Vec3, 5> forces{};
        for (int i = 0; i < n; ++i)
        {
            forces[i] = {f.span(kAtom_fx)[i], f.span(kAtom_fy)[i], f.span(kAtom_fz)[i]};
            for (int d = 0; d < 3; ++d)
                check(forces[i][d], pin[2 + 3 * i + d]);
            net = net + forces[i];
            torque = torque + (xyz[i] - xyz[1]).cross(forces[i]);
        }
        for (int d = 0; d < 3; ++d)
        {
            EXPECT_NEAR(net[d], 0, 1e-12);
            EXPECT_NEAR(torque[d], 0, 1e-12);
        }
        return forces;
    };

    const auto forces = verify(0, chain, {{a, b}});
    auto reflected = chain;
    for (auto& r : reflected)
        r.z() = 24 - r.z();
    verify(1, reflected, {{a, b}});
    auto mixed = chain;
    mixed.emplace_back(15.06, 0.81, 14.27);
    verify(2, mixed, {{a, b}, {c, a}});
    verify(3, chain, {{{0.7, 0, 0, 2, 0, 0, 2, 0, 0, 2}}});
    verify(4, chain, {{{a.C, a.K, a.a, a.u, 0, 0, 2, 0, 0, 2}}});
    verify(5, chain, {{{a.C, 0, 0, 2, a.L, a.b, a.v, 0, 0, 2}}});
    verify(6, chain, {{{a.C, 0, 0, 2, 0, 0, 2, a.M, a.c, a.w}}});
    verify(7, {{1, 2, 1}, {1, 1, 1}, {2, 1, 1}, {2, 2, 1}}, {{a, b}});

    // Coupled deck, pe after rotating one endpoint by ±1e-5 rad
    // about each axis while holding the other two angles fixed.
    const auto slope = [&](int end, const Vec3& axis, const Vec3& arm, double minus, double plus) {
        const Vec3 motion = axis.normalized().cross(arm);
        const int offset = 2 + 3 * end;
        const auto& pin = pins[0];
        const Vec3 oracle(pin[offset], pin[offset + 1], pin[offset + 2]);
        check(-forces[end].dot(motion), -oracle.dot(motion));
        check(-forces[end].dot(motion), (plus - minus) / 2e-5);
    };
    const Vec3 axis = chain[2] - chain[1];
    const Vec3 left = chain[0] - chain[1];
    const Vec3 right = chain[3] - chain[2];
    slope(3, axis, right, -2.593082058512037, -2.593108983849714);
    slope(0, axis.cross(left), left, -2.5930711326390874, -2.593119910188242);
    slope(3, right.cross(axis), right, -2.5930144695193804, -2.593176572164365);
}

TEST_F(DihedralSpherical, LaunchHonorsIndependentForceAndVirialRequests)
{
    // Unit steps in x,y,z. F_iz=2, F_lx=-2, W_xz=-2.
    frame.meta.get(kStress)[4] = 3;
    frame.span(kAtom_fz)[0] = 5;
    term.launch({ctx, frame, 0, 0, false, true});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyDihedral), 0);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[4], 1);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 5);
    term.launch({ctx, frame, 0, 1, true, false});
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[4], 1);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 7);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[3], -2);

    // Trans, with no row change. Each launch adds -2 cos(pi) = 2.
    frame.span(kAtom_x)[3] = 2;
    frame.span(kAtom_z)[3] = 0;
    frame.meta.get(kEnergy) = 3;
    term.launch({ctx, frame, 0, 2, false, false});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 5);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyDihedral), 2);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 7);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[4], 1);
}

TEST_F(DihedralSpherical, LaunchRejectsMissingRowsAndPartnersBeforeCaching)
{
    for (const int type : {-1, 0, 2})
    {
        frame.span(kAtom_dihedral_type)(1, 0) = type;
        EXPECT_THROW(term.launch({ctx, frame}), std::runtime_error);
    }
    frame.span(kAtom_dihedral_type)(1, 0) = 1;
    frame.span(kAtom_num_dihedral)[1] = -1;
    EXPECT_THROW(term.launch({ctx, frame}), std::runtime_error);
    frame.span(kAtom_num_dihedral)[1] = 1;
    frame.span(kAtom_dihedral_atom)(1, 0) = 9;
    EXPECT_THROW(term.launch({ctx, frame}), std::runtime_error);
    frame.span(kAtom_dihedral_atom)(1, 0) = 0;
    term.launch({ctx, frame});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 2);
    frame.add_dihedral(3, 2, 1, 0, 1);
    term.launch({ctx, frame});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 6);
}

TEST_F(DihedralSpherical, LaunchRejectsUndefinedPlane)
{
    frame.span(kAtom_z)[3] = 0;
    frame.span(kAtom_y)[3] = 2;
    EXPECT_THROW(term.launch({ctx, frame}), std::runtime_error);
}
} // namespace
