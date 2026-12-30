#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/angle_fourier_simple.h"
#include "support/reference.h"
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <span>
#include <vector>

namespace
{
using namespace ATV;
struct AngleFourierSimple : testing::Test
{
    cpu::Frame f{3};
    cpu::Context ctx;
    void SetUp() override
    {
        f.box = cpu::Box::cubic(10);
        for (int i = 0; i < 3; ++i)
        {
            f.span(kAtom_tag)[i] = i;
            f.span(kAtom_x)[i] = i == 0 ? 1 : 0;
            f.span(kAtom_y)[i] = i == 2 ? 1 : 0;
            f.span(kAtom_z)[i] = 0;
            f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
        }
        f.rebuild_tag_index(0, 3);
        f.add_angle(0, 1, 2, 0);
        f.meta.get(kStress).fill(0);
    }

    struct Bend
    {
        Vec3 center, u, v;
        double k, c, order;
    };

    // Repeat independent triples to cover the scalar tail and uniform or mixed batches.
    void launch_bends(const std::vector<Bend>& bends, int copies)
    {
        const int types = static_cast<int>(bends.size());
        f = cpu::Frame(3 * types * copies);
        f.box = cpu::Box::cubic(20);
        std::vector<double> k;
        std::vector<double> c;
        std::vector<double> order;
        for (const auto& bend : bends)
        {
            k.push_back(bend.k);
            c.push_back(bend.c);
            order.push_back(bend.order);
        }
        int i = 0;
        for (int copy = 0; copy < copies; ++copy)
        {
            for (const auto& bend : bends)
            {
                for (const auto& pos : {bend.center + bend.u, bend.center, bend.center + bend.v})
                {
                    f.span(kAtom_tag)[i] = i;
                    f.span(kAtom_x)[i] = f.box.wrap_axis(pos.x(), 0);
                    f.span(kAtom_y)[i] = f.box.wrap_axis(pos.y(), 1);
                    f.span(kAtom_z)[i] = f.box.wrap_axis(pos.z(), 2);
                    f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
                    ++i;
                }
            }
        }
        f.rebuild_tag_index(0, f.nlocal());
        for (int j = 0; j < f.nlocal(); j += 3)
            f.add_angle(j, j + 1, j + 2, (j / 3) % types);
        f.meta.get(kStress).fill(0);
        cpu::AngleFourierSimple angle(k, c, order);
        angle.build({ctx, f});
        angle.launch({ctx, f, 0, 0, true, true});
    }

    static void expect_relative(double actual, double expected, double tolerance = 1e-8)
    {
        if (expected == 0)
        {
            EXPECT_EQ(actual, 0);
        }
        else
        {
            EXPECT_NEAR(actual, expected, tolerance * std::abs(expected));
        }
    }

    void expect_derivatives(int copies, std::span<const double, 6> stress, std::span<const double> forces)
    {
        for (int j = 0; j < 6; ++j)
            expect_relative(f.meta.get(kStress)[j], copies * stress[j]);
        for (int i = 0; i < f.nlocal(); ++i)
        {
            SCOPED_TRACE(i);
            const auto offset = (3 * static_cast<std::size_t>(i)) % forces.size();
            expect_relative(f.span(kAtom_fx)[i], forces[offset]);
            expect_relative(f.span(kAtom_fy)[i], forces[offset + 1]);
            expect_relative(f.span(kAtom_fz)[i], forces[offset + 2]);
        }
    }
};

TEST_F(AngleFourierSimple, ConstructorRejectsInvalidTables)
{
    EXPECT_THROW(cpu::AngleFourierSimple({}, {}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleFourierSimple({1}, {}, {1}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleFourierSimple({1}, {1}, {1, 2}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleFourierSimple({NAN}, {1}, {1}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleFourierSimple({1}, {INFINITY}, {1}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleFourierSimple({1}, {1}, {-INFINITY}), std::invalid_argument);
}

TEST_F(AngleFourierSimple, LaunchMatchesPeriodicBends)
{
    // LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units metal, molecular, periodic
    // cube 20 Å, mass 1, pair_style zero 6. Run 0 with thermo_modify norm no.
    // Each row starts with fourier/simple pe, eangle for the (K,C,n) below.
    // Then pe, eangle, compute pressure NULL angle * vol/nktv2p in xx yy zz xy xz yz
    // order, and gather_atoms("f") in ID order (unused columns padded with zeros).
    // EXTRA-MOLECULE/angle_fourier_simple.cpp AngleFourierSimple::compute uses
    // the endpoint expansion in the interior. For derivatives use lepton no_offset
    // with coeff 0 "K*(1+C*cos(n*theta))", except for the controls noted below.
    const Vec3 p{0.5, 19.25, 0.5};
    const Vec3 q{10.25, 10.5, 10.75};
    const Vec3 u{-1, 2, 2};
    const Vec3 v{1.75, -1.25, 0.375};
    const Vec3 w{0.875, 1.75, 1.5};
    const std::vector<Bend> cases[] = {
        {{p, u, v, 2.25, -0.375, 3}, {q, {1.5, -0.75, 1.25}, w, 0.875, 1.25, 4}},
        {{p, u, v, 1.75, -0.625, 9}},
        {{p, u, w, 1.5, 0.75, 3.5}},
        {{p, u, v, 2, 1, 5}},                              // cosine/periodic 25 1 5
        {{p, u, Vec3{-2, 1, -2} / 2048 - u, 2, -1, 4}},    // cosine/periodic 16 1 4
        {{p, u, v, 2, 0.5, 1}, {q, u, w, 0.75, -0.25, 2}}, // fourier/simple
        {{p, u, v, 1.75, 0, 7}},                           // fourier/simple
    };
    using Pins = std::array<std::array<double, 28>, std::size(cases)>;
    const auto pins = atv_test::Reference::load<Pins>("angle_fourier_simple");
    for (std::size_t row = 0; row < pins.size(); ++row)
    {
        SCOPED_TRACE(row);
        const std::span pin{pins[row]};
        for (int copies : {1, 9})
        {
            SCOPED_TRACE(copies);
            launch_bends(cases[row], copies);
            for (int j : {0, 2})
            {
                expect_relative(f.meta.get(kEnergy), copies * pin[j]);
                expect_relative(f.meta.get(kEnergyAngle), copies * pin[j + 1]);
            }
            expect_derivatives(copies, pin.subspan<4, 6>(), pin.subspan(10, 9 * cases[row].size()));
        }
    }
}

TEST_F(AngleFourierSimple, LaunchFractionalModeMatchesHalfAngleNearPi)
{
    for (double delta : {1e-7, 1e-5, 1e-4})
    {
        SCOPED_TRACE(delta);
        // θ = π - atan(δ), so -dE/dθ = cos(atan(δ)/2)/2.
        const double half = std::atan(delta) / 2;
        const double q = std::cos(half) / 2;
        const double r = q / (1 + delta * delta);
        const double forces[] = {0, -q, 0, delta * r, q + r, 0, -delta * r, -r, 0};
        const double stress[] = {delta * r, -delta * r, 0, -delta * delta * r, 0, 0};
        for (int copies : {1, 9})
        {
            SCOPED_TRACE(copies);
            launch_bends({{{1, 0, 0}, {1, 0, 0}, {-1, delta, 0}, 1, 1, 0.5}}, copies);
            expect_relative(f.meta.get(kEnergyAngle), copies * (1 + std::sin(half)), 1e-12);
            expect_derivatives(copies, stress, forces);
        }
    }
}

TEST_F(AngleFourierSimple, LaunchRejectsOppositeObliqueLegsInBatch)
{
    EXPECT_THROW(launch_bends({{{1.1, 1.3, 0}, {-1.1, -1.3, 0}, {1.1, 1.3, 0}, 1, 1, 0.5}}, 9), std::runtime_error);
}

TEST_F(AngleFourierSimple, LaunchThirdHarmonicIsStationaryAtSixtyDegrees)
{
    // Unit vectors along (1,1,0) and (0,1,1) give x=1/2 and T'_3=12x²-3=0.
    f.span(kAtom_y)[0] = 1;
    f.span(kAtom_z)[2] = 1;
    cpu::AngleFourierSimple angle({2}, {0.5}, {-3});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, true, true});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 1);
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergyAngle), 1);
    EXPECT_NEAR(f.span(kAtom_fz)[0], 0, 1e-14);
    EXPECT_NEAR(f.meta.get(kStress)[4], 0, 1e-14);
}

TEST_F(AngleFourierSimple, LaunchVirialOnlyDifferentiatesSignedFirstMode)
{
    cpu::AngleFourierSimple angle({-2}, {3}, {1});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, false, true});
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[3], 6);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], 0);
}

TEST_F(AngleFourierSimple, LaunchZeroOrderKeepsTheOffset)
{
    cpu::AngleFourierSimple angle({2}, {-3}, {0});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, true, true});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), -4);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], 0);
}

TEST_F(AngleFourierSimple, LaunchCollinearModesHaveZeroForce)
{
    f.span(kAtom_y)[2] = 0;
    f.span(kAtom_x)[2] = -2;
    cpu::AngleFourierSimple angle({2, 2, 2, 0}, {1, 1, 0, 1}, {2, 3, 0.5, 0.5});
    angle.build({ctx, f});
    for (int type = 0; type < 4; ++type)
    {
        f.span(kAtom_angle_type)(1, 0) = type;
        f.clear_tag_index();
        f.rebuild_tag_index(0, 3);
        f.meta.get(kEnergy) = 0;
        angle.launch({ctx, f, type, 0, true, true});
        constexpr double expected[] = {4, 0, 2, 0};
        EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), expected[type]);
        EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 0);
        EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[2], 0);
    }
}

TEST_F(AngleFourierSimple, LaunchFractionalModeDistinguishesEndpointsAndRequests)
{
    f.span(kAtom_x)[2] = 2;
    f.span(kAtom_y)[2] = 0;
    cpu::AngleFourierSimple angle({2}, {-1}, {0.5});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, true, true});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 0);
    f.span(kAtom_x)[2] = -2;
    angle.launch({ctx, f, 1, 0, false, false});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 2);
    EXPECT_THROW(angle.launch({ctx, f, 2, 0, true, false}), std::runtime_error);
    EXPECT_THROW(angle.launch({ctx, f, 3, 0, false, true}), std::runtime_error);

    // sqrt(2) * sqrt(8) can exceed 4 even for exactly opposite legs.
    f.span(kAtom_y)[0] = 1;
    f.span(kAtom_y)[2] = -2;
    EXPECT_THROW(angle.launch({ctx, f, 4, 0, true, true}), std::runtime_error);
}

TEST_F(AngleFourierSimple, LaunchFractionalModeResolvesOneUlpFromStraight)
{
    f.span(kAtom_x)[0] = 1.1;
    f.span(kAtom_y)[0] = 1.3;
    f.span(kAtom_x)[2] = -1.1;
    f.span(kAtom_y)[2] = -1.3;
    cpu::AngleFourierSimple angle({1}, {1}, {0.5});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, false, false});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 1);
    EXPECT_THROW(angle.launch({ctx, f, 1, 0, true, false}), std::runtime_error);
    EXPECT_THROW(angle.launch({ctx, f, 2, 0, false, true}), std::runtime_error);

    // For a normal along +z, fi = (uy, -ux, 0)/(2 |u|²) at the limit.
    f.span(kAtom_y)[2] = std::nextafter(f.span(kAtom_y)[2], StorageReal{0});
    angle.launch({ctx, f, 3, 0, true, true});
    EXPECT_NEAR(f.span(kAtom_fx)[0], 1.3 / 5.8, 1e-14);
    EXPECT_NEAR(f.span(kAtom_fy)[0], -1.1 / 5.8, 1e-14);
}

TEST_F(AngleFourierSimple, LaunchFractionalModeResolvesNearlyOppositeLegs)
{
    // At θ = π - atan(δ), E = 1 + sin(atan(δ)/2) and -dE/dθ = cos(atan(δ)/2)/2.
    // Here 1 + δ² rounds to 1, so the transverse force magnitude rounds to 1/2.
    constexpr double delta = 0x1p-30;
    f.span(kAtom_x)[2] = -1;
    f.span(kAtom_y)[2] = delta;
    cpu::AngleFourierSimple angle({1}, {1}, {0.5});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, false, true});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 1 + delta / 2);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[0], delta / 2);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[1], -delta / 2);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], 0);

    angle.launch({ctx, f, 1, 0, true, false});
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], -0.5);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[1], 1);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], -delta / 2);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[2], -0.5);
}

TEST_F(AngleFourierSimple, LaunchRejectsUnknownType)
{
    f.span(kAtom_angle_type)(1, 0) = 1;
    cpu::AngleFourierSimple angle({1}, {1}, {1});
    angle.build({ctx, f});
    EXPECT_THROW(angle.launch({ctx, f, 0, 0}), std::runtime_error);
}

TEST_F(AngleFourierSimple, LaunchRejectsWrappedZeroLeg)
{
    f.span(kAtom_x)[0] = 10;
    cpu::AngleFourierSimple angle({1}, {1}, {1});
    angle.build({ctx, f});
    EXPECT_THROW(angle.launch({ctx, f, 0, 0, false, false}), std::runtime_error);
}
} // namespace
