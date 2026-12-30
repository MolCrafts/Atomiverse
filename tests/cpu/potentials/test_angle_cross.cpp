#include "atomiverse/cpu/potentials/angle_cross.h"
#include "support/reference.h"
#if defined(ATV_HAS_EVALUATE) && defined(ATV_HAS_NEIGHBOR)
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include <utility>
#endif
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <iterator>
#include <numbers>
#include <span>
#include <stdexcept>

namespace
{
using namespace ATV;

struct AngleCross : testing::Test
{
    cpu::Frame frame{3};
    cpu::Context context;
    // u=(-1,0,0), v=(0,2,0), p=1/2, q=1, d=0. Hence E=1,
    // dE/dr=2, dE/ds=1 and dE/dtheta=2.5.
    cpu::AngleCross angle{{2}, {-1}, {3}, {0.5}, {1}, {std::numbers::pi / 2}};

    void SetUp() override
    {
        frame.box = cpu::Box::cubic(10);
        for (int i = 0; i < 3; ++i)
        {
            frame.span(kAtom_tag)[i] = i;
            frame.span(kAtom_x)[i] = i == 0 ? 9 : 0;
            frame.span(kAtom_y)[i] = i == 2 ? 2 : 0;
            frame.span(kAtom_z)[i] = 0;
            frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] = frame.span(kAtom_fz)[i] = 0;
        }
        frame.rebuild_tag_index(0, 3);
        frame.add_angle(0, 1, 2, 0);
        frame.meta.get(kStress).fill(0);
    }
};

TEST_F(AngleCross, ConstructorRejectsInvalidTables)
{
    EXPECT_THROW(cpu::AngleCross({}, {}, {}, {}, {}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleCross({1}, {2}, {3}, {1, 2}, {1}, {0}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleCross({1}, {NAN}, {3}, {1}, {1}, {0}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleCross({1}, {2}, {3}, {1}, {1}, {INFINITY}), std::invalid_argument);
}

TEST_F(AngleCross, DeclareGhostsCoversBondedEndpoints)
{
    GhostContract expected;
    expected.declare(base_fields::kEngine);
    GhostContract actual;
    actual.declare(angle.declare_ghosts());
    EXPECT_EQ(actual, expected);
}

TEST_F(AngleCross, LaunchAccumulatesOnlyEnergy)
{
    frame.meta.get(kEnergy) = 3;
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, false, false});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 4);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyAngle), 1);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], 0);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[3], 0);
}

TEST_F(AngleCross, LaunchProjectsForcesWithoutStress)
{
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, true, false});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 2);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], 2.5);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[2], -1.25);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[2], -1);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[3], 0);
}

TEST_F(AngleCross, LaunchTalliesStressWithoutForces)
{
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, false, true});
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[0], -2);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[1], -2);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[3], -2.5);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 0);
}

TEST_F(AngleCross, LaunchSumsSharedAtomsAcrossMixedTypesAndTail)
{
    for (int m = 1; m < 17; ++m)
        frame.add_angle(0, 1, 2, m % 2);
    // Type 1 has p=-1, q=1/2, d=0, E=1.5 and angular derivative -3.
    cpu::AngleCross mixed({2, -3}, {-1, 2}, {3, -2}, {0.5, 2}, {1, 1.5}, {std::numbers::pi / 2, std::numbers::pi / 2});
    mixed.build({context, frame});
    mixed.launch({context, frame, 0, 0, true, true});
    EXPECT_NEAR(frame.meta.get(kEnergyAngle), 21, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], 6, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fy)[0], -1.5, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fy)[2], -33, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fy)[1], 34.5, 1e-12);
    EXPECT_NEAR(frame.meta.get(kStress)[3], 1.5, 1e-12);
}

// LAMMPS 22 Jul 2025 Update 4, units lj, atom_style molecular, periodic cube 10,
// angle_style cross, run 0, thermo_modify norm no. After pe the reference gives
// eangle, gather_atoms f in tag order and volume * compute pressure NULL pair angle.
void expect_observables(const cpu::Frame& f, double pe, std::span<const double> expected)
{
    ASSERT_EQ(expected.size(), 1u + 3u * f.nlocal() + 6u);
    // A zero reference requires an exact zero, including in the collinear limit.
    const auto check = [](double actual, double ref) { EXPECT_NEAR(actual, ref, 1e-8 * std::abs(ref)); };
    check(f.meta.get(kEnergy), pe);
    check(f.meta.get(kEnergyAngle), expected[0]);
    std::size_t next = 1;
    for (int tag = 0; tag < f.nlocal(); ++tag)
    {
        SCOPED_TRACE(tag);
        const int row = f.meta.get(cpu::kTagIndex).at(tag);
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            check(f.span(key)[row], expected[next++]);
    }
    for (double value : f.meta.get(kStress))
        check(value, expected[next++]);
}

using Point = std::array<double, 3>;
constexpr Point center{0.25, 9.75, 0.5};
constexpr Point horizontal{9.25, 9.75, 0.5};
constexpr Point vertical{0.25, 1.25, 0.5};
constexpr double degree = std::numbers::pi / 180;

void set_position(cpu::Frame& f, int row, const Point& xyz)
{
    f.span(kAtom_x)[row] = xyz[0];
    f.span(kAtom_y)[row] = xyz[1];
    f.span(kAtom_z)[row] = xyz[2];
}

TEST_F(AngleCross, LaunchMatchesLammpsPeriodicTriplets)
{
    // pair_style zero 3.5, angle 1-2-3 of type 1, pe = eangle. Each row
    // gives the two endpoints and angle_coeff 1 (theta0 in degrees).
    // Vary one side of (1.21, 1.58, 2.03) at a time to 1.31, 1.69 or 2.17.
    struct Triangle
    {
        const char* name;
        Point left, right;
        std::array<double, 6> coeff;
    };
    constexpr Point left{9.443333333333333, 0.15333333333333243, 1.3066666666666666};
    constexpr Point right{1.3465934239533706, 0.7803124322178334, 0.9820157202411488};
    constexpr std::array<double, 6> full{3.25, -1.75, 2.625, 1.05, 1.37, 107};
    constexpr Triangle cases[]{
        {"base", left, right, full},
        {"r12",
         {9.376666666666667, 0.18666666666666742, 1.3733333333333333},
         {1.2797675382541907, 0.8147293703152592, 1.0498456011881645},
         full},
        {"r32", left, {1.3204245373461099, 0.9027799092469362, 1.1175676405738817}, full},
        {"r13", left, {1.489130000799503, 0.6798738024523949, 0.8103088020526443}, full},
        {"stretch-stretch", left, right, {3.25, 0, 0, 1.05, 1.37, 107}},
        {"left bend", left, right, {0, -1.75, 0, 1.05, 1.37, 107}},
        {"right bend", left, right, {0, 0, 2.625, 1.05, 1.37, 107}},
        {"reversed", right, left, {3.25, 2.625, -1.75, 1.37, 1.05, 107}},
        {"planar", horizontal, vertical, full},
        {"straight", horizontal, {1.5, 9.75, 0.5}, full},
        {"floor", horizontal, {1.5, 9.7505, 0.5}, full},
        {"equilibrium", horizontal, vertical, {3.25, -1.75, 2.625, 1, 1.5, 90}},
    };
    const auto pins = atv_test::Reference::load<std::array<std::array<double, 16>, std::size(cases)>>("angle_cross");
    set_position(frame, 1, center);
    for (std::size_t i = 0; i < pins.size(); ++i)
    {
        SCOPED_TRACE(cases[i].name);
        auto triangle = frame;
        set_position(triangle, 0, cases[i].left);
        set_position(triangle, 2, cases[i].right);
        const auto& [kss, kbs0, kbs1, r00, r01, theta0] = cases[i].coeff;
        cpu::AngleCross term{{kss}, {kbs0}, {kbs1}, {r00}, {r01}, {theta0 * degree}};
        term.build({context, triangle});
        term.launch({context, triangle, 0, 0, true, true});
        expect_observables(triangle, pins[i][0], pins[i]);
    }
}

#if defined(ATV_HAS_EVALUATE) && defined(ATV_HAS_NEIGHBOR)
TEST_F(AngleCross, LaunchMatchesLammpsWithMixedTypesAndLennardJones)
{
    // Same run, angles 1-2-3 and 2-3-4 of types 1 and 2 with the coefficients below.
    // pair_style lj/cut 2.5, pair_coeff * * 1 1, special_bonds lj 1 1 1.
    constexpr Point positions[]{horizontal, center, vertical, {1.35, 1.85, 1.3}};
    cpu::Frame chain{4};
    chain.box = frame.box;
    for (int i = 0; i < chain.nlocal(); ++i)
    {
        set_position(chain, i, positions[i]);
        chain.span(kAtom_tag)[i] = i;
        chain.span(kAtom_type)[i] = 0;
        chain.span(kAtom_mass)[i] = 1;
    }
    chain.rebuild_tag_index(0, chain.nlocal());
    chain.add_angle(0, 1, 2, 0);
    chain.add_angle(1, 2, 3, 1);
    cpu::Evaluate eval;
    eval.set_units("lj");
    eval.set_neighbor(cpu::NeighborList<>{2.5, 0.3});
    cpu::PairLJCut pair(1, 1, 2.5);
    pair.set_energy_shift(false);
    eval.set_evaluator(std::move(pair));
    eval.set_evaluator(cpu::AngleCross{
        {3.25, -1.4}, {-1.75, 0.75}, {2.625, -0.9}, {1.05, 1.21}, {1.37, 1.13}, {107 * degree, 95 * degree}});
    eval.build();
    eval.run(chain);

    constexpr double expected[]{
        -0.3270696370371487,  -22.855679106349072,  0.7326281617739268,    0,
        23.288324104585243,   -0.46518469247069044, -0.040562746385293405, -0.027252133032159453,
        -0.12237523775529036, 0.33539392107912125,  -0.4053928652040133,   -0.14506823154794585,
        -0.29483117469382786, 22.409746954624644,   -0.48820614288362174,  -0.2358649397550623,
        -0.8922032164766673,  -0.32431429216321067, -0.11605458523835671,
    };
    expect_observables(chain, -1.096782832458789, expected);
}
#endif

TEST_F(AngleCross, LaunchKeepsRadialForcesOnStraightLegs)
{
    // At theta = pi the radial derivatives gain -pi/2 and 3pi/2.
    frame.span(kAtom_x)[2] = 2;
    frame.span(kAtom_y)[2] = 0;
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, true, true});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 2 - std::numbers::pi / 2);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[2], -1 - 3 * std::numbers::pi / 2);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], 0);
}

TEST_F(AngleCross, LaunchKeepsBendWhenCosineRoundsToMinusOne)
{
    // The transverse projection is (dE/dtheta) * v_y / (0.001 r s).
    frame.span(kAtom_x)[2] = 2;
    frame.span(kAtom_y)[2] = 1e-10;
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, true, false});
    EXPECT_NEAR(frame.span(kAtom_fy)[0], 1.25e-7, 1e-15);
}

TEST_F(AngleCross, LaunchRejectsOutOfRangeRawTypes)
{
    for (int type : {-1, 1})
    {
        frame.span(kAtom_angle_type)(1, 0) = type;
        angle.build({context, frame});
        EXPECT_THROW(angle.launch({context, frame, 0, 0, true, true}), std::runtime_error);
        angle.destroy({context, frame});
    }
}

TEST_F(AngleCross, LaunchRejectsZeroMinimumImageLeg)
{
    frame.span(kAtom_x)[0] = 10;
    angle.build({context, frame});
    EXPECT_THROW(angle.launch({context, frame, 0, 0, false, false}), std::runtime_error);
}
} // namespace
