#include "atomiverse/cpu/dynamics/fix_wall_lj.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "cpu/driver/driver_test_helpers.h"
#include "wall_lj_helpers.h"
#include <algorithm>

using ATV::cpu::md::FixWallLJ126;
using ATV::cpu::md::FixWallLJ93;

TEST(FixWallLJ93, ConstructorRejectsInvalidParameters) { atv_test::invalid_wall<FixWallLJ93>(); }
TEST(FixWallLJ126, ConstructorRejectsInvalidParameters) { atv_test::invalid_wall<FixWallLJ126>(); }

// epsilon = 1/2, sigma = 2. Supply the unshifted coefficients independently.
TEST(FixWallLJ93, LaunchAddsRequestedOwnedContributions) { atv_test::wall_faces<FixWallLJ93>(9, 3, 512. / 15, 4); }
TEST(FixWallLJ126, LaunchAddsRequestedOwnedContributions) { atv_test::wall_faces<FixWallLJ126>(12, 6, 8192, 128); }
TEST(FixWallLJ93, LaunchRejectsSlabBeforeWriting) { atv_test::rejected_slab<FixWallLJ93>(); }
TEST(FixWallLJ126, LaunchRejectsSlabBeforeWriting) { atv_test::rejected_slab<FixWallLJ126>(); }

TEST(FixWallLJ93, ConstructorRejectsInvalidRamp)
{
    constexpr double limit = std::numeric_limits<double>::max();
    EXPECT_THROW(FixWallLJ93(0, -1, 0, 1, 1, 3, std::numeric_limits<double>::infinity(), 0, 2), std::invalid_argument);
    EXPECT_THROW(FixWallLJ93(0, -1, -limit, 1, 1, 3, limit, 0, 2), std::invalid_argument);
    EXPECT_THROW(FixWallLJ93(0, -1, 0, 1, 1, 3, 1, -1, 2), std::invalid_argument);
    EXPECT_THROW(FixWallLJ93(0, -1, 0, 1, 1, 3, 1, 2, 2), std::invalid_argument);
    EXPECT_THROW(FixWallLJ93(0, -1, 0, 1, 1, 3, 1, 2, 1), std::invalid_argument);
}

TEST(FixWallLJ93, RampReportsPrescribedMotion)
{
    const FixWallLJ93 fixed(0, -1, 2, 1, 1, 3);
    EXPECT_FALSE(fixed.ramp().has_value());
    const FixWallLJ93 moving(0, -1, 2, 1, 1, 3, 2.5, 1, 4);
    const auto& ramp = moving.ramp();
    ASSERT_TRUE(ramp.has_value());
    EXPECT_DOUBLE_EQ(ramp->stop, 2.5);
    EXPECT_EQ(ramp->first, 1);
    EXPECT_EQ(ramp->last, 4);
}

TEST(FixWallLJ93, LaunchSamplesRampAtDriftedCoordinates)
{
    using namespace ATV;
    cpu::Context ctx;
    constexpr BigInt last = std::numeric_limits<BigInt>::max();
    constexpr BigInt first = last - 2;
    for (int side : {-1, 1})
    {
        FixWallLJ93 wall(1, side, 4, 1, 1, 3, 4 - 2 * side, first, last);
        const auto check = [&](BigInt step, bool setup, double gap) {
            cpu::Frame frame(1);
            frame.span(kAtom_y)[0] = 4 - 3 * side;
            frame.span(kAtom_fy)[0] = 0;
            frame.meta.get(kEnergy) = 0;
            frame.meta.get(kStress)[1] = 0;
            ctx.exec.initializing_forces = setup;
            wall.launch({ctx, frame, slot_of(md::Phase::post_force), step});
            // Integrated LJ half-space with unit parameters, shifted at d=3.
            const auto raw = [](double d) { return 2 / (15 * std::pow(d, 9)) - 1 / std::pow(d, 3); };
            const double g = gap < 3 ? 1.2 / std::pow(gap, 10) - 3 / std::pow(gap, 4) : 0;
            EXPECT_NEAR(frame.meta.get(kEnergy), raw(gap) - raw(3), 1e-12);
            EXPECT_NEAR(frame.span(kAtom_fy)[0], -side * g, 1e-12);
            EXPECT_NEAR(frame.meta.get(kStress)[1], gap * g, 1e-12);
            EXPECT_NEAR(wall.last_reaction(), side * g, 1e-12);
        };
        check(0, false, 3);
        check(first, true, 3);
        check(first, false, 2);
        check(first + 1, true, 2);
        check(last - 1, false, 1);
        check(last, false, 1);
    }
}

TEST(FixWallLJ93, LaunchRejectsMovingContactBeforeWriting)
{
    using namespace ATV;
    cpu::Context ctx;
    cpu::Frame frame(2);
    frame.span(kAtom_x)[0] = 2;
    frame.span(kAtom_x)[1] = 1;
    frame.span(kAtom_fx)[0] = 0;
    frame.meta.get(kEnergy) = 0;
    frame.meta.get(kStress)[0] = 0;
    FixWallLJ93 wall(0, -1, 0, 1, 1, 3, 1, 0, 1);
    wall.launch({ctx, frame, slot_of(evaluate::Phase::evaluate), 0});
    const double reaction = wall.last_reaction();
    const double energy = frame.meta.get(kEnergy);
    const double force = frame.span(kAtom_fx)[0];
    const double virial = frame.meta.get(kStress)[0];
    EXPECT_THROW(wall.launch({ctx, frame, slot_of(md::Phase::force), 0}), std::runtime_error);
    EXPECT_EQ(wall.last_reaction(), reaction);
    EXPECT_EQ(frame.meta.get(kEnergy), energy);
    EXPECT_EQ(frame.span(kAtom_fx)[0], force);
    EXPECT_EQ(frame.meta.get(kStress)[0], virial);
}

TEST(FixWallLJ93, LaunchHoldsExactStopAfterRamp)
{
    using namespace ATV;
    cpu::Context ctx;
    cpu::Frame frame(1);
    frame.span(kAtom_x)[0] = 2;
    frame.span(kAtom_fx)[0] = 0;
    frame.meta.get(kEnergy) = 0;
    // Adding the rounded displacement to this distant start would give zero instead of one.
    FixWallLJ93 wall(0, -1, -1e20, 1, 1, 3, 1, 0, 1);
    wall.launch({ctx, frame, slot_of(md::Phase::post_force), 5, true, false});
    // At unit gap the integrated half-space gives 9(2/15) - 3.
    EXPECT_NEAR(frame.span(kAtom_fx)[0], -1.8, 1e-12);
}

namespace
{
using namespace ATV;

// LAMMPS 22 Jul 2025 Update 4, units lj, boundary f p p, four unit masses at rest,
// pair_style zero 2.5, fix n all nve, timestep 0.002. fix w all wall/lj93
// xlo v_lo 0.5 1 2.5 xhi v_hi 0.75 1 2.5 units box, fix_modify w energy yes virial yes.
// lo,hi = ramp(2,2.2),ramp(10,9.8) or constants 2,10. Run 0,2,2 or 4 with start 0 stop 4.
// Unnormalized pe, f_w[1], f_w[2] and gathered x,v,f in tag order.
struct WallSample
{
    double energy;
    double low;
    double high;
    double x[4];
    double vx[4];
    double fx[4];
};

constexpr WallSample initial{-0.8120879590555828,
                             0.839496952663183,
                             -0.939714419843585,
                             {2.95, 8.8, 4.5, 6},
                             {},
                             {-0.839496952663183, 0.939714419843585, 0, 0}};
constexpr double y[4] = {3, 6, 9, 4};
constexpr double z[4] = {3, 6, 9, 8};

cpu::Frame slab()
{
    auto frame = atv_test::make_trivial_frame(4);
    frame.box = cpu::Box(cpu::Box::cubic(12).cell(), {false, true, true});
    for (int i = 0; i < 4; ++i)
    {
        frame.span(kAtom_type)[i] = 1;
        frame.span(kAtom_x)[i] = initial.x[i];
        frame.span(kAtom_y)[i] = y[i];
        frame.span(kAtom_z)[i] = z[i];
        for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
            frame.span(key)[i] = 0;
    }
    frame.rebuild_tag_index(0, 4);
    return frame;
}

void configure_slab(cpu::md::MD& sim, FixWallLJ93& low, FixWallLJ93& high)
{
    sim.set_units("lj");
    sim.set_integrator(cpu::md::VelocityVerlet{0.002});
    sim.set_observer_ref(low);
    sim.set_observer_ref(high);
    sim.build();
}

void check_sample(const cpu::Frame& frame, const FixWallLJ93& low, const FixWallLJ93& high, const WallSample& pin)
{
    EXPECT_NEAR(frame.meta.get(kEnergy), pin.energy, 1e-8 * std::abs(pin.energy));
    EXPECT_NEAR(low.last_reaction(), pin.low, 1e-8 * std::abs(pin.low));
    EXPECT_NEAR(high.last_reaction(), pin.high, 1e-8 * std::abs(pin.high));
    ASSERT_EQ(frame.nlocal(), 4);
    for (int i = 0; i < 4; ++i)
    {
        SCOPED_TRACE(i);
        EXPECT_NEAR(frame.span(kAtom_x)[i], pin.x[i], 1e-8 * std::abs(pin.x[i]));
        EXPECT_NEAR(frame.span(kAtom_vx)[i], pin.vx[i], 1e-10 + 1e-8 * std::abs(pin.vx[i]));
        EXPECT_NEAR(frame.span(kAtom_fx)[i], pin.fx[i], pin.fx[i] == 0 ? 1e-10 : 1e-8 * std::abs(pin.fx[i]));
        EXPECT_DOUBLE_EQ(frame.span(kAtom_y)[i], y[i]);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_z)[i], z[i]);
        EXPECT_NEAR(frame.span(kAtom_vy)[i], 0, 1e-10);
        EXPECT_NEAR(frame.span(kAtom_vz)[i], 0, 1e-10);
        EXPECT_NEAR(frame.span(kAtom_fy)[i], 0, 1e-10);
        EXPECT_NEAR(frame.span(kAtom_fz)[i], 0, 1e-10);
    }
}
} // namespace

TEST(FixWallLJ93, LaunchUsesInitialPlanesForEvaluate)
{
    cpu::Context ctx;
    auto frame = slab();
    frame.meta.get(kEnergy) = 0;
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        std::fill_n(frame.span(key).data(), frame.nlocal(), 0);
    FixWallLJ93 low(0, -1, 2, 0.5, 1, 2.5, 2.2, 0, 4);
    FixWallLJ93 high(0, 1, 10, 0.75, 1, 2.5, 9.8, 0, 4);
    low.launch({ctx, frame, slot_of(evaluate::Phase::evaluate), 0, true, false});
    high.launch({ctx, frame, slot_of(evaluate::Phase::evaluate), 0, true, false});
    check_sample(frame, low, high, initial);
}

TEST(FixWallLJ93, LaunchContinuesRampAcrossSplitRunsAndRestartsOnFreshFrame)
{
    constexpr WallSample mid{-0.9716247551290793,
                             -0.12910835412814065,
                             -1.1898108206611393,
                             {2.949994380257719, 8.800008014791045, 4.4999998337801355, 6},
                             {-0.001796149226817966, 0.00425749192253784, -0.00012822653951432815, 0},
                             {0.17422496126198617, 1.1898108206611393, -0.04511660713384553, 0}};
    constexpr WallSample end{-0.8764390399469921,
                             -5.8609522204325595,
                             -1.3499999669215172,
                             {2.94999559769235, 8.800034998371926, 4.499998944140438, 6},
                             {0.008145050931419831, 0.009394487663945234, -0.0003249338316245161, 0},
                             {5.914409350181284, 1.3499999669215172, -0.05345712974872455, 0}};
    FixWallLJ93 low(0, -1, 2, 0.5, 1, 2.5, 2.2, 0, 4);
    FixWallLJ93 high(0, 1, 10, 0.75, 1, 2.5, 9.8, 0, 4);
    cpu::md::MD sim;
    configure_slab(sim, low, high);
    auto frame = slab();
    sim.run(frame, 0);
    check_sample(frame, low, high, initial);
    sim.run(frame, 2);
    check_sample(frame, low, high, mid);
    sim.run(frame, 2);
    check_sample(frame, low, high, end);

    auto fresh = slab();
    sim.run(fresh, 0);
    check_sample(fresh, low, high, initial);
    sim.run(fresh, 4);
    check_sample(fresh, low, high, end);
}

TEST(FixWallLJ93, LaunchKeepsFixedAndStationaryRampFacesAtInitialPlanes)
{
    constexpr WallSample fixed{-0.8121387693458557,
                               0.839421856171783,
                               -0.9397867611601244,
                               {2.949973136472907, 8.800030071223134, 4.5, 6},
                               {-0.0067157691337451164, 0.007517914294690193, 0, 0},
                               {-0.839421856171783, 0.9397867611601244, 0, 0}};
    for (bool ramp : {false, true})
    {
        SCOPED_TRACE(ramp);
        FixWallLJ93 low = ramp ? FixWallLJ93(0, -1, 2, 0.5, 1, 2.5, 2, 0, 4) : FixWallLJ93(0, -1, 2, 0.5, 1, 2.5);
        FixWallLJ93 high = ramp ? FixWallLJ93(0, 1, 10, 0.75, 1, 2.5, 10, 0, 4) : FixWallLJ93(0, 1, 10, 0.75, 1, 2.5);
        cpu::md::MD sim;
        configure_slab(sim, low, high);
        auto frame = slab();
        sim.run(frame, 0);
        check_sample(frame, low, high, initial);
        sim.run(frame, 4);
        check_sample(frame, low, high, fixed);
    }
}
