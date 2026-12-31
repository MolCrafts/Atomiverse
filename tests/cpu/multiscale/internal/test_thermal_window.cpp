/// @file tests/cpu/multiscale/internal/test_thermal_window.cpp
/// @brief Four labeled atoms over an insulated two-layer slab.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "atomiverse/cpu/finite_element/brick_mesh.h"
#include "atomiverse/cpu/finite_element/weak_form.h"
#include "atomiverse/cpu/multiscale/internal/thermal_patch.h"
#include "atomiverse/cpu/multiscale/internal/thermal_window.h"
#include "atomiverse/cpu/units/frame.h"

namespace
{
using namespace ATV;
using cpu::multiscale::internal::kAtomThermal;
using cpu::multiscale::internal::ThermalTrace;
using cpu::multiscale::internal::ThermalWindow;
namespace fem = cpu::fem;

constexpr auto field = fem::Conduction::kUnknowns[0];
constexpr double a = 3.61, kappa = .00025, g = .00096, dt = .25;
const auto fs = units::UnitSystem::electronic();
const double kb = fs.boltzmann_constant(), cv = 12 * kb / (a * a * a);
const double speed = std::sqrt(1.5 * kb * 320 / (2 * fs.kinetic_energy(63.546)));
constexpr bool narrow = !std::is_same_v<StorageReal, double>;

cpu::Frame slab(double initial = 300, bool metal = false)
{
    cpu::Frame frame(5);
    units::annotate(frame, metal ? "metal" : "electronic");
    fem::add_brick_mesh(frame, fem::LinearHexahedron{}, {2, 2, 2}, {0, 0, -2 * a}, {4 * a, 4 * a, 0});
    auto& nodes = frame.block("nodes");
    nodes.insert(field.value.key, {.dtype = field.value.dtype});
    nodes.insert(field.load.key, {.dtype = field.load.dtype});
    nodes.insert(field.held.key, {.dtype = field.held.dtype});
    for (int i = 0; i < 27; ++i)
        frame.span(field.value)[i] = initial;
    frame.block("atoms").insert("thermal", {ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    for (int i = 0; i < 5; ++i)
    {
        frame.span(kAtom_tag)[i] = 10 + i;
        frame.span(kAtomThermal)[i] = static_cast<int>(i < 4);
        frame.span(kAtom_mass)[i] = i < 4 ? 63.546 : 10;
        frame.span(kAtom_x)[i] = (i % 2 ? 3 : 1) * a;
        frame.span(kAtom_y)[i] = (i < 2 ? 1 : 3) * a;
        frame.span(kAtom_z)[i] = a;
        frame.span(kAtom_vx)[i] = 0;
        frame.span(kAtom_vy)[i] = 0;
        frame.span(kAtom_vz)[i] = (i == 0 || i == 3 ? speed : -speed) * (metal ? 1000 : 1);
    }
    frame.span(kAtom_vx)[4] = .01;
    frame.span(kAtom_vy)[4] = -.02;
    frame.span(kAtom_vz)[4] = .03;
    return frame;
}

TEST(ThermalWindow, ConstructorRejectsUnresolvedParametersAndUnsupportedInputs)
{
    auto frame = slab();
    for (double bad : {-1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(ThermalWindow(frame, cv, kappa, bad, 0), std::invalid_argument);
        EXPECT_THROW(ThermalWindow(frame, cv, kappa, dt, bad), std::invalid_argument);
    }
    EXPECT_THROW(ThermalWindow(frame, cv, kappa, 0, 0), std::invalid_argument);
    EXPECT_THROW(ThermalWindow(frame, cv, kappa, dt, 0, static_cast<ThermalTrace>(2)), std::invalid_argument);
    EXPECT_THROW(ThermalWindow(frame, cv, kappa, dt / 4, std::numeric_limits<double>::denorm_min()),
                 std::invalid_argument);
    EXPECT_THROW(ThermalWindow(frame, cv, kappa, 2 * dt, std::numeric_limits<double>::max()), std::invalid_argument);
    EXPECT_THROW(ThermalWindow(frame, cv, kappa, dt, std::numeric_limits<double>::denorm_min()), std::invalid_argument);
    if constexpr (!narrow)
    {
        auto tiny = slab(300, true);
        for (int i = 0; i < 4; ++i)
            tiny.span(kAtom_mass)[i] = static_cast<StorageReal>(5e-320);
        // The converted mass rounds to one subnormal unit in the ps clock.
        EXPECT_THROW(ThermalWindow(tiny, cv, 1000 * kappa, dt / 1000, 1000 * g), std::invalid_argument);
    }
    frame.span(kAtom_x)[0] = -1;
    EXPECT_THROW(ThermalWindow(frame, cv, kappa, dt, 0), std::invalid_argument);
    frame = slab();
    units::annotate(frame, "lj");
    EXPECT_THROW(ThermalWindow(frame, cv, kappa, dt, 0), std::invalid_argument);
}

TEST(ThermalWindow, SampleMatchesTwoCapacitiesAndDiffusionInBothClocks)
{
    if constexpr (narrow)
    {
        EXPECT_THROW(ThermalWindow(slab(), cv, kappa, dt, g), std::invalid_argument);
        return;
    }
    for (double start : {300., 400.})
    {
        for (double clock : {1., 1000.})
        {
            auto frame = slab(start, clock == 1000);
            ThermalWindow window(frame, cv, clock * kappa, dt / clock, clock * g);
            const double ca = 1.5 * kb;
            const double cs = 96 * kb;
            const double rate = 1 / ca + 1 / cs;
            double atom = 320;
            double mean = start;
            double linear = 0;
            double alternating = 0;
            for (int step = 1; step <= 8; ++step)
            {
                const auto before = frame;
                const auto out = window.sample(frame, step, dt / clock);
                if (step % 4 != 0)
                {
                    EXPECT_FALSE(out);
                    EXPECT_EQ(frame.span(kAtom_vz)[0], before.span(kAtom_vz)[0]);
                    EXPECT_EQ(frame.span(field.value)[2], before.span(field.value)[2]);
                    EXPECT_EQ(frame.meta.get(kKinetic), before.meta.get(kKinetic));
                    continue;
                }
                ASSERT_TRUE(out);
                const double top = mean + linear + alternating;
                const double q = (top - atom) * -std::expm1(-4 * dt * g * rate) / rate;
                const double rise = -q / cs;
                EXPECT_NEAR(out->heat, q, 1e-12);
                EXPECT_NEAR(out->initial_temperature, atom, 1e-9);
                atom += q / ca;
                EXPECT_NEAR(out->final_temperature, atom, 1e-9);
                EXPECT_GT(out->entropy, 0);
                EXPECT_EQ(out->events, 0U);
                EXPECT_NEAR(frame.span(kAtom_vz)[0], clock * speed * std::sqrt(atom / 320), 1e-12);
                const double alpha = 4 * dt * kappa * a / (12 * kb);
                mean += rise / 4;
                linear = (linear + rise / 2) / (1 + 2 * alpha);
                alternating = (alternating + rise / 4) / (1 + 4 * alpha);
                const std::array layer{mean - linear + alternating, mean - alternating, mean + linear + alternating};
                ASSERT_EQ(out->contact_temperatures.size(), 27U);
                double exchange = out->heat;
                double diffusion = 0;
                for (int i = 0; i < 27; ++i)
                {
                    const double t = frame.span(field.value)[i];
                    const double contact = out->contact_temperatures[i];
                    EXPECT_NEAR(t, layer[i % 3], 1e-9);
                    EXPECT_NEAR(contact, i % 3 == 2 ? top + rise : before.span(field.value)[i], 1e-9);
                    constexpr std::array d{1, 2, 1};
                    const double c = 6 * kb * d[i / 9] * d[(i / 3) % 3] * d[i % 3];
                    exchange += c * (contact - before.span(field.value)[i]);
                    diffusion += c * (t - contact);
                }
                EXPECT_NEAR(exchange, 0, 1e-10);
                EXPECT_NEAR(diffusion, 0, 1e-9);
            }
        }
    }
}

TEST(ThermalWindow, SampleKeepsTheInitialFootprintOrIntegratesAllFourSegments)
{
    for (auto trace : {ThermalTrace::Fixed, ThermalTrace::Moving})
    {
        auto frame = slab();
        for (int i = 0; i < 27; ++i)
        {
            const int layer = i / 9;
            frame.span(fem::kNodePosition[0])[i] = 2 * layer;
            frame.span(fem::kNodePosition[1])[i] = 2 * (i / 3 % 3);
            if (i % 3 == 2)
                frame.span(field.value)[i] = 400;
        }
        for (int i = 0; i < 4; ++i)
        {
            frame.span(kAtom_x)[i] = i % 2 ? 3 : 1;
            frame.span(kAtom_y)[i] = i < 2 ? 1 : 3;
        }
        ThermalWindow window(frame, cv, kappa, dt, 0, trace);
        const auto v = frame.span(kAtom_vz)[0];
        for (int step = 1; step <= 8; ++step)
        {
            if (step == 2)
            {
                for (int i : {0, 2})
                    frame.span(kAtom_x)[i] = 2.5;
            }
            const auto out = window.sample(frame, step, dt);
            EXPECT_EQ(frame.span(kAtom_vz)[0], v);
            if (step % 4 != 0)
            {
                EXPECT_FALSE(out);
                continue;
            }
            ASSERT_TRUE(out);
            EXPECT_EQ(out->heat, 0);
            EXPECT_EQ(out->events, step == 4 ? 2U : 0U);
            EXPECT_LT(frame.span(field.value)[2], 400);
            EXPECT_GT(frame.span(field.value)[0], 300);
            // Two left atoms carry 1/2 of the patch. Their x=0 shape function
            // is 1/2 on segment one, then falls to zero at 2/3 of segment two.
            const double left = trace == ThermalTrace::Fixed ? .25 : (step == 4 ? 1. / 12 : 0.);
            ASSERT_EQ(out->weights.size(), 9U);
            EXPECT_NEAR(out->weights[0] + out->weights[3] + out->weights[6], left, 1e-14);
        }
    }
}

TEST(ThermalWindow, SampleRefreshesKineticObservablesAfterAReorder)
{
    auto frame = slab();
    ThermalWindow window(frame, cv, kappa, dt, narrow ? 0 : g);
    for (int i = 1; i <= 3; ++i)
        EXPECT_FALSE(window.sample(frame, i, dt));
    constexpr std::array<TagInt, 5> order{14, 12, 10, 13, 11};
    ASSERT_TRUE(frame.restore_import_order(order.data(), 5));
    const auto before = frame;
    frame.meta.get(kKinetic) = -123;
    frame.meta.get(kStressKinetic).fill(-100);
    const auto out = window.sample(frame, 4, dt);
    ASSERT_TRUE(out);
    MetaF64x6 stress{};
    for (int i = 0; i < 5; ++i)
    {
        const double m = fs.kinetic_energy(frame.span(kAtom_mass)[i]);
        const double x = frame.span(kAtom_vx)[i];
        const double y = frame.span(kAtom_vy)[i];
        const double z = frame.span(kAtom_vz)[i];
        if (i == 0)
        {
            EXPECT_EQ(x, before.span(kAtom_vx)[0]);
            EXPECT_EQ(y, before.span(kAtom_vy)[0]);
            EXPECT_EQ(z, before.span(kAtom_vz)[0]);
        }
        else
        {
            EXPECT_NEAR(z, before.span(kAtom_vz)[i] * std::sqrt(out->final_temperature / out->initial_temperature),
                        1e-14);
        }
        stress[0] += m * x * x;
        stress[1] += m * y * y;
        stress[2] += m * z * z;
        stress[3] += m * x * y;
        stress[4] += m * x * z;
        stress[5] += m * y * z;
    }
    EXPECT_NEAR(frame.meta.get(kKinetic), .5 * (stress[0] + stress[1] + stress[2]), 1e-13);
    for (int j = 0; j < 6; ++j)
        EXPECT_NEAR(frame.meta.get(kStressKinetic)[j], stress[j], 1e-13);
}

TEST(ThermalWindow, SampleRejectsClockMembershipAndSolidEditsWithoutConsumingAStep)
{
    auto frame = slab();
    ThermalWindow window(frame, cv, kappa, dt, 0);
    for (BigInt step :
         std::array<BigInt, 4>{0, 2, std::numeric_limits<BigInt>::min(), std::numeric_limits<BigInt>::max()})
        EXPECT_THROW((void)window.sample(frame, step, dt), std::invalid_argument);
    EXPECT_THROW((void)window.sample(frame, 1, std::nextafter(dt, 1.)), std::invalid_argument);
    EXPECT_FALSE(window.sample(frame, 1, dt));
    EXPECT_THROW((void)window.sample(frame, 1, dt), std::invalid_argument);
    const auto reject = [&](auto edit) {
        auto changed = frame;
        edit(changed);
        EXPECT_THROW((void)window.sample(changed, 2, dt), std::invalid_argument);
    };
    reject([](auto& f) { units::annotate(f, "metal"); });
    reject([](auto& f) { f.box = cpu::Box(Mat3::cubic(20), {false, false, false}); });
    reject([](auto& f) { f.set_nlocal(4); });
    reject([](auto& f) { f.span(kAtom_tag)[1] = 123; });
    reject([](auto& f) {
        for (int i = 0; i < 4; ++i)
            f.span(kAtom_mass)[i] = 1;
    });
    reject([](auto& f) { f.span(kAtom_x)[0] = -1; });
    reject([](auto& f) { f.span(fem::kNodePosition[0])[0] += .1; });
    reject([](auto& f) {
        for (int i = 0; i < 8; ++i)
            std::swap(f.span(fem::kElementNodes)(0, i), f.span(fem::kElementNodes)(1, i));
    });
    reject([](auto& f) { f.span(field.value)[0] = 299; });
    reject([](auto& f) { f.span(field.load)[2] = 1; });
    reject([](auto& f) { f.span(field.held)[0] = 1; });
    EXPECT_FALSE(window.sample(frame, 2, dt));
}

TEST(ThermalWindow, SampleRejectsMalformedMetadataAndAcceptsTheRestoredFrame)
{
    auto frame = slab();
    ThermalWindow window(frame, cv, kappa, dt, 0);
    for (int step = 1; step <= 3; ++step)
        EXPECT_FALSE(window.sample(frame, step, dt));
    for (int bad = 0; bad < 3; ++bad)
    {
        auto changed = frame;
        changed.meta = {};
        changed.meta.insert(kNLocal, 5);
        changed.meta.insert(kNGhost, 0);
        changed.meta.insert(kNMax, 5);
        if (bad != 0)
            changed.meta.insert(kKinetic, 0.);
        if (bad != 1)
            changed.meta.insert(kStressKinetic, MetaF64x6{});
        if (bad != 2)
        {
            units::annotate(changed, "electronic");
        }
        else
        {
            changed.meta.insert(MetaKey<double>{"units_style", true}, 1.);
        }
        EXPECT_THROW(ThermalWindow(changed, cv, kappa, dt, 0), std::invalid_argument);
        EXPECT_THROW((void)window.sample(changed, 4, dt), std::invalid_argument);
    }
    EXPECT_TRUE(window.sample(frame, 4, dt));
}

TEST(ThermalWindow, SampleRetriesTheLastSegmentAfterFailureWithoutPublishingPartialResults)
{
    auto frame = slab();
    ThermalWindow window(frame, cv, kappa, dt, narrow ? 0 : g);
    for (int step = 1; step <= 3; ++step)
        EXPECT_FALSE(window.sample(frame, step, dt));
    auto reference = window;
    auto clean = frame;
    // The bad spectator is discovered after both thermal solves. The
    // hypothetical crossing must not survive into the corrected trajectory.
    frame.span(kAtom_x)[0] = 2.5 * a;
    frame.span(kAtom_vx)[4] = std::numeric_limits<StorageReal>::infinity();
    const auto before = frame;
    EXPECT_THROW((void)window.sample(frame, 4, dt), std::invalid_argument);
    EXPECT_EQ(frame.meta.get(kKinetic), before.meta.get(kKinetic));
    EXPECT_EQ(frame.meta.get(kStressKinetic), before.meta.get(kStressKinetic));
    for (int i = 0; i < 27; ++i)
        EXPECT_EQ(frame.span(field.value)[i], before.span(field.value)[i]);
    for (const auto& key : {kAtom_vx, kAtom_vy, kAtom_vz})
    {
        for (int i = 0; i < 5; ++i)
            EXPECT_EQ(frame.span(key)[i], before.span(key)[i]);
    }
    frame = clean;
    const auto expected = reference.sample(clean, 4, dt);
    const auto retried = window.sample(frame, 4, dt);
    ASSERT_TRUE(expected);
    ASSERT_TRUE(retried);
    EXPECT_EQ(retried->events, 0U);
    EXPECT_EQ(retried->weights, expected->weights);
    EXPECT_EQ(retried->heat, expected->heat);
    EXPECT_EQ(retried->contact_temperatures, expected->contact_temperatures);
    for (int i = 0; i < 27; ++i)
        EXPECT_EQ(frame.span(field.value)[i], clean.span(field.value)[i]);
}
} // namespace
