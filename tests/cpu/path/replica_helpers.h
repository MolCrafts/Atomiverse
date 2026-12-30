#pragma once

#include <array>
#include <cmath>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/frame/frame.h"

namespace atv_test::replica
{
using namespace ATV;

struct Slot
{
    double coefficient; // U = c (r - 2)^2
    double sqrt_temperature;
};
using Ladder = std::array<Slot, 4>;

// Compose the slot-to-walker permutation with (01)(23), (12), ... in order.
inline const std::vector<int> walkers[] = {{0, 1, 2, 3}, {1, 0, 3, 2}, {1, 3, 0, 2}, {3, 1, 2, 0}, {3, 2, 1, 0}};
inline constexpr std::array position{kAtom_x, kAtom_y, kAtom_z};
inline constexpr std::array velocity{kAtom_vx, kAtom_vy, kAtom_vz};
inline constexpr std::array force{kAtom_fx, kAtom_fy, kAtom_fz};

inline cpu::Frame dimer(std::array<double, 3> delta = {1, 2, 2})
{
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(20.);
    frame.span(kAtom_tag)[0] = 73;
    frame.span(kAtom_tag)[1] = 11;
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_type)[i] = 0;
        for (int axis = 0; axis < 3; ++axis)
            frame.span(position[axis])[i] = 4 + i * delta[axis];
    }
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, 2);
    frame.add_bond(73, 11, 0);
    frame.build_special_list();
    return frame;
}

inline void pin(double actual, double expected)
{
    EXPECT_NEAR(actual, expected, expected == 0 ? 1e-10 : 1e-8 * std::abs(expected));
}

// At r = 3 and dt = 1e-20 all proposals have unit probability. Removing
// centre-of-mass motion leaves three degrees of freedom, K = 3 T / 2.
template <class Driver>
void check_frozen(Driver& driver, const Ladder& ladder, std::array<double, 3> delta)
{
    auto frame = dimer(delta);
    EXPECT_EQ(driver.assignment(), walkers[0]);
    constexpr int attempts[] = {2, 3, 5, 6};
    double previous[4][2][3]{};
    for (int round = 0; round < 4; ++round)
    {
        SCOPED_TRACE(round);
        driver.run(frame, 1);
        EXPECT_EQ(driver.assignment(), walkers[round + 1]);
        EXPECT_EQ(driver.exchange_attempts(), attempts[round]);
        EXPECT_EQ(driver.exchange_accepts(), attempts[round]);
        for (int slot = 0; slot < 4; ++slot)
        {
            SCOPED_TRACE(slot);
            const int walker = walkers[round + 1][slot];
            const auto state = driver.replica(slot);
            EXPECT_EQ(state.span(kAtom_tag)[0], 73);
            EXPECT_EQ(state.span(kAtom_tag)[1], 11);
            const auto [c, scale] = ladder[slot];
            const double kinetic = 1.5 * scale * scale;
            pin(state.meta.get(kEnergy), c);
            pin(state.meta.get(kKinetic), kinetic);
            pin(state.meta.get(kThermostatEnergy), 0);
            pin(state.meta.get(kConserved), c + kinetic);
            double measured = 0;
            for (int axis = 0; axis < 3; ++axis)
            {
                const auto v = state.span(velocity[axis]);
                pin(v[0] + v[1], 0);
                for (int i = 0; i < 2; ++i)
                {
                    pin(state.span(force[axis])[i], (i == 0 ? 2 : -2) * c * delta[axis] / 3);
                    measured += 0.5 * v[i] * v[i];
                    if (round > 0)
                        pin(v[i], previous[walker][i][axis] * scale);
                    previous[walker][i][axis] = v[i] / scale;
                }
            }
            pin(measured, kinetic);
        }
    }
}

inline double distance(const cpu::Frame& frame)
{
    double squared = 0;
    for (auto key : position)
    {
        const double d = frame.span(key)[1] - frame.span(key)[0];
        squared += d * d;
    }
    return std::sqrt(squared);
}

// With dt/tau = 1e-23, exp(-dt/tau) rounds to one. Both Verlet kicks
// use the donor spring. Only the snapshot force and virial use the new slot.
template <class Driver>
void check_verlet(Driver& driver, const Ladder& ladder)
{
    auto frame = dimer();
    constexpr double dt = 0.001;
    std::array previous{frame, frame, frame, frame};
    std::array donor{0, 1, 2, 3};
    for (int round = 1; round <= 4; ++round)
    {
        SCOPED_TRACE(round);
        driver.run(frame, 1);
        EXPECT_EQ(driver.assignment(), walkers[round]);
        for (int slot = 0; slot < 4; ++slot)
        {
            SCOPED_TRACE(slot);
            const int walker = walkers[round][slot];
            const auto& start = previous[walker];
            const auto [old_c, old_scale] = ladder[donor[walker]];
            const auto [c, scale] = ladder[slot];
            const auto state = driver.replica(slot);
            const double r = distance(state);
            const double r0 = distance(start);
            const double energy = c * (r - 2) * (r - 2);
            double kinetic = 0;
            double d[3]{};
            double f[3]{};
            for (int axis = 0; axis < 3; ++axis)
            {
                const auto x0 = start.span(position[axis]);
                const auto x = state.span(position[axis]);
                d[axis] = x[1] - x[0];
                f[axis] = 2 * c * (r - 2) * d[axis] / r;
                for (int i = 0; i < 2; ++i)
                {
                    const double sign = i == 0 ? 1 : -1;
                    const double half_kick = sign * dt * old_c;
                    if (round > 1)
                    {
                        const double kick = half_kick * (r0 - 2) * (x0[1] - x0[0]) / r0;
                        pin(x[i], x0[i] + dt * (start.span(velocity[axis])[i] + kick));
                    }
                    const double v = state.span(velocity[axis])[i];
                    pin(v, ((x[i] - x0[i]) / dt + half_kick * (r - 2) * d[axis] / r) * scale / old_scale);
                    pin(state.span(force[axis])[i], sign * f[axis]);
                    kinetic += 0.5 * v * v;
                }
            }
            constexpr int voigt[][2] = {{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}};
            int component = 0;
            for (const auto& [a, b] : voigt)
            {
                const auto va = state.span(velocity[a]);
                const auto vb = state.span(velocity[b]);
                pin(state.meta.get(kStress)[component], -d[a] * f[b]);
                pin(state.meta.get(kStressKinetic)[component], va[0] * vb[0] + va[1] * vb[1]);
                ++component;
            }
            pin(state.meta.get(kEnergy), energy);
            pin(state.meta.get(kKinetic), kinetic);
            pin(state.meta.get(kThermostatEnergy), 0);
            pin(state.meta.get(kConserved), energy + kinetic);
            previous[walker] = state;
            donor[walker] = slot;
        }
    }
}

template <class Driver>
void check_continuation(Driver& split, Driver& whole)
{
    auto frame = dimer();
    auto replay = frame;
    split.run(frame, 1);
    auto copy = split.replica(2);
    copy.span(kAtom_vx)[0] = 42;
    copy.meta.get(kEnergy) = 42;
    split.run(frame, 2);
    split.run(frame, 1);
    whole.run(replay, 4);
    EXPECT_EQ(split.assignment(), whole.assignment());
    EXPECT_EQ(split.exchange_attempts(), whole.exchange_attempts());
    EXPECT_EQ(split.exchange_accepts(), whole.exchange_accepts());
    for (int slot = 0; slot < 4; ++slot)
    {
        SCOPED_TRACE(slot);
        const auto a = split.replica(slot);
        const auto b = whole.replica(slot);
        for (int axis = 0; axis < 3; ++axis)
        {
            for (int i = 0; i < 2; ++i)
            {
                EXPECT_EQ(a.span(position[axis])[i], b.span(position[axis])[i]);
                EXPECT_EQ(a.span(velocity[axis])[i], b.span(velocity[axis])[i]);
                EXPECT_EQ(a.span(force[axis])[i], b.span(force[axis])[i]);
            }
        }
        for (auto key : {kEnergy, kKinetic, kThermostatEnergy, kConserved})
            EXPECT_EQ(a.meta.get(key), b.meta.get(key));
        EXPECT_EQ(a.meta.get(kStress), b.meta.get(kStress));
        EXPECT_EQ(a.meta.get(kStressKinetic), b.meta.get(kStressKinetic));
    }
}
} // namespace atv_test::replica
