/// @file tests/cpu/path/test_hremd.cpp
/// @brief Unit tests of `cpu::path::HRemd` (cpu/path/hremd.h): the `run()`
///        thermostat guard and the exchange bookkeeping of a short run on two
///        soft Lennard-Jones atoms.
#include <gtest/gtest.h>

#include <stdexcept>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/bias/distance_cv.h"
#include "atomiverse/cpu/bias/harmonic_bias.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/path/hremd.h"
#include "atomiverse/cpu/potentials/pair_lj_soft.h"

using namespace ATV;

namespace {

/// Argon-ish simple-cubic block, dense enough that the pair energy is real.
cpu::Frame lj_block(int side, double spacing) {
    const int n = side * side * side;
    cpu::Frame f(n);
    int row = 0;
    for (int i = 0; i < side; ++i)
        for (int j = 0; j < side; ++j)
            for (int k = 0; k < side; ++k) {
                f.span(kAtom_x)[row] = (i + 0.5) * spacing;
                f.span(kAtom_y)[row] = (j + 0.5) * spacing;
                f.span(kAtom_z)[row] = (k + 0.5) * spacing;
                f.span(kAtom_mass)[row] = 39.948;
                f.span(kAtom_type)[row] = 0;
                f.span(kAtom_tag)[row] = row + 1;
                ++row;
            }
    f.box = cpu::Box::cubic(side * spacing);
    f.rebuild_tag_index(0, n);
    return f;
}

void build_lj_soft(cpu::md::MD& md, double lambda, void*) {
    cpu::PairLJSoft soft(0.0104, 3.4, 8.5);
    soft.lambda = lambda;
    md.set_evaluator(std::move(soft));
    md.set_neighbor(cpu::md::NeighborList<>{8.5, 0.3});
}

double energy_lj_soft(const cpu::Frame& frame, double lambda, void*) {
    cpu::Frame copy = frame;
    cpu::Evaluate eval;
    cpu::PairLJSoft soft(0.0104, 3.4, 8.5);
    soft.lambda = lambda;
    eval.set_evaluator(std::move(soft));
    eval.set_neighbor(cpu::md::NeighborList<>{8.5, 0.3});
    eval.build();
    eval.run(copy);
    return copy.meta.get(kEnergy);
}

} // namespace

TEST(HRemd, RunAttemptsExchangesEachRound) {
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_y)[0] = 0;
    f.span(kAtom_z)[0] = 0;
    f.span(kAtom_x)[1] = 4.0;
    f.span(kAtom_y)[1] = 0;
    f.span(kAtom_z)[1] = 0;
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_mass)[i] = 39.948;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_tag)[i] = i + 1;
    }
    f.box = cpu::Box::cubic(30.0);

    cpu::path::HRemd h({0.0, 1.0}, /*T=*/300.0, /*dt=*/1.0, /*steps=*/5,
                       /*seed=*/3);
    h.set_program_builder(&build_lj_soft, nullptr);
    h.set_energy_fn(&energy_lj_soft, nullptr);
    h.run(f, 4);
    EXPECT_GE(h.exchange_attempts(), 2);
    EXPECT_EQ(f.nlocal(), 2);
}

TEST(HRemd, RunRejectsNonPositiveThermostatTau) {
    auto make = [](double tau) {
        cpu::path::HRemd h({0.0, 1.0}, /*T=*/300.0, /*dt=*/1.0, /*steps=*/5,
                           /*seed=*/3);
        h.thermostat_tau = tau;
        return h;
    };
    EXPECT_NO_THROW(make(50.0));
    cpu::Frame f = lj_block(2, 3.0);
    cpu::path::HRemd bad = make(0.0);
    bad.set_program_builder(&build_lj_soft, nullptr);
    bad.set_energy_fn(&energy_lj_soft, nullptr);
    EXPECT_THROW(bad.run(f, 1), std::invalid_argument);
}

namespace {
void spring(cpu::md::MD& md, double k, void*) {
    md.set_evaluator(cpu::bias::HarmonicBias{
        std::make_unique<cpu::bias::DistanceCV>(73, 11), k, 4.0});
}

double spring_energy(const cpu::Frame& f, double k, void* = nullptr) {
    cpu::bias::DistanceCV distance(73, 11);
    distance.build(f);
    const double d = distance.evaluate(f, nullptr) - 4.0;
    return 0.5 * k * d * d;
}

cpu::Frame spring_pair() {
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(30);
    f.span(kAtom_tag)[0] = 73;
    f.span(kAtom_tag)[1] = 11;
    f.span(kAtom_x)[0] = 29;
    f.span(kAtom_x)[1] = 3.6;
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_mass)[i] = 39.948;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 0;
    }
    f.rebuild_tag_index(0, 2);
    return f;
}
} // namespace

TEST(HRemd, RunUsesReceivingSpringAndCallerOrder) {
    for (double k : {1., 4.}) {
        auto a = spring_pair(), b = spring_pair();
        for (auto* f : {&a, &b}) {
            cpu::path::HRemd h({k, 4. / k}, 300, 1.e-7, 1, 11);
            h.units = units::from_style("metal");
            h.thermostat_tau = 0.1;
            h.set_program_builder(spring);
            h.set_energy_fn(spring_energy);
            h.run(*f, 1);
            ASSERT_EQ(h.exchange_accepts(), 1);
            EXPECT_NEAR(f->meta.get(kEnergy), spring_energy(*f, k), 1.e-12);
            if (f == &b)
                std::swap(f->span(kAtom_tag)[0], f->span(kAtom_tag)[1]);
            h.run(*f, 1);
            EXPECT_NEAR(f->meta.get(kEnergy), spring_energy(*f, k), 1.e-12);
        }
        for (auto col : {kAtom_x, kAtom_y, kAtom_z})
            EXPECT_DOUBLE_EQ(a.span(col)[0], b.span(col)[1]);
    }
}

TEST(HRemd, RunRejectsIncompatibleOutputTags) {
    auto f = spring_pair();
    cpu::path::HRemd h({1, 4}, 300, 0.001, 1, 11);
    h.units = units::from_style("metal");
    h.thermostat_tau = 0.1;
    h.set_program_builder(spring);
    h.set_energy_fn(spring_energy);
    h.run(f, 1);
    f.span(kAtom_tag)[1] = 31;
    EXPECT_THROW(h.run(f, 1), std::invalid_argument);
}

TEST(HRemd, RunKeepsOriginalEnergyOnRejection) {
    auto f = spring_pair();
    cpu::path::HRemd h({1, 4}, 300, 0.001, 20, 11);
    h.units = units::from_style("metal");
    h.thermostat_tau = 0.1;
    h.set_program_builder(spring);
    h.set_energy_fn(spring_energy);
    h.run(f, 1);
    ASSERT_EQ(h.exchange_attempts(), 1);
    ASSERT_EQ(h.exchange_accepts(), 0);
    EXPECT_NEAR(f.meta.get(kEnergy), spring_energy(f, 1), 1.e-12);
}
