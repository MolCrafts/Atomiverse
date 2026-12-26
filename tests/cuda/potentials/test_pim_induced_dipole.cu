#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/potentials/pim_induced_dipole.h"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pim_induced_dipole.cuh"
#include "cuda/precision_helpers.h"
#include <gtest/gtest.h>

namespace {
using namespace ATV;
void populate(cpu::Frame& f) {
    f.box = cpu::Box::cubic(16);
    for (int i = 0; i < 3; ++i) {
        f.span(kAtom_tag)[i] = 3 - i;
        f.span(kAtom_mass)[i] = 12;
        f.span(kAtom_type)[i] = i;
        f.span(kAtom_charge)[i] = i ? 0.25 : -0.5;
        f.span(kAtom_x)[i] = i == 2 ? 15 : 1 + 2 * i;
        f.span(kAtom_y)[i] = 2 + 0.75 * i;
        f.span(kAtom_z)[i] = 4 - 0.5 * i;
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, 3);
    f.add_bond(3, 2, 0);
}

TEST(PimInducedDipole, BuildRejectsInvalidDamping) {
    ATV::cuda::PimInducedDipole device(6, {1, 1.5});
    device.tt_b = NAN;
    ATV::cuda::Evaluate eval;
    eval.set_neighbor(ATV::cuda::NeighborList{6, 0.5});
    eval.set_evaluator_ref(device);
    eval.build();
    cpu::Frame frame(3);
    populate(frame);
    EXPECT_THROW(eval.run(frame), std::invalid_argument);
}

TEST(PimInducedDipole, LaunchMatchesCpu) {
    for (double b : {0., 1.5}) {
        cpu::PimInducedDipole host(6, {1, 1.5});
        ATV::cuda::PimInducedDipole device(6, {1, 1.5});
        host.tt_b = device.tt_b = b;
        host.mu_guess.assign(9, 0.125);
        device.mu_guess = host.mu_guess;
        cpu::Evaluate cpu_eval;
        ATV::cuda::Evaluate gpu_eval;
        cpu_eval.set_units("real");
        gpu_eval.set_units("real");
        gpu_eval.set_neighbor(ATV::cuda::NeighborList{6, 0.5});
        cpu_eval.set_evaluator_ref(host);
        gpu_eval.set_evaluator_ref(device);
        cpu_eval.build();
        gpu_eval.build();
        cpu::Frame a(3), g(3);
        populate(a);
        populate(g);
        cpu_eval.run(a);
        gpu_eval.run(g);
        auto check = [](double x, double y) {
            EXPECT_NEAR(
                x, y,
                std::abs(x)
                    * atv_test::tolerance<ATV::cuda::force_t>(1e-9, 128));
        };
        ASSERT_TRUE(device.last_pol_converged());
        EXPECT_EQ(host.last_pol_iters(), device.last_pol_iters());
        EXPECT_TRUE(device.mu_guess.empty());
        check(host.last_pol_energy(), device.last_pol_energy());
        check(a.meta.get(kEnergy), g.meta.get(kEnergy));
        check(a.meta.get(kEnergyPair), g.meta.get(kEnergyPair));
        for (int d = 0; d < 6; ++d)
            check(a.meta.get(kStress)[d], g.meta.get(kStress)[d]);
        ASSERT_EQ(device.last_mu().size(), 9u);
        ASSERT_EQ(device.dipole_tags().size(), 3u);
        for (int i = 0; i < 3; ++i) {
            const int j = 3 - a.span(kAtom_tag)[i];
            ASSERT_EQ(device.dipole_tags()[j], a.span(kAtom_tag)[i]);
            for (int c = 0; c < 3; ++c)
                check(host.last_mu()[3 * i + c], device.last_mu()[3 * j + c]);
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                check(a.span(key)[i], g.span(key)[j]);
        }
    }
}

TEST(PimInducedDipole, LaunchStopsAtFirstStrictlyConvergedUpdate) {
    for (double tol : {0.25, 0.26}) {
        ATV::cuda::PimInducedDipole device(6, {0, 1}, 0, tol, 1000000000);
        ATV::cuda::Evaluate eval;
        eval.set_neighbor(ATV::cuda::NeighborList{6, 0.5});
        eval.set_evaluator_ref(device);
        eval.build();
        cpu::Frame frame(2);
        frame.box = cpu::Box::cubic(16);
        for (int i = 0; i < 2; ++i) {
            frame.span(kAtom_tag)[i] = frame.span(kAtom_type)[i] = i + 1;
            frame.span(kAtom_mass)[i] = 1;
            frame.span(kAtom_charge)[i] = i ? -1 : 1;
            frame.span(kAtom_x)[i] = 1 + 2 * i;
            frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 1;
        }
        eval.run(frame);
        EXPECT_EQ(device.last_pol_iters(), tol == 0.25 ? 2 : 1);
        EXPECT_DOUBLE_EQ(device.last_mu().at(0), 0.25);
    }
}

TEST(PimInducedDipole, OnRetrieveReportsNonfiniteSeed) {
    ATV::cuda::PimInducedDipole device(6, {1, 1.5});
    device.mu_guess.assign(9, NAN);
    ATV::cuda::Evaluate eval;
    eval.set_neighbor(ATV::cuda::NeighborList{6, 0.5});
    eval.set_evaluator_ref(device);
    eval.build();
    cpu::Frame frame(3);
    populate(frame);
    EXPECT_THROW(eval.run(frame), std::runtime_error);
    EXPECT_FALSE(device.last_pol_converged());
    EXPECT_EQ(device.last_pol_iters(), 1);
    EXPECT_TRUE(device.last_mu().empty());
}

TEST(PimInducedDipole, OnRetrieveReportsExhaustion) {
    ATV::cuda::PimInducedDipole device(6, {1, 1.5}, 0.39, 1e-12, 1);
    ATV::cuda::Evaluate eval;
    eval.set_units("real");
    eval.set_neighbor(ATV::cuda::NeighborList{6, 0.5});
    eval.set_evaluator_ref(device);
    eval.build();
    cpu::Frame frame(3);
    populate(frame);
    EXPECT_THROW(eval.run(frame), std::runtime_error);
    EXPECT_FALSE(device.last_pol_converged());
    EXPECT_EQ(device.last_pol_iters(), 1);
    EXPECT_TRUE(device.last_mu().empty());
}
} // namespace
