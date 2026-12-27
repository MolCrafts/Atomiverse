/// @file tests/cuda/semiempirical/test_gfn0.cu
/// @brief GFN0 launch compared with the CPU Hamiltonian at identical coordinates.
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/semiempirical/gfn0.cuh"
#include "cpu/semiempirical/qm_molecule_helpers.h"

#include <cmath>
#include <gtest/gtest.h>
#include <limits>

namespace {
using namespace ATV;
namespace qm = atv_test::semiempirical;

void compare_launch(cpu::Frame& frame, int charge, bool method, bool request) {
    const bool forces = method && request;
    // Quantize the input once in single mode so both methods see the
    // same geometry. Mixed mode reconstructs positions from two floats.
    for (int i = 0; i < frame.nlocal(); ++i) {
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            frame.span(key)[i] = static_cast<cuda::mixed_t>(frame.span(key)[i]);
        frame.span(kAtom_charge)[i] = 99;
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            frame.span(key)[i] = 42;
    }
    cpu::Frame reference(frame);
    cpu::semiempirical::GFN0 host(charge);
    host.with_forces = forces;
    cpu::Evaluate cpu_eval;
    cpu_eval.set_units("metal");
    cpu_eval.set_evaluator_ref(host);
    cpu_eval.build();
    cpu_eval.run(reference);

    cuda::semiempirical::GFN0 device(charge);
    device.with_forces = method;
    cuda::Evaluate gpu_eval(request, false);
    gpu_eval.set_units("metal");
    gpu_eval.set_evaluator_ref(device);
    gpu_eval.build();
    gpu_eval.run(frame);

    const double energy = reference.meta.get(kEnergy);
    EXPECT_NEAR(frame.meta.get(kEnergy), energy,
                1.e-12 + 1.e-9 * std::abs(energy));
    EXPECT_NEAR(device.last_energy(), host.last_energy(),
                1.e-12 + 1.e-9 * std::abs(energy));
    // EEQ charges cross the force_t storage boundary. Force accumulators
    // retain double accuracy even in the 64-bit fixed-point modes.
    constexpr double qtol =
        1.e-9 + std::numeric_limits<cuda::force_t>::epsilon();
    for (int i = 0; i < frame.nlocal(); ++i) {
        SCOPED_TRACE(i);
        const double q = reference.span(kAtom_charge)[i];
        EXPECT_NEAR(frame.span(kAtom_charge)[i], q,
                    1.e-12 + qtol * std::abs(q));
        if (request) {
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz}) {
                const double force = reference.span(key)[i];
                EXPECT_NEAR(frame.span(key)[i], force,
                            1.e-12 + 1.e-9 * std::abs(force));
            }
        } else {
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                EXPECT_EQ(frame.span(key)[i], 42);
        }
    }
}

TEST(GFN0, LaunchMatchesCpuEnergyChargesAndForces) {
    auto water = qm::make_stretched_water();
    water.span(kAtom_z)[1] = 0.125;
    compare_launch(water, 0, true, true);
    compare_launch(water, 2, false, true);
    compare_launch(water, 2, true, false);

    // HNCO and three distinct waters give 38 AOs, crossing a warp boundary
    // and exercising SRB for unlike C/N/O pairs.
    cpu::Frame cluster(13);
    cluster.box = cpu::Box::cubic(40);
    const int z[] = {1, 7, 6, 8};
    const double mass[] = {1.008, 14.007, 12.011, 15.999};
    const double x[] = {-0.5, 0, 1.2, 2.36};
    const double y[] = {0.875, 0, 0.03, -0.08};
    for (int i = 0; i < 4; ++i) {
        cluster.span(kAtom_atomic_number)[i] = z[i];
        cluster.span(kAtom_mass)[i] = mass[i];
        cluster.span(kAtom_x)[i] = x[i];
        cluster.span(kAtom_y)[i] = y[i];
        cluster.span(kAtom_z)[i] = 0;
    }
    for (int i = 4; i < 13; ++i) {
        const int m = (i - 4) / 3, a = (i - 4) % 3;
        cluster.span(kAtom_atomic_number)[i] =
            water.span(kAtom_atomic_number)[a];
        cluster.span(kAtom_mass)[i] = water.span(kAtom_mass)[a];
        cluster.span(kAtom_x)[i] = 4 * m - 2 + water.span(kAtom_x)[a];
        cluster.span(kAtom_y)[i] = 3.5 + water.span(kAtom_y)[a];
        cluster.span(kAtom_z)[i] = 0.3 * m + (1 + m) * water.span(kAtom_z)[a];
    }
    for (int i = 0; i < 13; ++i)
        cluster.span(kAtom_tag)[i] = i + 1;
    compare_launch(cluster, 0, true, true);
    compare_launch(cluster, 0, false, true);

    // Cross the shared-memory solver limit with a nonplanar water cluster.
    cpu::Frame bulk(3 * 40);
    bulk.box = cpu::Box::cubic(60);
    for (int i = 0; i < bulk.nlocal(); ++i) {
        int a = i % 3, k = i / 3;
        bulk.span(kAtom_tag)[i] = i + 1;
        bulk.span(kAtom_atomic_number)[i] = water.span(kAtom_atomic_number)[a];
        bulk.span(kAtom_mass)[i] = water.span(kAtom_mass)[a];
        bulk.span(kAtom_x)[i] = 4 * (k % 4) + water.span(kAtom_x)[a];
        bulk.span(kAtom_y)[i] = 4 * (k / 4 % 5) + water.span(kAtom_y)[a];
        bulk.span(kAtom_z)[i] = 4 * (k / 20) + water.span(kAtom_z)[a];
    }
    compare_launch(bulk, 0, true, true);
    compare_launch(bulk, 0, false, true);
}

TEST(GFN0, OnRetrieveReportsCoincidentAtoms) {
    auto frame = qm::make_h2(0);
    cuda::Evaluate evaluator;
    evaluator.set_units("metal");
    evaluator.set_evaluator(cuda::semiempirical::GFN0{});
    evaluator.build();
    qm::expect_throw_has<std::runtime_error>([&] { evaluator.run(frame); },
                                             {"invalid geometry"});
}

TEST(GFN0, BuildRejectsOddElectronCount) {
    auto frame = qm::make_stretched_water();
    cuda::Evaluate evaluator;
    evaluator.set_units("metal");
    evaluator.set_evaluator(cuda::semiempirical::GFN0{1});
    evaluator.build();
    qm::expect_throw_has<std::invalid_argument>([&] { evaluator.run(frame); },
                                                {"occupation"});
}

TEST(GFN0, BuildRejectsUnsupportedElement) {
    auto frame = qm::make_fluorine_atom();
    cuda::semiempirical::GFN0 device;
    cuda::Evaluate evaluator;
    evaluator.set_units("metal");
    evaluator.set_evaluator_ref(device);
    evaluator.build();
    qm::expect_throw_has<std::runtime_error>([&] { evaluator.run(frame); },
                                             {"unsupported"});
}
} // namespace
