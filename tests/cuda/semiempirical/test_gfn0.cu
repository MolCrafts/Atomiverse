/// @file tests/cuda/semiempirical/test_gfn0.cu
/// @brief GFN0 launch compared with the CPU Hamiltonian at identical coordinates.
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"
#include "atomiverse/cuda/driver/backend.cuh"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/evaluate/single_point.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/semiempirical/gfn0.cuh"
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "cuda/open_space_helpers.h"

#include <algorithm>
#include <atomiverse/cuda/device/compat/thrust/device_vector.h>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <utility>

namespace
{
using namespace ATV;
namespace qm = atv_test::semiempirical;
namespace gpu = ATV::cuda;

void compare_launch(cpu::Frame& frame, int charge, bool request)
{
    // Quantize the input once in single mode so both methods see the
    // same geometry. Mixed mode reconstructs positions from two floats.
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            frame.span(key)[i] = static_cast<gpu::mixed_t>(frame.span(key)[i]);
        frame.span(kAtom_charge)[i] = 99;
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            frame.span(key)[i] = 42;
    }
    cpu::Frame reference(frame);
    cpu::semiempirical::GFN0 host(charge);
    cpu::Evaluate cpu_eval;
    cpu_eval.set_units("metal");
    cpu::NeighborList<> list(22., 0.3);
    list.forbid_row_reordering();
    cpu_eval.set_neighbor(std::move(list));
    cpu_eval.set_evaluator_ref(host);
    cpu_eval.build();
    cpu_eval.run(reference);

    gpu::semiempirical::GFN0 device(charge);
    gpu::Evaluate gpu_eval(request, false);
    gpu_eval.set_units("metal");
    gpu_eval.set_neighbor(gpu::NeighborList{22., 0.3});
    gpu_eval.set_evaluator_ref(device);
    gpu_eval.build();
    gpu_eval.run(frame);

    const double energy = reference.meta.get(kEnergy);
    EXPECT_NEAR(frame.meta.get(kEnergy), energy, 1.e-12 + 1.e-9 * std::abs(energy));
    EXPECT_NEAR(device.last_energy(), host.last_energy(), 1.e-12 + 1.e-9 * std::abs(energy));
    // EEQ charges cross the force_t storage boundary. Force accumulators
    // retain double accuracy even in the 64-bit fixed-point modes.
    constexpr double qtol = 1.e-9 + std::numeric_limits<gpu::force_t>::epsilon();
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        SCOPED_TRACE(i);
        const double q = reference.span(kAtom_charge)[i];
        EXPECT_NEAR(frame.span(kAtom_charge)[i], q, 1.e-12 + qtol * std::abs(q));
        if (request)
        {
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            {
                const double force = reference.span(key)[i];
                EXPECT_NEAR(frame.span(key)[i], force, 1.e-12 + 1.e-9 * std::abs(force));
            }
        }
        else
        {
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                EXPECT_EQ(frame.span(key)[i], 42);
        }
    }
}

TEST(GFN0, LaunchMatchesCpuEnergyChargesAndForces)
{
    auto water = qm::make_stretched_water();
    water.span(kAtom_z)[1] = 0.125;
    compare_launch(water, 0, true);
    compare_launch(water, 2, true);
    compare_launch(water, 2, false);

    // HNCO and three distinct waters give 38 AOs, crossing a warp boundary
    // and exercising SRB for unlike C/N/O pairs.
    cpu::Frame cluster(13);
    cluster.box = cpu::Box::cubic(40);
    const int z[] = {1, 7, 6, 8};
    const double mass[] = {1.008, 14.007, 12.011, 15.999};
    const double x[] = {-0.5, 0, 1.2, 2.36};
    const double y[] = {0.875, 0, 0.03, -0.08};
    for (int i = 0; i < 4; ++i)
    {
        cluster.span(kAtom_atomic_number)[i] = z[i];
        cluster.span(kAtom_mass)[i] = mass[i];
        cluster.span(kAtom_x)[i] = x[i];
        cluster.span(kAtom_y)[i] = y[i];
        cluster.span(kAtom_z)[i] = 0;
    }
    for (int i = 4; i < 13; ++i)
    {
        const int m = (i - 4) / 3;
        const int a = (i - 4) % 3;
        cluster.span(kAtom_atomic_number)[i] = water.span(kAtom_atomic_number)[a];
        cluster.span(kAtom_mass)[i] = water.span(kAtom_mass)[a];
        cluster.span(kAtom_x)[i] = 4 * m - 2 + water.span(kAtom_x)[a];
        cluster.span(kAtom_y)[i] = 3.5 + water.span(kAtom_y)[a];
        cluster.span(kAtom_z)[i] = 0.3 * m + (1 + m) * water.span(kAtom_z)[a];
    }
    for (int i = 0; i < 13; ++i)
        cluster.span(kAtom_tag)[i] = i + 1;
    compare_launch(cluster, 0, true);
}

TEST(GFN0, LaunchFollowsFormamideAcrossRebuilds)
{
    // Same off-equilibrium formamide as the xTB 6.8.0 gradient pin in
    // cpu/semiempirical/test_gfn0.cpp. Reuse the list after moving C.
    constexpr int species[] = {6, 8, 7, 1, 1, 1};
    constexpr double xyz[][3] = {{.01, .02, -.03},  {1.23, .03, .02},   {-.65, 1.19, .04},
                                 {-.52, -.93, .05}, {-.10, 2.02, -.12}, {-1.64, 1.17, .11}};
    cpu::Frame frame(6);
    for (int i = 0; i < 6; ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_atomic_number)[i] = species[i];
        frame.span(kAtom_mass)[i] = species[i] == 1 ? 1.008 : 2. * species[i];
        int axis = 0;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            frame.span(key)[i] = static_cast<gpu::mixed_t>(xyz[i][axis++]);
    }
    cpu::semiempirical::GFN0 host;
    gpu::semiempirical::GFN0 device;
    gpu::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(gpu::NeighborList{4., .1});
    eval.set_evaluator_ref(device);
    eval.build();
    for (double x : {.01, .03, -.12})
    {
        frame.span(kAtom_x)[0] = static_cast<gpu::mixed_t>(x);
        cpu::Frame reference(frame);
        host.calc_forces(reference);
        eval.run(frame);
        const auto tolerance = [](double value) { return 1.e-9 * std::max(1., std::abs(value)); };
        EXPECT_NEAR(frame.meta.get(kEnergy), host.last_energy(), tolerance(host.last_energy()));
        ASSERT_EQ(device.last_charges().size(), 6u);
        for (int i = 0; i < 6; ++i)
        {
            const double q = host.last_charges()[i];
            EXPECT_NEAR(device.last_charges()[i], q, tolerance(q));
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            {
                const double force = reference.span(key)[i];
                EXPECT_NEAR(frame.span(key)[i], force, tolerance(force));
            }
        }
    }
}

TEST(GFN0, CalcForcesCoversSeparatedFragmentsBeyondFortyBohr)
{
    // EEQ and dispersion still connect the two waters at 25 Å.
    auto water = qm::make_water();
    cpu::Frame dimer(6);
    for (int i = 0; i < 6; ++i)
    {
        dimer.span(kAtom_tag)[i] = i + 1;
        dimer.span(kAtom_atomic_number)[i] = water.span(kAtom_atomic_number)[i % 3];
        dimer.span(kAtom_mass)[i] = water.span(kAtom_mass)[i % 3];
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            dimer.span(key)[i] = static_cast<gpu::mixed_t>(water.span(key)[i % 3]);
        if (i >= 3)
            dimer.span(kAtom_z)[i] = 25.;
    }
    auto reference = dimer;
    cpu::semiempirical::GFN0 host;
    host.calc_forces(reference);
    gpu::semiempirical::GFN0 device;
    device.calc_energy(dimer);
    EXPECT_NEAR(device.last_energy(), host.last_energy(), 1.e-9 * std::abs(host.last_energy()));
    device.calc_forces(dimer);
    for (int i = 0; i < 6; ++i)
    {
        EXPECT_NEAR(device.last_charges()[i], host.last_charges()[i], 1.e-9);
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            EXPECT_NEAR(dimer.span(key)[i], reference.span(key)[i], 1.e-9);
    }
}

TEST(GFN0, SinglePointSuppliesNeighborsForWholeAndWrappedWater)
{
    // The one-call helper owns its driver. The caller cannot attach a list.
    for (bool wrapped : {false, true})
    {
        SCOPED_TRACE(wrapped);
        auto frame = atv_test::water_across_face(wrapped);
        auto reference = atv_test::water_across_face(false);
        cpu::semiempirical::GFN0 host;
        host.calc_forces(reference);
        gpu::semiempirical::GFN0 device;
        ASSERT_NO_THROW(gpu::single_point(frame, device));
        ASSERT_EQ(device.last_charges().size(), 3u);
        EXPECT_NEAR(frame.meta.get(kEnergy), host.last_energy(), 1.e-9 * std::abs(host.last_energy()));
        for (int i = 0; i < 3; ++i)
        {
            const double q = host.last_charges()[i];
            EXPECT_NEAR(frame.span(kAtom_charge)[i], q, atv_test::tolerance<gpu::force_t>(1.e-9, std::abs(q)));
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            {
                const double force = reference.span(key)[i];
                EXPECT_NEAR(frame.span(key)[i], force, 1.e-9 * std::max(1., std::abs(force)));
            }
        }
    }
}

TEST(GFN0, BuildRequiresNeighborList)
{
    gpu::Evaluate eval;
    eval.set_units("metal");
    eval.set_evaluator(gpu::semiempirical::GFN0{});
    qm::expect_throw_has<std::runtime_error>([&] { eval.build(); }, {"neighbor list"});
}

TEST(GFN0, LaunchRejectsIncompleteCoverageEvenWithinSkin)
{
    auto frame = qm::make_h2(0.75);
    gpu::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(gpu::NeighborList{1., 0.5});
    eval.set_evaluator(gpu::semiempirical::GFN0{});
    eval.build();
    eval.run(frame);
    for (double distance : {1.15, 2.})
    {
        frame.span(kAtom_x)[1] = distance;
        qm::expect_throw_has<std::runtime_error>([&] { eval.run(frame); }, {"NeighborList"});
        frame.span(kAtom_x)[1] = .75;
        eval.run(frame);
    }
}

TEST(GFN0, LaunchRejectsExcludedPartnersInsideCutoff)
{
    auto molecule = qm::make_h2();
    gpu::Backend backend;
    backend.init();
    backend.materialize(molecule);
    auto& runtime = backend.context();
    runtime.units = units::from_style("metal");
    auto& frame = backend.frame();
    // Even with ample geometric reach, removing the bond from the
    // registered interaction masks would leave both EEQ solves incomplete.
    const int exclusions[] = {0, 1, 2, 1, 0};
    thrust::device_vector<int> csr(exclusions, exclusions + 5);
    runtime.md.excl_offsets = csr.data().get();
    runtime.md.excl_partners = csr.data().get() + 3;
    runtime.md.s_excl = 0;
    gpu::NeighborList list{22., .3};
    gpu::semiempirical::GFN0 method;
    list.build({runtime, frame});
    method.build({runtime, frame});
    gpu::LaunchContext ctx{runtime, frame, 0, 0};
    list.launch(ctx);
    EXPECT_TRUE(runtime.md.exclusions_baked);
    method.launch(ctx);
    backend.sync();
    qm::expect_throw_has<std::runtime_error>([&] { method.on_retrieve({runtime, frame}); }, {"NeighborList"});
    EXPECT_TRUE(method.last_charges().empty());
    method.destroy({runtime, frame});
    list.destroy({runtime, frame});
    backend.shutdown();
}

TEST(GFN0, LaunchCapturesFullAndPartialTilesForLargeMolecule)
{
    // 65 waters have 520 orbitals, above the small batched solver range.
    auto water = qm::make_water();
    cpu::Frame cluster(65 * 3);
    cluster.box = cpu::Box::cubic(80.);
    for (int i = 0; i < cluster.nlocal(); ++i)
    {
        const int w = i / 3;
        const int layer = w / 16;
        cluster.span(kAtom_tag)[i] = i + 1;
        cluster.span(kAtom_atomic_number)[i] = water.span(kAtom_atomic_number)[i % 3];
        cluster.span(kAtom_mass)[i] = water.span(kAtom_mass)[i % 3];
        cluster.span(kAtom_x)[i] = 4 * (w % 4) + (i % 3 == 1 ? 1. : 0.);
        cluster.span(kAtom_y)[i] = 4 * (w / 4 % 4) + (i % 3 == 2 ? 1. : 0.);
        cluster.span(kAtom_z)[i] = 4 * layer;
    }
    auto reference = cluster;
    cpu::semiempirical::GFN0 host;
    host.calc_forces(reference);
    gpu::Backend backend;
    backend.init();
    backend.materialize(cluster);
    auto& runtime = backend.context();
    runtime.units = units::from_style("metal");
    auto& frame = backend.frame();
    gpu::NeighborList list{26., .3};
    gpu::semiempirical::GFN0 method;
    list.build({runtime, frame});
    method.build({runtime, frame});
    gpu::LaunchContext ctx{runtime, frame, slot_of(evaluate::Phase::evaluate), 0};
    list.launch(ctx);
    auto* stream = static_cast<cudaStream_t>(runtime.stream);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    method.launch(ctx);
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    backend.sync();
    method.on_retrieve({runtime, frame});
    EXPECT_NEAR(method.last_energy(), host.last_energy(), 1.e-9 * std::abs(host.last_energy()));
    ASSERT_EQ(method.last_charges().size(), host.last_charges().size());
    for (int i = 0; i < cluster.nlocal(); ++i)
        EXPECT_NEAR(method.last_charges()[i], host.last_charges()[i], 1.e-9);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    method.destroy({runtime, frame});
    list.destroy({runtime, frame});
    backend.shutdown();
}

TEST(GFN0, OnRetrieveReportsCoincidentAtoms)
{
    auto frame = qm::make_h2(0);
    gpu::Evaluate evaluator;
    evaluator.set_units("metal");
    evaluator.set_neighbor(gpu::NeighborList{22., 0.3});
    evaluator.set_evaluator(gpu::semiempirical::GFN0{});
    evaluator.build();
    qm::expect_throw_has<std::runtime_error>([&] { evaluator.run(frame); }, {"invalid geometry"});
}

TEST(GFN0, BuildRejectsOddElectronCount)
{
    auto frame = qm::make_stretched_water();
    gpu::Evaluate evaluator;
    evaluator.set_units("metal");
    evaluator.set_neighbor(gpu::NeighborList{22., 0.3});
    evaluator.set_evaluator(gpu::semiempirical::GFN0{1});
    evaluator.build();
    qm::expect_throw_has<std::invalid_argument>([&] { evaluator.run(frame); }, {"occupation"});
}

TEST(GFN0, BuildRejectsUnsupportedElement)
{
    auto frame = qm::make_fluorine_atom();
    gpu::semiempirical::GFN0 device;
    gpu::Evaluate evaluator;
    evaluator.set_units("metal");
    evaluator.set_neighbor(gpu::NeighborList{22., 0.3});
    evaluator.set_evaluator_ref(device);
    evaluator.build();
    qm::expect_throw_has<std::runtime_error>([&] { evaluator.run(frame); }, {"unsupported"});
}

TEST(GFN0, LaunchKeepsAMoleculeAcrossTheCellFaceWhole)
{
    atv_test::check_molecule_across_face([](ATV::cuda::Evaluate& eval) {
        eval.set_neighbor(gpu::NeighborList{22., 0.3});
        eval.set_evaluator(ATV::cuda::semiempirical::GFN0{});
    });
}

} // namespace
