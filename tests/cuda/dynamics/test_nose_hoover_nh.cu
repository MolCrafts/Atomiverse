/// @file tests/cuda/dynamics/test_nose_hoover_nh.cu
/// @brief Unit tests of `cuda::md::NoseHooverNH`
///        (cuda/dynamics/nose_hoover_nh.cuh): construction, a launch
///        captured into a CUDA graph without host readback, and one MD step
///        (fixed and ramped targets) against the CPU class.
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>

#include "atomiverse/core/dynamics_math.h"
#include "atomiverse/cpu/dynamics/fix_shake.h"
#include "atomiverse/cpu/dynamics/nose_hoover_nh.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/dynamics/fix_shake.cuh"
#include "atomiverse/cuda/dynamics/nose_hoover_nh.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "cuda/dynamics/mass_check.h"
#include "cuda/dynamics/md_parity_helpers.h"
#include "cuda/dynamics/noise_helpers.h"
#include "cuda/precision_helpers.h"

TEST(NoseHooverNH, ConstructorStoresNameAndTargetTemperature)
{
    ATV::cuda::md::NoseHooverNH npt{300, 100, 0, 1000, 0.5};
    EXPECT_EQ(npt.name(), "nose_hoover_nh");
    EXPECT_DOUBLE_EQ(npt.T_target(), 300);
}

TEST(NoseHooverNH, LaunchIsGraphCapturableWithoutHostReadback)
{
    ATV::cpu::Frame host(2);
    host.box = ATV::cpu::Box::cubic(10);
    host.span(ATV::kAtom_mass)[0] = host.span(ATV::kAtom_mass)[1] = 1;
    auto device = ATV::cpu::to_cuda(host);
    cudaStream_t stream = nullptr;
    ATV_CUDA_CHECK(cudaStreamCreate(&stream));
    ATV::cuda::Context context{};
    context.stream = stream;
    context.md.n_dof_global = ATV::md::degrees_of_freedom(2);
    ATV::cuda::md::NoseHooverNH npt{300, 100, 0, 1000, 0.5};
    npt.build({context, device});
    npt.initialize_forces({context, device, ATV::slot_of(ATV::md::Phase::end_of_step), 0, true});
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaGraph_t graph = nullptr;
    ATV_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    npt.launch({context, device, ATV::slot_of(ATV::md::Phase::initial_integrate), 0});
    ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t executable = nullptr;
    ATV_CUDA_CHECK(cudaGraphInstantiate(&executable, graph, 0));
    ATV_CUDA_CHECK(cudaGraphLaunch(executable, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    ATV::cuda::to_cpu(device, host);
    EXPECT_TRUE(std::isfinite(host.box.volume()));
    npt.destroy({context, device});
    ATV_CUDA_CHECK(cudaGraphExecDestroy(executable));
    ATV_CUDA_CHECK(cudaGraphDestroy(graph));
    ATV::cuda::destroy(device);
    ATV_CUDA_CHECK(cudaStreamDestroy(stream));
}

TEST(NoseHooverNH, LaunchMatchesCpuAfterOneMdStep) { atv_test::dynamics::expect_one_step_matches_cpu("NoseHooverNH"); }

TEST(NoseHooverNH, LaunchWithRampedTargetsMatchesCpuAfterOneMdStep)
{
    atv_test::dynamics::expect_one_step_matches_cpu("NoseHooverNHRamp");
}

TEST(NoseHooverNH, LaunchRemapsInitialBoxWithAtomCountUnderConstrainedDof)
{
    using namespace ATV;
    constexpr int n = 2;
    constexpr double dt = 0.2;
    constexpr double kT = 2.0;
    cpu::Frame host(n);
    host.box = cpu::Box::cubic(10.0);
    for (int i = 0; i < n; ++i)
    {
        host.span(kAtom_mass)[i] = 1.0;
        host.span(kAtom_y)[i] = 2.0 + i;
        host.span(kAtom_vy)[i] = i ? -1.0 : 1.0;
    }
    host.meta.get(kKinetic) = 1.0;
    auto device = cpu::to_cuda(host);
    ATV::cuda::Context context{};
    context.md.n_dof_global = md::degrees_of_freedom(n, 2);
    ATV::cuda::md::NoseHooverNH npt{kT, 1, 0, 1, dt, 0, 1, 0};
    npt.build({context, device});
    npt.initialize_forces({context, device, slot_of(md::Phase::end_of_step), 0, true});
    npt.launch({context, device, slot_of(md::Phase::initial_integrate), 0});
    ATV::cuda::to_cpu(device, host);
    // FixNH::nh_omega_dot at the initial temperature: V*P = 2*KE/3.
    const double mass = (n + 1) * kT;
    const double omega_dot = (2.0 / 3.0 + 2.0 / (3.0 * n)) / mass * dt / 2.0;
    const double half = std::exp(0.5 * dt * omega_dot);
    // Two half dilations and the drift each round coordinates of order 2 Å.
    const double tol = atv_test::tolerance<ATV::cuda::mixed_t>(1e-13, 8 * 2.0);
    EXPECT_NEAR(host.box.length(1), 10.0 * half * half, 10.0 * tol);
    EXPECT_NEAR(host.span(kAtom_y)[0], (2.0 * half + host.span(kAtom_vy)[0] * dt) * half, tol);
    npt.destroy({context, device});
    ATV::cuda::destroy(device);
}

namespace
{

/// Two unit masses moving apart along y at unit speed `v`.
ATV::cpu::Frame moving_pair(double v)
{
    ATV::cpu::Frame host(2);
    host.box = ATV::cpu::Box::cubic(10);
    for (int i = 0; i < 2; ++i)
    {
        host.span(ATV::kAtom_mass)[i] = 1;
        host.span(ATV::kAtom_y)[i] = 2.0 + i;
        host.span(ATV::kAtom_vy)[i] = i ? -v : v;
    }
    return host;
}

} // namespace

TEST(NoseHooverNH, BuildTakesItsReferenceTemperatureFromTheStartAndKeepsIt)
{
    using namespace ATV;
    cpu::Frame host = moving_pair(1.0);
    auto device = cpu::to_cuda(host);
    ATV::cuda::Context context{};
    context.md.n_dof_global = md::degrees_of_freedom(2);
    const double T0 =
        context.units.kinetic_energy.scale() * 2.0 / (context.md.n_dof_global * context.units.boltzmann_constant());
    ATV::cuda::md::NoseHooverNH nph{0, 0, 0, 1, 0.2, 0, 1, 1};
    EXPECT_FALSE(nph.thermostat());
    nph.build({context, device});
    EXPECT_NEAR(nph.reference_temperature(), T0, 1e-12 * T0);
    nph.destroy({context, device});
    ATV::cuda::destroy(device);

    host = moving_pair(2.0);
    device = cpu::to_cuda(host);
    nph.build({context, device});
    EXPECT_NEAR(nph.reference_temperature(), T0, 1e-12 * T0);
    nph.destroy({context, device});
    ATV::cuda::destroy(device);

    ATV::cuda::md::NoseHooverNH ptemp{1.5, 0, 0, 1, 0.2};
    device = cpu::to_cuda(host);
    ptemp.build({context, device});
    EXPECT_DOUBLE_EQ(ptemp.reference_temperature(), 1.5);
    ptemp.destroy({context, device});
    ATV::cuda::destroy(device);
}

TEST(NoseHooverNH, ConstructorRejectsRampsColdStartsAndNegativeDamping)
{
    using ATV::cuda::md::NoseHooverNH;
    EXPECT_THROW(NoseHooverNH(1, -1, 0, 1, 0.2), std::invalid_argument);
    EXPECT_THROW(NoseHooverNH(1, 0, 0, 1, 0.2, 0, 3, 3, {true, true, true}, 2), std::invalid_argument);
    EXPECT_THROW(NoseHooverNH(1, 1, 0, -1, 0.2), std::invalid_argument);
    // tau_T = tau_P = 0 is fix nve.
    EXPECT_THROW(NoseHooverNH(1, 0, 0, 0, 0.2), std::invalid_argument);
    ATV::cpu::Frame host = moving_pair(0.0);
    auto device = ATV::cpu::to_cuda(host);
    ATV::cuda::Context context{};
    context.md.n_dof_global = ATV::md::degrees_of_freedom(2);
    NoseHooverNH nph(0, 0, 0, 1, 0.2);
    EXPECT_THROW(nph.build({context, device}), std::runtime_error);
    ATV::cuda::destroy(device);
}

TEST(NoseHooverNH, LaunchInNphModeCanBeCapturedWithoutHostReadback)
{
    ATV::cpu::Frame host = moving_pair(1.0);
    auto device = ATV::cpu::to_cuda(host);
    cudaStream_t stream = nullptr;
    ATV_CUDA_CHECK(cudaStreamCreate(&stream));
    ATV::cuda::Context context{};
    context.stream = stream;
    context.md.n_dof_global = ATV::md::degrees_of_freedom(2);
    ATV::cuda::md::NoseHooverNH nph{0, 0, 0, 1000, 0.5};
    nph.build({context, device});
    nph.initialize_forces({context, device, ATV::slot_of(ATV::md::Phase::end_of_step), 0, true});
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaGraph_t graph = nullptr;
    ATV_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (auto phase : {ATV::md::Phase::initial_integrate, ATV::md::Phase::final_integrate, ATV::md::Phase::end_of_step})
        nph.launch({context, device, ATV::slot_of(phase), 0});
    ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t executable = nullptr;
    ATV_CUDA_CHECK(cudaGraphInstantiate(&executable, graph, 0));
    ATV_CUDA_CHECK(cudaGraphLaunch(executable, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    ATV::cuda::to_cpu(device, host);
    EXPECT_TRUE(std::isfinite(host.box.volume()));
    nph.destroy({context, device});
    ATV_CUDA_CHECK(cudaGraphExecDestroy(executable));
    ATV_CUDA_CHECK(cudaGraphDestroy(graph));
    ATV::cuda::destroy(device);
    ATV_CUDA_CHECK(cudaStreamDestroy(stream));
}

TEST(NoseHooverNH, ConstructorWithZeroPressureDampingIsFixNhWithoutTheBarostat)
{
    // LAMMPS fix nvt: FixNH with pstat_flag = 0 reads no virial.
    ATV::cuda::md::NoseHooverNH nvt(1, 1, 0, 0, 0.2);
    EXPECT_TRUE(nvt.thermostat());
    EXPECT_FALSE(nvt.barostat());
    EXPECT_FALSE(nvt.requires_system_stress());
    EXPECT_FALSE(nvt.changes_box(ATV::slot_of(ATV::md::Phase::initial_integrate)));
    ATV::cuda::md::NoseHooverNH npt(1, 1, 0, 1, 0.2);
    EXPECT_TRUE(npt.barostat());
    EXPECT_TRUE(npt.requires_system_stress());
}

TEST(NoseHooverNH, LaunchUsesKineticEnergyAfterShakeImpulse)
{
    using namespace ATV;
    constexpr double dt = 0.1;
    // NPT reuses the kinetic reduction slots for the scaled pressure tensor.
    for (double tau_p : {0.0, 1.0})
    {
        SCOPED_TRACE(tau_p);
        auto host = moving_pair(1);
        // SHAKE removes the relative y motion, leaving a unit COM speed.
        host.span(kAtom_vx)[0] = host.span(kAtom_vx)[1] = 1;
        host.meta.get(kKinetic) = 2;
        host.clear_tag_index();
        host.rebuild_tag_index(0, 2);
        host.add_bond(0, 1, 0);
        atv_test::dynamics::StreamDeviceInput input(host);
        cpu::Context ctx;
        ctx.units = input.context.units = units::from_style("lj");
        input.context.md.n_dof_global = md::degrees_of_freedom(2, 1);
        ctx.md.n_dof_global = static_cast<int>(input.context.md.n_dof_global);
        const ATV::cuda::geom_t cell[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
        input.context.host_box.assign_cell(cell);
        const auto phase = slot_of(md::Phase::initial_integrate);
        cpu::md::NoseHooverNH reference{1, 1, 0, tau_p, dt};
        cpu::md::FixShake repair(dt);
        repair.constrain_bond(0, 1);
        repair.build({ctx, host});
        reference.build({ctx, host});
        repair.launch({ctx, host, phase, 1});
        reference.launch({ctx, host, phase, 1});

        auto& device = input.frame;
        auto& runtime = input.context;
        ATV::cuda::md::NoseHooverNH nh{1, 1, 0, tau_p, dt};
        ATV::cuda::md::FixShake shake(dt);
        shake.constrain_bond(0, 1);
        shake.build({runtime, device});
        nh.build({runtime, device});
        nh.initialize_forces({runtime, device, slot_of(md::Phase::end_of_step), 0, true});
        shake.launch({runtime, device, phase, 1});
        nh.launch({runtime, device, phase, 1});
        ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
        cpu::Frame actual(2);
        ATV::cuda::to_cpu(device, actual);
        nh.destroy({runtime, device});
        shake.destroy({runtime, device});
        const double tol = atv_test::tolerance<ATV::cuda::mixed_t>(1e-12, 32);
        EXPECT_NEAR(actual.span(kAtom_y)[1] - actual.span(kAtom_y)[0], 1, tol);
        for (int axis = 0; axis < 3; ++axis)
            EXPECT_NEAR(actual.box.length(axis), host.box.length(axis), 10 * tol);
        for (int i = 0; i < 2; ++i)
        {
            if (tau_p == 0)
            {
                EXPECT_NEAR(host.span(kAtom_vx)[i], 1, 1e-12);
            }
            for (auto key : {kAtom_vx, kAtom_vy, kAtom_x, kAtom_y})
                EXPECT_NEAR(actual.span(key)[i], host.span(key)[i], tol);
        }
    }
}

TEST(NoseHooverNH, CheckFrameRefusesUnusableMass)
{
    atv_test::dynamics::expect_mass_check(ATV::cuda::md::NoseHooverNH{300.0, 100.0, 0.0, 0.0, 1.0},
                                          /*accepts_sites=*/false);
}
