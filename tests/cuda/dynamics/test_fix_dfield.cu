#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_dfield.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/dynamics/fix_dfield.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <gtest/gtest.h>

using namespace ATV;
namespace
{
class FixDfield : public ::testing::Test
{
  protected:
    static constexpr int n = 517;
    cpu::Frame host{n};
    ATV::cuda::Frame device;
    ATV::cuda::Context runtime;
    ATV::cuda::md::FixDfield field{.125, -.25, .375};
    void SetUp() override
    {
        host.box = cpu::Box::cubic(32);
        const ATV::cuda::geom_t cell[] = {32, 0, 0, 0, 32, 0, 0, 0, 32};
        runtime.host_box.assign_cell(cell);
        for (int i = 0; i < n; ++i)
        {
            host.span(kAtom_mass)[i] = 1;
            host.span(kAtom_tag)[i] = i + 1;
            // Separate opposite charges across blocks. Their common image
            // shift cancels, leaving the small moment and the unpaired tail.
            host.span(kAtom_charge)[i] = i < n / 2 || i == n - 1 ? 1 : -1;
            host.span(kAtom_x)[i] = i % 11;
            host.span(kAtom_y)[i] = i % 13;
            host.span(kAtom_z)[i] = i % 17;
            host.span(kAtom_image)(i, 2) = i % 3 - 1 + (i == n - 1 ? 0 : 4096);
            host.span(kAtom_fx)[i] = host.span(kAtom_fy)[i] = host.span(kAtom_fz)[i] = 0;
        }
        host.meta.get(kEnergy) = 7;
        host.meta.get(kStress).fill(2);
        device = cpu::to_cuda(host);
        field.set_polarization_feedback(true);
        field.build({runtime, device});
    }
    void TearDown() override
    {
        field.destroy({runtime, device});
        ATV::cuda::destroy(device);
    }
};
} // namespace

TEST_F(FixDfield, LaunchMatchesCpuFeedbackAcrossPartialBlocks)
{
    cpu::Context ctx;
    cpu::md::FixDfield ref(field.Dx(), field.Dy(), field.Dz());
    ref.set_polarization_feedback(true);
    ref.launch({ctx, host, 0, 0});
    field.launch({runtime, device, 0, 0});
    field.on_retrieve({runtime, device});
    cpu::Frame result(n);
    ATV::cuda::to_cpu(device, result);
    EXPECT_NEAR(field.last_energy(), ref.last_energy(), 1e-9 * std::abs(ref.last_energy()));
    EXPECT_DOUBLE_EQ(field.last_Pz(), ref.last_Pz());
    EXPECT_NEAR(field.last_Ez(), ref.last_Ez(), 1e-9 * std::abs(ref.last_Ez()));
    EXPECT_NEAR(result.meta.get(kEnergy), host.meta.get(kEnergy), 1e-9 * std::abs(host.meta.get(kEnergy)));
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        for (int i = 0; i < n; ++i)
            EXPECT_NEAR(result.span(key)[i], host.span(key)[i], 1e-9 * std::abs(host.span(key)[i]));
    }
    for (int i = 0; i < 6; ++i)
        EXPECT_EQ(result.meta.get(kStress)[i], 2);
}

TEST_F(FixDfield, LaunchHonorsRequestsAndReportsVacuumEnergy)
{
    field.set_polarization_feedback(false);
    ATV::cuda::LaunchContext ctx{runtime, device, 0, 0};
    ctx.energy_requested = ctx.forces_requested = false;
    field.launch(ctx);
    field.on_retrieve({runtime, device});
    ATV::cuda::to_cpu(device, host);
    EXPECT_EQ(host.meta.get(kEnergy), 7);
    EXPECT_EQ(host.span(kAtom_fx)[0], 0);
    EXPECT_EQ(field.last_Ez(), field.Dz());
    EXPECT_NE(field.last_energy(), 0);
}

TEST_F(FixDfield, InvalidateInputsRequiresVolumeOnlyWithFeedback)
{
    runtime.host_box.cell[0] = 0;
    EXPECT_THROW(field.invalidate_inputs(InputChange::Cell, {runtime, device}), std::runtime_error);
    field.set_polarization_feedback(false);
    field.invalidate_inputs(InputChange::Cell, {runtime, device});
    runtime.host_box.ortho = false;
    EXPECT_THROW(field.invalidate_inputs(InputChange::Cell, {runtime, device}), std::runtime_error);
}

TEST_F(FixDfield, InitializeForcesRejectsFeedbackWithoutVolume)
{
    runtime.host_box.cell[0] = 0;
    field.set_polarization_feedback(false);
    field.build({runtime, device});
    field.set_polarization_feedback(true);
    EXPECT_THROW(field.initialize_forces({runtime, device, 0, 0}), std::runtime_error);
}

TEST_F(FixDfield, LaunchRejectsFeedbackWithoutVolume)
{
    runtime.host_box.cell[0] = 0;
    field.set_polarization_feedback(false);
    field.build({runtime, device});
    field.set_polarization_feedback(true);
    EXPECT_THROW(field.launch({runtime, device, 0, 0}), std::runtime_error);
}

TEST_F(FixDfield, LaunchReportsZeroPolarizationForVacuumWithoutVolume)
{
    ATV::cuda::Box* resident = nullptr;
    ASSERT_EQ(cudaMalloc(&resident, sizeof(*resident)), cudaSuccess);
    const ATV::cuda::Box zero{};
    ASSERT_EQ(cudaMemcpy(resident, &zero, sizeof(zero), cudaMemcpyHostToDevice), cudaSuccess);
    runtime.host_box.resident = resident;
    field.set_polarization_feedback(false);
    field.launch({runtime, device, 0, 0});
    field.on_retrieve({runtime, device});
    EXPECT_EQ(field.last_Pz(), 0);
    runtime.host_box.resident = nullptr;
    EXPECT_EQ(cudaFree(resident), cudaSuccess);
}

TEST_F(FixDfield, OnRetrieveReportsTransientVolumeFailureOnce)
{
    // A valid later sample must not mask a failed device-side deformation.
    ATV::cuda::Box* resident = nullptr;
    ASSERT_EQ(cudaMalloc(&resident, sizeof(*resident)), cudaSuccess);
    const ATV::cuda::Box zero{};
    ASSERT_EQ(cudaMemcpy(resident, &zero, sizeof(zero), cudaMemcpyHostToDevice), cudaSuccess);
    runtime.host_box.resident = resident;
    field.set_polarization_feedback(true);
    field.launch({runtime, device, 0, 0});
    runtime.host_box.resident = nullptr;
    field.launch({runtime, device, 0, 1});
    EXPECT_THROW(field.on_retrieve({runtime, device}), std::runtime_error);
    EXPECT_EQ(cudaFree(resident), cudaSuccess);
    field.launch({runtime, device, 0, 2});
    EXPECT_NO_THROW(field.on_retrieve({runtime, device}));
}

TEST_F(FixDfield, OnRetrieveRejectsTransientTiltBeforeVacuumForce)
{
    auto tilted = runtime.host_box;
    tilted.cell[1] = 1;
    tilted.ortho = false;
    ATV::cuda::Box* resident = nullptr;
    ASSERT_EQ(cudaMalloc(&resident, sizeof(*resident)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(resident, &tilted, sizeof(tilted), cudaMemcpyHostToDevice), cudaSuccess);
    runtime.host_box.resident = resident;
    field.set_polarization_feedback(false);
    field.launch({runtime, device, 0, 0});
    runtime.host_box.resident = nullptr;
    field.launch({runtime, device, 0, 1});
    EXPECT_THROW(field.on_retrieve({runtime, device}), std::runtime_error);
    EXPECT_EQ(cudaFree(resident), cudaSuccess);
    ATV::cuda::to_cpu(device, host);
    EXPECT_EQ(host.meta.get(kEnergy), 7);
    EXPECT_EQ(host.span(kAtom_fx)[0], 0);
}

TEST_F(FixDfield, LaunchPublishesEmptyCellEnthalpy)
{
    ATV::cuda::Frame empty{};
    ATV::cuda::LaunchContext ctx{runtime, empty, 0, 0};
    ctx.energy_requested = false;
    field.launch(ctx);
    field.on_retrieve({runtime, empty});
    EXPECT_EQ(field.last_Pz(), 0);
    EXPECT_EQ(field.last_Ez(), field.Dz());
    const double expected = 32768 * field.Dz() * field.Dz() / (8 * units::pi * runtime.units.coulomb_constant());
    EXPECT_NEAR(field.last_energy(), expected, 1e-9 * expected);
}

TEST_F(FixDfield, GraphEpochTracksAssignmentToBorrowedField)
{
    const auto initial = field.graph_epoch();
    field = ATV::cuda::md::FixDfield(2, 0, 0);
    const auto changed = field.graph_epoch();
    EXPECT_GT(changed, initial);
    const auto same = field;
    field = same;
    EXPECT_EQ(field.graph_epoch(), changed);
    auto feedback = same;
    feedback.set_polarization_feedback(true);
    field = feedback;
    EXPECT_GT(field.graph_epoch(), changed);
}

TEST_F(FixDfield, LaunchUsesBuiltWorkspaceAfterAssignment)
{
    field = ATV::cuda::md::FixDfield(0, 0, .5);
    field.launch({runtime, device, 0, 0});
    field.on_retrieve({runtime, device});
    EXPECT_EQ(field.last_Ez(), .5);
}

TEST_F(FixDfield, GraphEpochTracksFieldsAndFeedback)
{
    const auto initial = field.graph_epoch();
    EXPECT_EQ(field.graph_epoch(), initial);
    field.set_field(-.125, .25, .375);
    const auto reversed = field.graph_epoch();
    EXPECT_GT(reversed, initial);
    EXPECT_EQ(field.graph_epoch(), reversed);
    for (int k = 0; k < 3; ++k)
    {
        const auto key = field.graph_epoch();
        field.set_field(field.Dx() + static_cast<double>(k == 0), field.Dy() + static_cast<double>(k == 1),
                        field.Dz() + static_cast<double>(k == 2));
        EXPECT_NE(field.graph_epoch(), key);
    }
    const auto key = field.graph_epoch();
    field.set_polarization_feedback(false);
    EXPECT_NE(field.graph_epoch(), key);
}
