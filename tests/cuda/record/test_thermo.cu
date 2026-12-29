/// @file tests/cuda/record/test_thermo.cu
/// @brief Unit tests of `cuda::Thermo` (cuda/record/thermo.cuh): the units
///        it converts with, and the LAMMPS thermo step convention — every run
///        opens with the current state (`setup_output`), rows follow the
///        cadence, the last step of a run is printed off cadence, and
///        `thermo 0` prints only the first and last step. Each row is
///        compared with an independent run of exactly that many steps; see
///        step_convention_helpers.h.

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "atomiverse/core/units.h"
#include "atomiverse/cuda/record/thermo.cuh"

#include "cuda/record/step_convention_helpers.h"

using namespace ATV;
using namespace atv_test::record;

namespace
{

/// @brief Thermo `step pe ke` rows of a run over the chunks `runs`.
std::vector<std::vector<double>> thermo_rows(int every, const std::vector<int>& runs, const std::string& path)
{
    {
        cpu::Frame frame = make_frame();
        cuda::md::MD sim;
        mount_cuda_lj(sim);
        sim.on(md::Phase::end_of_step).add(cuda::Thermo{every, {"step", "pe", "ke"}, path}, +20);
        sim.build();
        for (int n : runs)
            sim.run(frame, n);
    } // teardown drains the callbacks and closes the file
    return read_rows(path);
}

/// @brief Each row is the state after `row[0]` steps (8 significant
///        digits printed).
void expect_rows_are_oracle_states(const std::vector<std::vector<double>>& rows)
{
    for (const auto& r : rows)
    {
        ASSERT_EQ(r.size(), 3u);
        SCOPED_TRACE("step " + std::to_string(r[0]));
        const cpu::Frame ref = cuda_state_after(static_cast<int>(r[0]));
        const double pe = ref.meta.get(kEnergy);
        const double ke = ref.meta.get(kKinetic);
        EXPECT_NEAR(r[1], pe, 1e-7 * std::abs(pe) + 1e-14);
        EXPECT_NEAR(r[2], ke, 1e-7 * std::abs(ke) + 1e-14);
    }
}

std::vector<long long> steps_of(const std::vector<std::vector<double>>& rows)
{
    std::vector<long long> steps;
    steps.reserve(rows.size());
    for (const auto& r : rows)
        steps.push_back(static_cast<long long>(r[0]));
    return steps;
}

} // namespace

TEST(Thermo, ConsumeUsesUnitsCapturedAtBuild)
{
    // Drive the consumer deterministically after the producer has entered a
    // fixed-convention electronic solver, as an async worker is allowed to do.
    struct Consumer : cuda::Thermo
    {
        using cuda::Thermo::consume;
        using cuda::Thermo::on_build;
        using cuda::Thermo::on_destroy;
        using cuda::Thermo::Thermo;
    };
    const auto path = atv_test::fresh_tmp_store("atv_cuda_thermo_native_units.dat");
    cuda::Context runtime;
    runtime.units = units::from_style(units::Style::real);
    runtime.md.n_dof_global = 3;
    cuda::Frame device_frame;
    Consumer recorder{1, {"temp", "press"}, path};
    recorder.on_build({runtime, device_frame});
    SystemScalars scalars;
    scalars.kinetic = 1.5 * 300.0 * 1.380649e-23 * 6.02214076e23 / 4184.;
    scalars.stress[0] = 3.;
    const double cell[] = {1., 0., 0., 0., 1., 0., 0., 0., 1.};
    cuda::CaptureView capture;
    capture.cell = cell;
    capture.scalars = &scalars;
    runtime.units = units::UnitSystem::electronic();
    recorder.consume(capture);
    recorder.on_destroy({runtime, device_frame});
    const auto rows = read_rows(path);
    ASSERT_EQ(rows.size(), 1u);
    ASSERT_EQ(rows[0].size(), 2u);
    EXPECT_NEAR(rows[0][0], 300., 1.e-5);
    EXPECT_NEAR(rows[0][1], 4184. / (6.02214076e23 * 1.e-30 * 101325.), .01);
    atv_test::remove_store(path);
}

// A fresh 6-step run at every 2 prints steps 0, 2, 4, 6.
TEST(Thermo, ConsumePrintsStatesAfterZeroThroughNSteps)
{
    const std::string path = atv_test::fresh_tmp_store("atv_cuda_thermo_fresh.dat");
    const auto rows = thermo_rows(2, {6}, path);
    EXPECT_EQ(steps_of(rows), (std::vector<long long>{0, 2, 4, 6}));
    expect_rows_are_oracle_states(rows);
    atv_test::remove_store(path);
}

// The last step of a run is printed off cadence (LAMMPS `next_thermo =
// MIN(next_thermo, update->laststep)`).
TEST(Thermo, SamplesFinalStepPrintsLastStepOffCadence)
{
    const std::string path = atv_test::fresh_tmp_store("atv_cuda_thermo_last.dat");
    const auto rows = thermo_rows(2, {5}, path);
    EXPECT_EQ(steps_of(rows), (std::vector<long long>{0, 2, 4, 5}));
    expect_rows_are_oracle_states(rows);
    atv_test::remove_store(path);
}

// Every run opens with the current state (LAMMPS `Output::setup` runs
// `thermo->compute(0)` on every run), so step 4 opens the second run too.
TEST(Thermo, SetupOutputOpensContinuedRunWithCurrentState)
{
    const std::string path = atv_test::fresh_tmp_store("atv_cuda_thermo_continued.dat");
    const auto rows = thermo_rows(2, {4, 4}, path);
    EXPECT_EQ(steps_of(rows), (std::vector<long long>{0, 2, 4, 4, 6, 8}));
    expect_rows_are_oracle_states(rows);
    atv_test::remove_store(path);
}

// LAMMPS `thermo 0`: the first and the last step of every run only — the
// cadence never fires; the setup line and the reported final step do.
TEST(Thermo, FrequencyZeroPrintsOnlyFirstAndLastStep)
{
    const std::string path = atv_test::fresh_tmp_store("atv_cuda_thermo_zero.dat");
    auto rows = thermo_rows(0, {6}, path);
    EXPECT_EQ(steps_of(rows), (std::vector<long long>{0, 6}));
    expect_rows_are_oracle_states(rows);
    rows = thermo_rows(0, {4, 4}, path);
    EXPECT_EQ(steps_of(rows), (std::vector<long long>{0, 4, 4, 8}));
    expect_rows_are_oracle_states(rows);
    atv_test::remove_store(path);
}
