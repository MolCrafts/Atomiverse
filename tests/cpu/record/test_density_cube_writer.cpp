/// @file tests/cpu/record/test_density_cube_writer.cpp
/// @brief Unit tests of `cpu::recorder::DensityCubeWriter`
///        (cpu/record/density_cube_writer.h): the constructor guard, the
///        density of a synthetic determinant, and the output steps of a
///        loop (setup is step 0, iteration i ends at step i + 1).

#include <gtest/gtest.h>

#include <filesystem>
#include <stdexcept>
#include <string>

#include <unistd.h>

#include "atomiverse/cpu/record/density_cube_writer.h"
#include "atomiverse/cpu/scf/mean_field_method.h"

#include "cpu/record/cube_writer_test_helpers.h"

using namespace ATV;

namespace cube_test = atv_test::record;

namespace {

std::string fresh_tmp(const std::string& stem) {
    const auto path = std::filesystem::temp_directory_path()
                      / (stem + std::to_string(::getpid()) + ".cube");
    std::filesystem::remove(path);
    return path.string();
}

} // namespace

TEST(DensityCubeWriter, ConstructorRejectsNullHandle) {
    cpu::scf::MeanFieldOutputs empty{};
    EXPECT_THROW(cpu::recorder::DensityCubeWriter(empty, "/tmp/x.cube"),
                 std::invalid_argument);
}

TEST(DensityCubeWriter, LaunchWritesDensityOfTheDeterminant) {
    const cube_test::TwoGaussians gaussians;
    const auto path = fresh_tmp("atv_rho_");
    cpu::recorder::DensityCubeWriter writer{gaussians.outputs(), path,
                                            /*padding=*/5.0, /*spacing=*/0.25};
    cube_test::drive_output(writer, 1, false);
    cube_test::expect_samples(cube_test::parse_cube(path),
                              [&](double x, double y, double z) {
                                  const double g = gaussians.value(0, x, y, z);
                                  return 2 * g * g;
                              });
    // Two electrons; the trapezoidal sum of a Gaussian converges exponentially.
    EXPECT_NEAR(writer.last_integrated_density(), 2.0, 1e-9);
    std::filesystem::remove(path);
}

TEST(DensityCubeWriter, LaunchWritesNothingBeforeTheDeterminantIsReady) {
    const cube_test::TwoGaussians gaussians;
    *gaussians.ready = false;
    const auto path = fresh_tmp("atv_rho_unready_");
    cpu::recorder::DensityCubeWriter writer{gaussians.outputs(), path};
    cube_test::drive_output(writer, 1, false);
    EXPECT_EQ(writer.n_writes(), 0);
    EXPECT_FALSE(std::filesystem::exists(path));
}

// Early stop after 3 iterations at stride 2: writes 0, 2 and the final 3.
TEST(DensityCubeWriter, FinalOutputWritesEarlyStopState) {
    const cube_test::TwoGaussians gaussians;
    const auto path = fresh_tmp("atv_rho_steps_");
    cpu::recorder::DensityCubeWriter writer{gaussians.outputs(), path,
                                            /*padding=*/1.0, /*spacing=*/0.5,
                                            /*stride=*/2};
    cube_test::drive_output(writer, 3, /*early_stop=*/true);
    EXPECT_EQ(writer.n_writes(), 3);
    EXPECT_EQ(writer.last_step_written(), 3);
    cube_test::expect_state_of_step(path, 3);
    std::filesystem::remove(path);
}
