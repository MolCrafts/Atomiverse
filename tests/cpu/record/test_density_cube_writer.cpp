/// @file tests/cpu/record/test_density_cube_writer.cpp
/// @brief Unit tests of `cpu::recorder::DensityCubeWriter`
///        (cpu/record/density_cube_writer.h): the constructor guard, the
///        grid-integrated density of a written cube, and the LAMMPS
///        `minimize` output step convention.
///
/// Core acceptance: the grid-integrated density ≈ n_electrons within a
/// grid-resolution-dependent tolerance. Fixture and oracles are shared with
/// test_orbital_cube_writer.cpp in cube_writer_test_helpers.h.

#include <gtest/gtest.h>

#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#include <unistd.h>

#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/minimize/lbfgs.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/record/density_cube_writer.h"
#include "atomiverse/cpu/scf/internal/scf_types.h"
#include "atomiverse/cpu/scf/methods.h"

#include "cpu/record/cube_writer_test_helpers.h"

using namespace ATV;

namespace cube_test = atv_test::record;

TEST(DensityCubeWriter, ConstructorRejectsNullHandle) {
    cpu::scf::MeanFieldOutputs empty{};
    EXPECT_THROW(cpu::recorder::DensityCubeWriter(empty, "/tmp/x.cube"),
                 std::invalid_argument);
}

TEST(DensityCubeWriter, LaunchWritesDensityIntegratingToElectronCount) {
    auto frame = cube_test::make_h2(0.74);
    cpu::scf::RHF scf{cpu::scf::BasisSet::STO3G};
    auto handle = scf.result_handle();

    const auto tmp = std::filesystem::temp_directory_path()
                     / ("atv_rho_h2_" + std::to_string(::getpid()) + ".cube");
    std::error_code ec;
    std::filesystem::remove(tmp, ec);

    cpu::minimizer::Minimize opt;
    opt.set_units("metal");
    opt.set_optimizer(cpu::minimizer::LBFGS{5, 0.01, 10});
    opt.add_criterion(cpu::ForceConverged{/*ftol=*/0.5});
    opt.on(minimizer::Phase::force).add(std::move(scf));
    opt.on(minimizer::Phase::end_of_step)
        .add(cpu::recorder::DensityCubeWriter{
            handle, tmp.string(), /*padding=*/6.0, /*spacing=*/0.2});
    opt.build();
    opt.run(frame, 1);

    ASSERT_TRUE(std::filesystem::exists(tmp));
    auto cube = cube_test::parse_cube(tmp.string());
    EXPECT_EQ(cube.n_atoms, 2);
    double sum = 0;
    for (double v : cube.values)
        sum += v;
    double integrated = sum * cube.voxel();
    // 0.2-Bohr grid over a 6-Bohr-padded H2 box -- about 1% accurate.
    EXPECT_NEAR(integrated, 2.0, 0.1)
        << "grid-integrated density should approximate 2 electrons";

    std::filesystem::remove(tmp, ec);
}

// Early stop after 3 iterations at stride 2: writes 0, 2 and the final 3.
TEST(DensityCubeWriter, FinalOutputWritesEarlyStopState) {
    // Precondition: the oracle separates the iterations at the cube's
    // 1e-6 precision.
    cube_test::expect_oracle_separates_iterations();

    auto tmp = std::filesystem::temp_directory_path()
               / ("atv_rho_steps_" + std::to_string(::getpid()) + ".cube");
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
    cpu::scf::RHF scf{cpu::scf::BasisSet::STO3G};
    cpu::recorder::DensityCubeWriter writer{scf.result_handle(), tmp.string(),
                                            /*padding=*/4.0, /*spacing=*/0.5,
                                            /*stride=*/2};
    {
        cpu::Frame frame = cube_test::make_stretched_h2();
        cpu::minimizer::Minimize opt;
        opt.set_units("metal");
        cube_test::mount_h2(opt, std::move(scf));
        opt.add_criterion(cube_test::StopAfter{3});
        opt.on(minimizer::Phase::end_of_step).add_ref(writer);
        opt.build();
        EXPECT_EQ(opt.run(frame, 50), 3);
    }
    EXPECT_EQ(writer.n_writes(), 3) << "steps 0, 2 and the final 3";
    EXPECT_EQ(writer.last_step_written(), 3);
    cube_test::expect_geometry(cube_test::cube_atoms(tmp.string()),
                               cube_test::h2_after(3));
    std::filesystem::remove(tmp, ec);
}
