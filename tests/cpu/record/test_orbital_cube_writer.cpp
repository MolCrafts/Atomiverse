/// @file tests/cpu/record/test_orbital_cube_writer.cpp
/// @brief Unit tests of `cpu::recorder::OrbitalCubeWriter`
///        (cpu/record/orbital_cube_writer.h): the constructor guard, the
///        norm and phase gauge of a written orbital, and the LAMMPS
///        `minimize` output step convention.
///
/// Fixture and oracles are shared with test_density_cube_writer.cpp in
/// cube_writer_test_helpers.h.

#include <gtest/gtest.h>

#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unistd.h>
#include <utility>

#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/minimize/lbfgs.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/record/orbital_cube_writer.h"
#include "atomiverse/cpu/scf/internal/scf_types.h"
#include "atomiverse/cpu/scf/methods.h"

#include "cpu/record/cube_writer_test_helpers.h"

using namespace ATV;

namespace cube_test = atv_test::record;

TEST(OrbitalCubeWriter, ConstructorRejectsNullHandle) {
    cpu::scf::MeanFieldOutputs empty{};
    EXPECT_THROW(
        cpu::recorder::OrbitalCubeWriter(empty, "/tmp/x.cube", 0,
                                         cpu::recorder::OrbitalSpin::Alpha),
        std::invalid_argument);
}

TEST(OrbitalCubeWriter, LaunchWritesNormalizedOrbitalWithPositiveLargestLobe) {
    auto frame = cube_test::make_h2(0.74);
    cpu::scf::RHF scf{cpu::scf::BasisSet::STO3G};
    auto handle = scf.result_handle();

    auto tmp = std::filesystem::temp_directory_path()
               / ("atv_mo_h2_" + std::to_string(::getpid()) + ".cube");
    std::error_code ec;
    std::filesystem::remove(tmp, ec);

    // H2 RHF: 2 electrons → n_alpha = 1 → HOMO is orbital 0.
    constexpr int homo_idx = 0;
    cpu::minimizer::Minimize opt;
    opt.set_units("metal");
    opt.set_optimizer(cpu::minimizer::LBFGS{5, 0.01, 10});
    opt.add_criterion(cpu::ForceConverged{/*ftol=*/0.5});
    opt.on(minimizer::Phase::force).add(std::move(scf));
    opt.on(minimizer::Phase::end_of_step)
        .add(cpu::recorder::OrbitalCubeWriter{
            handle, tmp.string(), homo_idx, cpu::recorder::OrbitalSpin::Alpha,
            /*padding=*/5.0, /*spacing=*/0.3});
    opt.build();
    opt.run(frame, 1);

    ASSERT_TRUE(std::filesystem::exists(tmp));
    auto cube = cube_test::parse_cube(tmp.string());
    EXPECT_EQ(cube.n_atoms, 2);
    // Orbital should be normalized: integral of |psi|^2 ≈ 1.
    double norm = 0;
    double v_min = cube.values.empty() ? 0.0 : cube.values[0];
    double v_max = v_min;
    for (double v : cube.values) {
        norm += v * v;
        if (v < v_min)
            v_min = v;
        if (v > v_max)
            v_max = v;
    }
    norm *= cube.voxel();
    EXPECT_NEAR(norm, 1.0, 0.1);
    // Phase gauge: largest lobe is positive so density-style +iso viewers
    // (MolVis default channel) show a surface without a sign flip.
    EXPECT_GE(v_max, -v_min);
    std::filesystem::remove(tmp, ec);
}

// Budget exhausted (MAXITER) at stride 2 over 3 iterations: 0 and 2 only;
// no forced final write.
TEST(OrbitalCubeWriter, FinalOutputSkipsForcedWriteWhenBudgetIsExhausted) {
    // Precondition: the oracle separates the iterations at the cube's
    // 1e-6 precision.
    cube_test::expect_oracle_separates_iterations();

    auto tmp = std::filesystem::temp_directory_path()
               / ("atv_mo_steps_" + std::to_string(::getpid()) + ".cube");
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
    cpu::scf::RHF scf{cpu::scf::BasisSet::STO3G};
    cpu::recorder::OrbitalCubeWriter writer{
        scf.result_handle(), tmp.string(), 0, cpu::recorder::OrbitalSpin::Alpha,
        /*padding=*/4.0,
        /*spacing=*/0.5,
        /*stride=*/2};
    {
        cpu::Frame frame = cube_test::make_stretched_h2();
        cpu::minimizer::Minimize opt;
        opt.set_units("metal");
        cube_test::mount_h2(opt, std::move(scf));
        opt.on(minimizer::Phase::end_of_step).add_ref(writer);
        opt.build();
        EXPECT_EQ(opt.run(frame, 3), 3);
    }
    EXPECT_EQ(writer.n_writes(), 2) << "steps 0 and 2";
    EXPECT_EQ(writer.last_step_written(), 2);
    cube_test::expect_geometry(cube_test::cube_atoms(tmp.string()),
                               cube_test::h2_after(2));
    std::filesystem::remove(tmp, ec);
}
