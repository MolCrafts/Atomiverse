/// @file tests/cuda/record/test_density_recorder.cu
/// @brief Unit tests of `cuda::DensityRecorder`
///        (cuda/record/density_recorder.cuh): a captured step is written as
///        `<prefix>.step-<step>.cube` with Z from the atomic_number column.
///        The one Evaluate pass is the in-loop step labelled 1 (the
///        completed-step count, as for every capture consumer).

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/record/density_recorder.cuh"
#include "atomiverse/cuda/scf/rhf.cuh"

using namespace ATV;

namespace
{

/// @brief H2 at 0.74 Angstrom; one STO-3G function per atom.
cpu::Frame make_h2()
{
    cpu::Frame frame(2);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_x)[i] = 5.0 + 0.74 * i;
        frame.span(kAtom_y)[i] = 5.0;
        frame.span(kAtom_z)[i] = 5.0;
        frame.span(kAtom_mass)[i] = 1.008;
        frame.span(kAtom_type)[i] = 7; // force-field type, never Z
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_tag)[i] = static_cast<TagInt>(i + 1);
    }
    frame.box = cpu::Box::cubic(10.0);
    return frame;
}

} // namespace

TEST(DensityRecorder, ConsumeWritesStepCubeWithAtomicNumbers)
{
    const auto dir = std::filesystem::temp_directory_path() / "atv_cuda_density_recorder";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    const auto cube = dir / "rho.step-1.cube";
    {
        cpu::Frame frame = make_h2();
        cuda::scf::RHF scf{cpu::scf::BasisSet::STO3G};
        cuda::Evaluate eval;
        eval.set_units("metal");
        eval.set_evaluator_ref(scf);
        eval.on(evaluate::Phase::finalize)
            .add(cuda::DensityRecorder{(dir / "rho.cube").string(), scf,
                                       /*nx=*/6, /*ny=*/5, /*nz=*/4});
        eval.build();
        eval.run(frame);
    } // teardown drains the capture consumers
    std::string written;
    if (std::filesystem::is_directory(dir))
    {
        for (const auto& entry : std::filesystem::directory_iterator(dir))
            written += entry.path().filename().string() + " ";
    }
    ASSERT_EQ(written, cube.filename().string() + " ");

    std::ifstream in(cube);
    std::string line;
    std::getline(in, line);
    std::getline(in, line);
    int n_atoms = 0;
    double ox = 0;
    double oy = 0;
    double oz = 0;
    ASSERT_TRUE(bool(in >> n_atoms >> ox >> oy >> oz));
    EXPECT_EQ(n_atoms, 2);
    const int want_dims[] = {6, 5, 4};
    for (int axis = 0; axis < 3; ++axis)
    {
        int n = 0;
        double ax = 0;
        double ay = 0;
        double az = 0;
        ASSERT_TRUE(bool(in >> n >> ax >> ay >> az));
        EXPECT_EQ(n, want_dims[axis]);
    }
    for (int a = 0; a < 2; ++a)
    {
        int z = 0;
        double charge = 0;
        double x = 0;
        double y = 0;
        double zz = 0;
        ASSERT_TRUE(bool(in >> z >> charge >> x >> y >> zz));
        EXPECT_EQ(z, 1);
    }
    int values = 0;
    double v = 0;
    while (in >> v)
        ++values;
    EXPECT_EQ(values, 6 * 5 * 4);
    std::filesystem::remove_all(dir, ec);
}
