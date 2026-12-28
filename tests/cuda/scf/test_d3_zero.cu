#include "atomiverse/cpu/scf/d3_zero.h"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/scf/d3_zero.cuh"
#include "cuda/open_space_helpers.h"
#include "d3_helpers.h"
#include <gtest/gtest.h>

namespace {
using namespace ATV;

TEST(D3Zero, LaunchMatchesCpuAcrossDirectedTiles) {
    atv_test::check_d3_tiles<cpu::scf::D3Zero, cuda::scf::D3Zero>(
        1, 0.722, 1.217, 1, 8, 12);
}

TEST(D3Zero, LaunchAddsEnergyOnlyWhenRequested) {
    atv_test::check_d3_energy_requests<cuda::scf::D3Zero>();
}

TEST(D3Zero, LaunchRejectsCoincidentAtomsEvenWithoutForces) {
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(100);
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_atomic_number)[i] = 6;
        for (auto k : {kAtom_x, kAtom_y, kAtom_z})
            f.span(k)[i] = 0;
    }
    cuda::Evaluate eval(false, false);
    eval.set_units("metal");
    eval.set_neighbor(cuda::NeighborList{32, 0.5});
    eval.set_evaluator(cuda::scf::D3Zero{});
    eval.build();
    EXPECT_THROW(eval.run(f), std::runtime_error);
}

TEST(D3Zero, BuildRejectsInsufficientCoverage) {
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(100);
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_atomic_number)[0] = 6;
    for (auto k : {kAtom_x, kAtom_y, kAtom_z})
        f.span(k)[0] = 0;
    cuda::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(cuda::NeighborList{20, 0.5});
    eval.set_evaluator(cuda::scf::D3Zero{});
    eval.build();
    EXPECT_THROW(eval.run(f), std::invalid_argument);
}

TEST(D3Zero, LaunchKeepsAMoleculeAcrossTheCellFaceWhole) {
    atv_test::check_molecule_across_face([](cuda::Evaluate& eval) {
        eval.set_neighbor(cuda::NeighborList{7, 0.5});
        eval.set_evaluator(cuda::scf::D3Zero{1, 0.722, 1.217, 1, 8, 12});
    });
}

} // namespace
