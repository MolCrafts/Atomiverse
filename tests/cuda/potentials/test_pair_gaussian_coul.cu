#include "atomiverse/cpu/potentials/pair_gaussian_coul.h"
#include "atomiverse/cuda/potentials/pair_gaussian_coul.cuh"
#include "radial_helpers.h"
#include <limits>

TEST(PairGaussianCoul, LaunchMatchesCpu) {
    for (double eta : {0.8, 0.04, -1.0})
        for (bool self : {false, true})
            radial::compare(ATV::cpu::PairGaussianCoul{3, {eta}, self},
                            ATV::cuda::PairGaussianCoul{3, {eta}, self});
}

TEST(PairGaussianCoul, ConstructorRejectsInvalidParameters) {
    using ATV::cuda::PairGaussianCoul;
    EXPECT_THROW(PairGaussianCoul(0, {}), std::invalid_argument);
    EXPECT_THROW(
        PairGaussianCoul(3, {std::numeric_limits<double>::quiet_NaN()}),
        std::invalid_argument);
}

TEST(PairGaussianCoul, BuildRejectsUncoveredType) {
    using namespace ATV;
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(12);
    frame.span(kAtom_mass)[0] = 1;
    frame.span(kAtom_type)[0] = 1;
    frame.span(kAtom_charge)[0] = 1;
    ATV::cuda::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(ATV::cuda::NeighborList{3, 0.3});
    eval.set_evaluator(ATV::cuda::PairGaussianCoul{3, {0.8}});
    eval.build();
    EXPECT_THROW(eval.run(frame), std::out_of_range);
}
