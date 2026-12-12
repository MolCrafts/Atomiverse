/// @file tests/cpu/replica/test_replica_set.cpp
/// @brief Unit tests of `cpu::ReplicaSet` (cpu/replica/replica_set.h): the
///        collective termination of a coupled band (converged only when EVERY
///        replica is).

#include <gtest/gtest.h>

#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/replica/replica_expansion.h"
#include "atomiverse/cpu/replica/replica_set.h"

using namespace ATV;

namespace {

cpu::Frame two_atoms(double x0, double x1) {
    cpu::Frame f(2);
    f.span(ATV::kAtom_x)[0] = x0;
    f.span(ATV::kAtom_y)[0] = 0.0;
    f.span(ATV::kAtom_z)[0] = 0.0;
    f.span(ATV::kAtom_x)[1] = x1;
    f.span(ATV::kAtom_y)[1] = 0.0;
    f.span(ATV::kAtom_z)[1] = 0.0;
    f.span(ATV::kAtom_mass)[0] = f.span(ATV::kAtom_mass)[1] = 1.0;
    f.span(ATV::kAtom_type)[0] = f.span(ATV::kAtom_type)[1] = 1;
    f.box = ATV::cpu::Box::cubic(20.0);
    return f;
}

} // namespace

/// THE termination rule of a coupled band: AND, not OR.
///
/// The band publishes `converged_fraction()` onto ConvergenceMetrics and
/// `cpu::AllReplicasConverged` applies the AND — the band is converged at exactly 1.0.
/// If a component could write convergence straight onto a single shared status, the
/// first image to settle would have stopped the entire chain, leaving the rest of the
/// band wherever it happened to be.
TEST(ReplicaSet, ConvergedFractionStaysBelowOneWhileAnyReplicaIsUnconverged) {
    cpu::Frame initial = two_atoms(0.0, 1.0);
    cpu::Frame final_state = two_atoms(0.0, 5.0);
    cpu::LinearInterpolation expand{final_state, 5};
    cpu::ReplicaSet band{initial, expand};

    ASSERT_EQ(band.size(), 5);
    EXPECT_LT(band.converged_fraction(), 1.0)
        << "a fresh band cannot already be converged";

    for (int i = 0; i < 5; ++i)
        band.set_converged(i, true);
    EXPECT_GE(band.converged_fraction(), 1.0);

    // Image 3 backslides — the chain is NOT converged, however happy image 0 is.
    band.set_converged(3, false);
    EXPECT_LT(band.converged_fraction(), 1.0);

    band.set_converged(3, true);
    EXPECT_GE(band.converged_fraction(), 1.0);
}
