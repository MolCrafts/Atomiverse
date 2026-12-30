/// @file Analytic geometry assembly, without a self-consistency loop.
#include "atomiverse/cpu/gpw/internal/gapw_ks.h"
#include <gtest/gtest.h>

TEST(GapwKs, ConstructorAssemblesOxygenCore)
{
    // CP2K 2026.2, GAPW, DZVP-ALL/ALL O in a periodic 10 Angstrom
    // cube. AO_MATRICES overlap S12 and core Hamiltonian H11, H12 (Ha).
    ATV::cpu::Frame frame(1);
    frame.box = ATV::cpu::Box::cubic(10);
    frame.span(ATV::kAtom_atomic_number)[0] = 8;
    for (auto key : {ATV::kAtom_x, ATV::kAtom_y, ATV::kAtom_z})
        frame.span(key)[0] = 5;
    const ATV::cpu::gpw::internal::GapwKs problem(frame, 600);
    EXPECT_EQ(problem.electrons, 8);
    EXPECT_NEAR(problem.overlap_matrix(0, 1), 0.27587113791075, 1e-12);
    EXPECT_NEAR(problem.core(0, 0), -9.01924810370832, 1e-9);
    EXPECT_NEAR(problem.core(0, 1), -3.27546487923890, 1e-9);
}
