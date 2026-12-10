/// @file tests/cpu/semiempirical/test_rm1_solver.cpp
/// @brief Unit tests of `cpu::semiempirical::RM1`
///        (cpu/semiempirical/rm1_solver.h): construction, its QM-engine
///        identity, and the unsupported-element refusal of `build()`.
///        Parameter-table pins live in tests/semiempirical/.

#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/rm1_solver.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

TEST(RM1, ConstructorStoresCharge) {
    RM1 method{/*charge=*/1, /*multiplicity=*/1};
    EXPECT_EQ(method.charge, 1);
}

TEST(RM1, QmEngineNameIsRm1) {
    RM1 method;
    EXPECT_EQ(method.qm_engine_name(), "rm1");
}

TEST(RM1, AsEmbeddingIsNull) {
    // RM1 is a mechanical-embedding QM engine only.
    RM1 method;
    EXPECT_EQ(method.as_embedding(), nullptr);
}

TEST(RM1, BuildRejectsUnsupportedElement) {
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = 2; // He
    f.span(kAtom_mass)[0] = 4.0;
    f.span(kAtom_x)[0] = f.span(kAtom_y)[0] = f.span(kAtom_z)[0] = 0.0;
    f.box = cpu::Box::cubic(10.0);
    RM1 solver;
    EXPECT_THROW(solver.build(f), std::runtime_error);
}
