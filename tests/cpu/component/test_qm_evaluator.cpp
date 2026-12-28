/// @file tests/cpu/component/test_qm_evaluator.cpp
/// @brief Unit tests of `cpu::QmEvaluator` (cpu/component/qm_evaluator.h): the
///        electrostatic-embedding capability probe is opt-in.
///
/// The Gaussian-method overrides (`MeanFieldMethod::as_embedding`, the
/// embedding-site setters) are tested with cpu/scf/mean_field_method.h.

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/qm_evaluator.h"
#include "atomiverse/cpu/semiempirical/am1.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

using namespace ATV;

/// Engines that do not override `as_embedding()` (NDDO, DFTB) get the
/// default: no embedding capability.
TEST(QmEvaluator, AsEmbeddingDefaultsToNull)
{
    cpu::semiempirical::AM1 am1;
    cpu::semiempirical::DFTB2 dftb{cpu::semiempirical::DftbSkSet::MioSketch};
    cpu::QmEvaluator* engines[] = {&am1, &dftb};
    for (cpu::QmEvaluator* e : engines)
        EXPECT_EQ(e->as_embedding(), nullptr);
}
